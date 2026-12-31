from __future__ import annotations

import math
import time
from dataclasses import dataclass

from server.protocol import ControlPacket, now_ns


@dataclass(slots=True)
class ExecutorLimits:
    """Hard movement and age bounds, plus per-axis smoothing gains."""

    speed_x: float = 1.0
    speed_y: float = 1.0
    max_dx: float = 256.0
    max_dy: float = 256.0
    max_rate_px_per_s: float = 18000.0
    deadzone_px: float = 1.0
    max_predict_age_ms: float = 120.0
    aim_point: str = "auto"
    predict_trust_radius_px: float = 4.0
    predict_lead_trust_s: float = 0.04
    snap_radius_px: float = 16.0
    smooth_tau_ms: float = 28.0
    deadzone_exit_px: float = 3.0
    velocity_ff: float = 1.0
    ff_tau_ms: float = 40.0
    max_extra_lead_ms: float = 80.0
    coast_max_ms: float = 80.0
    early_lead_correction: float = 1.0  # Fraction of excess lead to remove (0 keeps it).


@dataclass(slots=True)
class AimContext:
    """Where the most recent video frame was captured from, in *screen pixels*,
    plus the display's backing scale (1.0 on Windows, kept for API symmetry).

    The executor uses this to convert the server's head_x/head_y (which live
    in the captured ROI image, origin at the ROI top-left) into absolute
    screen coordinates for the native pointer adapter.
    """

    roi_x: float
    roi_y: float
    scale: float


class DryRunExecutor:
    """Keep the most recent decision for telemetry without OS input calls."""

    latest = None

    def apply(self, control):
        self.latest = control

    def stop(self):
        self.latest = None


class FollowPlanner:
    """Pure (OS-free) per-frame step planner — the testable core of the
    cursor follow behaviour.

    Holds the hysteresis rest state, the sub-pixel residual carry, and the
    rate-budget clock. `plan()` maps a screen-pixel error vector to an
    integer cursor step obeying every limit in `ExecutorLimits`.

    Invariants (unit-tested):
      * |step| never exceeds |error|  → a static target is never overshot,
        even with velocity feed-forward active (the FF sum is clamped to the
        remaining error before any other limit).
      * step is (0,0) while resting inside the hysteresis deadzone.
      * |step| ≤ rate budget and the burst clamps, direction preserved.
      * fractional pixels are carried, not dropped, so slow drifts still
        move the cursor instead of rounding to zero forever.
    """

    __slots__ = (
        "limits",
        "_resting",
        "_residual_x",
        "_residual_y",
        "_last_ts_s",
        "_last_error_x",
        "_last_error_y",
        "_last_step_x",
        "_last_step_y",
        "_ff_vx",
        "_ff_vy",
    )

    def __init__(self, limits: ExecutorLimits) -> None:
        self.limits = limits
        self._resting = False
        self._residual_x = 0.0
        self._residual_y = 0.0
        self._last_ts_s: float | None = None
        self._last_error_x = 0.0
        self._last_error_y = 0.0
        self._last_step_x = 0.0
        self._last_step_y = 0.0
        self._ff_vx = 0.0
        self._ff_vy = 0.0

    def reset(self) -> None:
        self._resting = False
        self._residual_x = 0.0
        self._residual_y = 0.0
        self._last_ts_s = None
        self._last_error_x = 0.0
        self._last_error_y = 0.0
        self._last_step_x = 0.0
        self._last_step_y = 0.0
        self._ff_vx = 0.0
        self._ff_vy = 0.0

    def plan(self, error_x: float, error_y: float, now_s: float, gain: float = 1.0) -> tuple[int, int]:
        """`gain` (0..1) scales the final step length — the assist-zone
        authority published by the server (ControlPacket.aim_weight). Applied
        after every clamp, so gain ≤ 1 preserves all invariants (|step| ≤
        |error|, rate budget, burst caps) while tapering authority toward the
        frame edge exactly as the server's spatial profile dictates."""
        lim = self.limits
        dist = math.hypot(error_x, error_y)

        # Hysteresis rest: enter at deadzone_px, leave at deadzone_exit_px.
        # While resting, drop residuals and the FF velocity — both are noise.
        enter = max(0.0, lim.deadzone_px)
        exit_ = max(enter, lim.deadzone_exit_px)
        if self._resting:
            if dist <= exit_:
                self._park(now_s)
                return 0, 0
            self._resting = False
        elif dist <= enter:
            self._resting = True
            self._park(now_s)
            return 0, 0

        # Frame dt (rate budget + smoothing fraction), clamped so a stall
        # can't burst and a duplicate timestamp can't divide by zero.
        first_frame = self._last_ts_s is None
        if first_frame:
            dt = 1.0 / 60.0
        else:
            dt = min(0.1, max(1e-3, now_s - self._last_ts_s))
        self._last_ts_s = now_s

        # Aim-point velocity estimate (for feed-forward). The aim point's
        # frame-to-frame displacement is reconstructable without extra state
        # from the caller:  Δaim = (error_t − error_{t−1}) + step_{t−1}
        # (the cursor moved by step_{t−1} between the two error samples).
        if lim.velocity_ff > 0.0 and not first_frame:
            aim_dx = (error_x - self._last_error_x) + self._last_step_x
            aim_dy = (error_y - self._last_error_y) + self._last_step_y
            ff_tau = max(1e-3, lim.ff_tau_ms / 1000.0)
            alpha = 1.0 - math.exp(-dt / ff_tau)
            self._ff_vx += alpha * (aim_dx / dt - self._ff_vx)
            self._ff_vy += alpha * (aim_dy / dt - self._ff_vy)
        self._last_error_x = error_x
        self._last_error_y = error_y

        # Two-regime closing profile, continuous at snap_radius_px:
        #   dist ≤ snap : step = dist·frac            (exponential approach)
        #   dist > snap : step = (dist − snap) + snap·frac   (close the excess
        #                 outright, ease the final snap_radius)
        # frac < 1 ⇒ step < dist in both regimes ⇒ no overshoot, ever.
        tau = max(1e-3, lim.smooth_tau_ms / 1000.0)
        frac = 1.0 - math.exp(-dt / tau)
        snap = max(0.0, lim.snap_radius_px)
        if dist <= snap or snap <= 0.0:
            step_len = dist * frac
        else:
            step_len = (dist - snap) + snap * frac

        if dist <= 0.0:
            self._last_step_x = 0.0
            self._last_step_y = 0.0
            return 0, 0
        # Only use the component along the current error. A stale velocity
        # after a turn must never steer sideways or cancel the return step.
        if lim.velocity_ff > 0.0:
            along = (self._ff_vx * error_x + self._ff_vy * error_y) / dist
            step_len = min(dist, step_len + lim.velocity_ff * max(0.0, along) * dt)
        scale = step_len / dist
        sx = error_x * scale
        sy = error_y * scale

        # Long-term rate budget (direction preserving).
        cap = lim.max_rate_px_per_s * dt
        mag = math.hypot(sx, sy)
        if cap > 0.0 and mag > cap:
            k = cap / mag
            sx *= k
            sy *= k

        # Direction-preserving burst clamp.
        burst = 1.0
        if lim.max_dx > 0.0 and abs(sx) > lim.max_dx:
            burst = min(burst, lim.max_dx / abs(sx))
        if lim.max_dy > 0.0 and abs(sy) > lim.max_dy:
            burst = min(burst, lim.max_dy / abs(sy))
        sx *= burst
        sy *= burst

        # Assist-zone authority (server aim_weight). Last so it can only
        # SHRINK an already-legal step; clamped because w>1 would step past
        # the remaining error and reintroduce overshoot.
        g = min(1.0, max(0.0, gain))
        if g < 1.0:
            sx *= g
            sy *= g

        sx *= lim.speed_x
        sy *= lim.speed_y
        if not lim.speed_x or not g:
            self._residual_x = 0.0
        if not lim.speed_y or not g:
            self._residual_y = 0.0

        # Sub-pixel residual carry → integer cursor step.
        sx += self._residual_x
        sy += self._residual_y
        ix = int(round(sx))
        iy = int(round(sy))
        self._residual_x = sx - ix
        self._residual_y = sy - iy
        # The next error sample sees the integer displacement.
        self._last_step_x = ix
        self._last_step_y = iy
        return ix, iy

    def _park(self, now_s: float) -> None:
        """Shared rest bookkeeping: clear sub-pixel noise and FF velocity so
        waking from rest starts clean instead of replaying stale momentum.
        `_last_ts_s = None` makes the wake frame a "first frame": nominal dt
        and — crucially — no FF velocity sample across the rest gap (the
        parked error history is not a motion observation)."""
        del now_s  # rest breaks the timing chain on purpose
        self._residual_x = 0.0
        self._residual_y = 0.0
        self._ff_vx = 0.0
        self._ff_vy = 0.0
        self._last_step_x = 0.0
        self._last_step_y = 0.0
        self._last_ts_s = None
        self._last_error_x = 0.0
        self._last_error_y = 0.0


class AimSelector:
    """Track measurement age and velocity independently of the predicted point.

    Only extend the trust radius along measured motion. The same speed must
    not expand the allowance for an estimate trailing behind the measurement.
    """

    __slots__ = ("limits", "_last_keypoint_ts_s", "_head_prev", "_head_vx", "_head_vy")

    def __init__(self, limits: ExecutorLimits) -> None:
        self.limits = limits
        self._last_keypoint_ts_s: float | None = None
        self._head_prev: tuple[float, float, float] | None = None  # x, y, ts
        self._head_vx = 0.0
        self._head_vy = 0.0

    def reset(self) -> None:
        self._last_keypoint_ts_s = None
        self._head_prev = None
        self._head_vx = 0.0
        self._head_vy = 0.0

    @property
    def head_speed_px_per_s(self) -> float:
        return math.hypot(self._head_vx, self._head_vy)

    def coast_velocity(self, control: ControlPacket) -> tuple[float, float]:
        """Limit extrapolation between fresh frames to observed forward motion."""
        vx, vy = control.predicted_vx, control.predicted_vy
        speed_sq = vx * vx + vy * vy
        if self.limits.aim_point == "auto" and control.keypoint_valid and speed_sq > 0.0:
            scale = (vx * self._head_vx + vy * self._head_vy) / speed_sq
            scale = min(1.0, max(0.0, scale))
            return vx * scale, vy * scale
        return vx, vy

    def select(
        self,
        control: ControlPacket,
        ctx: AimContext,
        now_s: float,
        extra_lead_s: float = 0.0,
    ) -> tuple[float, float] | None:
        if control.keypoint_valid:
            # Inference jitter changes delivery intervals, not the motion
            # between the two images. Keep the age gate on the apply clock.
            sample_s = control.timestamp_capture_ns / 1e9 if control.timestamp_capture_ns else now_s
            if self._head_prev is not None:
                px, py, pts = self._head_prev
                dt = sample_s - pts
                if 1e-3 <= dt <= 0.2:
                    vx_obs = (control.head_x - px) / dt
                    vy_obs = (control.head_y - py) / dt
                    # Discard momentum across a reversal. Decelerate faster
                    # than we accelerate so the lead falls quickly at rest.
                    if vx_obs * self._head_vx + vy_obs * self._head_vy < 0.0:
                        self._head_vx = self._head_vy = 0.0
                    new_mag = math.hypot(vx_obs, vy_obs)
                    cur_mag = math.hypot(self._head_vx, self._head_vy)
                    tau = max(1e-3, self.limits.ff_tau_ms / 1000.0)
                    if new_mag < cur_mag:
                        tau /= 3.0
                    alpha = 1.0 - math.exp(-dt / tau)
                    self._head_vx += alpha * (vx_obs - self._head_vx)
                    self._head_vy += alpha * (vy_obs - self._head_vy)
                elif dt > 0.2 or dt <= 0.0:
                    # A gap or clock discontinuity breaks the motion history.
                    self._head_vx = 0.0
                    self._head_vy = 0.0
            self._head_prev = (control.head_x, control.head_y, sample_s)

        if extra_lead_s < 0 and self._head_prev is not None:
            # The estimator can cap a large projected offset. Rewind only the
            # forward component available since the last observation, never
            # through it (or further behind a measurement on reversal).
            vx, vy = control.predicted_vx, control.predicted_vy
            speed_sq = vx * vx + vy * vy
            if speed_sq > 0:
                px, py, _ = self._head_prev
                along = (control.predicted_x - px) * vx + (control.predicted_y - py) * vy
                extra_lead_s = max(extra_lead_s, -max(0.0, along) / speed_sq)
        lead_s = max(0.0, self.limits.predict_lead_trust_s + extra_lead_s)
        point, self._last_keypoint_ts_s = _select_aim_point(
            control,
            ctx,
            now_s,
            self._last_keypoint_ts_s,
            self.limits.max_predict_age_ms,
            aim_point=self.limits.aim_point,
            predict_trust_radius_px=self.limits.predict_trust_radius_px,
            trusted_lead_px=(self._head_vx * lead_s, self._head_vy * lead_s),
            extra_lead_s=extra_lead_s,
        )
        return point


class CursorExecutor:
    """The control thread owns the planner. Revalidate scope at every OS write."""

    def __init__(self, limits, pointer, roi, session, max_age_ms, *, combined=None):
        self.limits = limits
        self.pointer = pointer
        self.roi = roi
        self.session = session
        self.combined = combined
        self.max_age_ns = max_age_ms * 1e6
        self._planner = FollowPlanner(limits)
        self._selector = AimSelector(limits)
        self._aim_ctx = AimContext(roi.x, roi.y, 1.0)
        self.stop()

    def apply(self, control):
        self.session.pointer_status = "等待有效目标"
        if not control.valid or control.mode != "track":
            self.stop()
            return
        if self._target != control.track_id:
            self.stop()
            self._target = control.track_id
        self._capture = control.timestamp_capture_ns
        if control.keypoint_valid:
            if not (0 <= control.head_x < self.roi.w and 0 <= control.head_y < self.roi.h):
                self.session.pointer_status = "目标在选区外"
                self.stop()
                return
            self._measurement = self._capture
            self._base_horizon_ms = getattr(control, "pred_horizon_ms", 0.0)
        if not self._fresh():
            self.session.pointer_status = "等待新测量"
            self.stop()
            return
        now = time.perf_counter()
        resolved = self._selector.select(
            control, self._aim_ctx, now, extra_lead_s=self._residual_lead_s(control)
        )
        if resolved is None:
            self.stop()
            return
        gain = control.aim_weight
        self._coast_basis = (*resolved, *self._selector.coast_velocity(control), now, gain)
        self._step_toward(*resolved, now, gain)

    def _fresh(self):
        current = now_ns()
        return (
            self.session.accepts(self._capture)
            and 0 <= current - self._capture <= self.max_age_ns
            and self.session.accepts(self._measurement)
            and (
                self._capture == self._measurement
                or 0 <= current - self._measurement <= self.limits.max_predict_age_ms * 1e6
            )
        )

    def coast(self):
        now = time.perf_counter()
        target = _coast_point(self._coast_basis, now, self.limits.coast_max_ms)
        if target and 0 <= now_ns() - self._measurement <= self.limits.max_predict_age_ms * 1e6:
            self._step_toward(target[0], target[1], now, target[2])

    def _step_toward(self, target_x, target_y, now, gain):
        if not self._fresh() or not self.roi.contains(target_x, target_y) or not 0 < gain <= 1:
            self.session.pointer_status = "超出中心范围" if gain == 0 else "等待区内新测量"
            self._planner.reset()
            self._coast_basis = None
            return
        x, y = self.pointer.position()
        if not self.roi.contains(x, y):
            self.session.pointer_status = "请将鼠标移入选区"
            self.stop()
            return
        settings = self.session.settings
        mixing = self.combined is not None and self.combined.plan is not None
        if mixing:
            target_x, target_y = self.combined.adjust(target_x, target_y)
        self.limits.speed_x, self.limits.speed_y = settings.speed_x, settings.speed_y
        dx, dy = self._planner.plan(target_x - x, target_y - y, now, gain)
        if not (dx or dy):
            if not settings.speed_x and not settings.speed_y:
                self.session.pointer_status = "指针速度为零"
            elif math.hypot(target_x - x, target_y - y) <= self.limits.deadzone_exit_px:
                self.session.pointer_status = "已对齐"
            else:
                self.session.pointer_status = "等待有效位移"
            return
        if not self.roi.contains(x + dx, y + dy):
            self.session.pointer_status = "终点在选区外"
            return
        if mixing:
            self.combined.stage(x + dx, y + dy, settings, self._fresh)
            return
        with self.session.condition:
            if self.pointer.escape():
                self.session.cancel()
            elif self.pointer.held() and self._fresh() and settings is self.session.settings:
                self.pointer.move(x + dx, y + dy)
                self.session.pointer_moves += 1
                self.session.pointer_status = "锁定跟随中"

    def _residual_lead_s(self, control: ControlPacket) -> float:
        """Align predictions with application time on the client clock.

        For a hold, the server horizon includes elapsed time since the last
        measurement. That interval predates this capture. Reuse the most
        recent fresh horizon for this target so even overwritten results do
        not add or subtract that interval twice.
        """
        cap = self.limits.max_extra_lead_ms / 1000.0
        horizon_ms = getattr(control, "pred_horizon_ms", 0.0)
        if cap <= 0 or horizon_ms <= 0 or not control.timestamp_capture_ns:
            return 0.0
        if not control.keypoint_valid:
            horizon_ms = self._base_horizon_ms
            if horizon_ms <= 0:
                return 0.0
        age_s = max(0, now_ns() - control.timestamp_capture_ns) / 1e9
        correction = age_s - horizon_ms / 1000.0
        if correction < 0:
            correction *= min(1.0, max(0.0, self.limits.early_lead_correction))
        return min(cap, max(-cap, correction))

    def stop(self) -> None:
        self._planner.reset()
        self._selector.reset()
        self._capture = self._measurement = 0
        self._base_horizon_ms = 0.0
        self._target = None
        self._coast_basis = None


def _coast_point(
    basis: tuple[float, float, float, float, float, float] | None,
    now_s: float,
    coast_max_ms: float,
) -> tuple[float, float, float] | None:
    """Inter-packet coast target: extrapolate the last applied aim point
    `(x, y, vx, vy, t_apply, gain)` along its server velocity to `now_s`.

    Always extrapolates from the ORIGINAL basis (never incrementally), so
    repeated calls cannot compound drift. Returns `(x, y, gain)`, or None
    when there is no basis, coasting is disabled, or the basis is older than
    `coast_max_ms` (a packet must refresh it — silence beyond the window is
    the watchdog's business, not ours)."""
    if basis is None or coast_max_ms <= 0.0:
        return None
    dt = now_s - basis[4]
    if dt <= 0.0 or dt * 1000.0 > coast_max_ms:
        return None
    return (basis[0] + basis[2] * dt, basis[1] + basis[3] * dt, basis[5])


def _resolve_target_point(
    control: ControlPacket,
    ctx: AimContext,
    now_s: float,
    last_keypoint_ts_s: float | None,
    max_predict_age_ms: float,
) -> tuple[tuple[float, float] | None, float | None]:
    """Pick the control point and update the freshness anchor (legacy /
    `aim_point="head"` rule — also the fallback core of `_select_aim_point`).

    Priority is deliberate: a fresh `keypoint_valid` measurement ALWAYS
    beats any prediction the server emitted. Predictions are accepted
    only when the keypoint is missing AND the last accepted measurement
    is within `max_predict_age_ms`; older than that, return None so the
    caller halts the cursor instead of dragging it along stale Kalman
    velocity.

    Returns (resolved_screen_xy_or_None, updated_last_keypoint_ts_s).
    """
    if control.keypoint_valid:
        screen_x = (ctx.roi_x + control.head_x) / ctx.scale
        screen_y = (ctx.roi_y + control.head_y) / ctx.scale
        return (screen_x, screen_y), now_s
    if (
        control.prediction_valid
        and last_keypoint_ts_s is not None
        and (now_s - last_keypoint_ts_s) * 1000.0 <= max_predict_age_ms
    ):
        screen_x = (ctx.roi_x + control.predicted_x) / ctx.scale
        screen_y = (ctx.roi_y + control.predicted_y) / ctx.scale
        return (screen_x, screen_y), last_keypoint_ts_s
    return None, last_keypoint_ts_s


def _select_aim_point(
    control: ControlPacket,
    ctx: AimContext,
    now_s: float,
    last_keypoint_ts_s: float | None,
    max_predict_age_ms: float,
    *,
    aim_point: str = "auto",
    predict_trust_radius_px: float = 4.0,
    trusted_lead_px: tuple[float, float] = (0.0, 0.0),
    extra_lead_s: float = 0.0,
) -> tuple[tuple[float, float] | None, float | None]:
    """Use bounded predictions on fresh auto frames, retaining the same
    measurement age limit on frames without a valid keypoint.
    """
    if aim_point != "auto":
        return _resolve_target_point(control, ctx, now_s, last_keypoint_ts_s, max_predict_age_ms)
    if not control.keypoint_valid:
        point, anchor = _resolve_target_point(
            control, ctx, now_s, last_keypoint_ts_s, max_predict_age_ms
        )
        if point is not None and extra_lead_s != 0.0:
            # Correct the capture-to-apply delay without refreshing the age gate.
            point = (
                point[0] + control.predicted_vx * extra_lead_s / ctx.scale,
                point[1] + control.predicted_vy * extra_lead_s / ctx.scale,
            )
        return point, anchor

    has_prediction = control.prediction_valid or control.predicted_x != 0.0 or control.predicted_y != 0.0
    if has_prediction:
        # CAP the prediction's offset from the measured head rather than
        # binary accept/reject: the aim is head + offset clamped to the trust
        # allowance. Within the allowance this IS the prediction (smoothing +
        # latency lead, including the residual-age extrapolation below);
        # beyond it the aim degrades gracefully toward the measured head
        # instead of snapping between two trajectories. A diverged/garbage
        # prediction can therefore displace the aim by at most the
        # allowance, in any state.
        ox = control.predicted_x + control.predicted_vx * extra_lead_s - control.head_x
        oy = control.predicted_y + control.predicted_vy * extra_lead_s - control.head_y
        allow = max(0.0, predict_trust_radius_px)
        omag = math.hypot(ox, oy)
        if omag > allow:
            along = (ox * trusted_lead_px[0] + oy * trusted_lead_px[1]) / omag
            allow += max(0.0, along)
        if omag > allow:
            k = allow / omag
            ox *= k
            oy *= k
        screen_x = (ctx.roi_x + control.head_x + ox) / ctx.scale
        screen_y = (ctx.roi_y + control.head_y + oy) / ctx.scale
        return (screen_x, screen_y), now_s
    screen_x = (ctx.roi_x + control.head_x) / ctx.scale
    screen_y = (ctx.roi_y + control.head_y) / ctx.scale
    return (screen_x, screen_y), now_s
