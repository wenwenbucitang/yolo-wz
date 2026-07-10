from __future__ import annotations

import ctypes
import math
import time
from ctypes import wintypes
from dataclasses import dataclass
from typing import Optional

from .protocol import ControlPacket


@dataclass(slots=True)
class ExecutorLimits:
    """Motion bounds + follow shaping for the direct cursor path.

    Design goals, in priority order: 稳 (stable lock), 快 (fast acquisition),
    不过冲 (never sail past the target), 不抖 (no buzz at rest). The previous
    build closed 100% of the measured error every frame, which made raw
    keypoint noise (σ≈2–8 px at 60 Hz) go straight to `SetCursorPos` as
    visible jitter. The shaping below keeps the lock-on speed for large
    errors and converges asymptotically near the target:

      * `max_dx` / `max_dy` — single-frame burst clamp so one delayed packet
        cannot teleport the cursor across the screen (applied direction-
        preserving: the step vector is scaled, not per-axis chopped).
      * `max_rate_px_per_s` — long-term px/s budget so a stream of large
        deltas cannot saturate `SetCursorPos` faster than the OS renders.
      * `deadzone_px` / `deadzone_exit_px` — hysteresis pair: once the error
        falls to `deadzone_px` the cursor RESTS, and stays at rest until the
        error exceeds `deadzone_exit_px`. A single threshold dithers when
        noise straddles it; the gap kills that limit cycle outright.
      * `snap_radius_px` / `smooth_tau_ms` — two-regime closing profile.
        Beyond the snap radius the step closes everything except an
        exponentially-shrinking tail (instant lock-on preserved); inside it
        the step is `error · (1 − e^(−dt/τ))` — a first-order approach that
        is mathematically incapable of overshoot and low-passes residual
        target noise with time constant τ. The profile is continuous at the
        boundary and frame-rate independent.
      * `aim_point` — "auto" follows the server's Kalman-smoothed,
        latency-compensated point (`predicted_x/y`) whenever the packet
        carries one near the measured head, falling back to the raw head
        otherwise (and on old servers that only fill it on hold frames).
        "head" = legacy raw-measurement aiming.
      * `predict_trust_radius_px` — `auto` only trusts the prediction while
        it stays within this distance of the measured head; a diverged or
        spiking Kalman state can therefore never drag the cursor away.
      * `max_predict_age_ms` — how long the executor coasts on predicted
        points after the last real keypoint. Past it, halt; never drift on
        a stale trajectory.
    """

    max_dx: float = 256.0
    max_dy: float = 256.0
    max_rate_px_per_s: float = 18000.0
    deadzone_px: float = 1.0
    # 120 ms (≈7 frames) — deliberately LONGER than the legacy 40 ms default. The
    # server now extrapolates its prediction along the target velocity during
    # dropouts and fast targets are precisely the ones that motion-blur their
    # own keypoints; halting after 2.4 frames guaranteed losing them. The
    # planner's error-clamped steps + the server's 260 px offset clamp bound
    # the cost of a wrong coast; losing the target has no upside. 不丢失优先.
    max_predict_age_ms: float = 120.0
    aim_point: str = "auto"
    # BASE trust radius is deliberately TIGHT (≈5σ of keypoint noise). The
    # smoothed prediction is only wanted at rest / slow pursuit, where it
    # parks the cursor instead of buzzing on raw noise. Closed-loop sim:
    # a fixed 64 px radius let a post-stop Kalman transient drag the cursor
    # ~150 px past a stopped target; 16 px eliminates it.
    #
    # The EFFECTIVE radius grows with the executor's own measured aim-point
    # speed: allow = base + |v̂|·predict_lead_trust_s. A genuinely fast
    # target therefore keeps the server's latency-compensated LEAD (跟得紧 —
    # the prediction legitimately runs v·30ms ahead of the measured head),
    # while a sudden stop collapses v̂ within ~2 frames (EMA τ=40 ms) and
    # the gate snaps back to 16 px → raw head → no sail-past. Priorities in
    # that order by design: keep up first, then don't overshoot.
    predict_trust_radius_px: float = 16.0
    # Seconds of self-measured aim velocity admitted into the trust gate.
    # ≈ the server's latency_compensation horizon plus margin. 0 = fixed gate.
    predict_lead_trust_s: float = 0.04
    snap_radius_px: float = 64.0
    smooth_tau_ms: float = 28.0
    deadzone_exit_px: float = 3.0
    # Velocity feed-forward gain (0 disables). The planner estimates the aim
    # point's own velocity (EMA over `ff_tau_ms`) and adds `gain·v̂·dt` to the
    # step so a moving target is chased at its speed instead of trailing by
    # the exponential profile's equilibrium gap (~20 px at 600 px/s). The
    # combined step is HARD-CLAMPED to the remaining error, so feed-forward
    # can accelerate convergence but mathematically cannot overshoot.
    velocity_ff: float = 1.0
    ff_tau_ms: float = 40.0
    # ── dynamic latency compensation (residual-age lead) ─────────────────
    # The server's predicted point corresponds to capture_time + the horizon
    # it publishes in `pred_horizon_ms` (30 ms default + dropout coast). By
    # the time the executor applies the packet, the REAL age of that frame is
    # (now − capture_ts) — same clock on this machine in both local and
    # remote mode — and everything beyond the published horizon is delay the
    # server could not model: inference queueing, transport, scheduling. The
    # selector extrapolates the aim point along predicted_vx/vy by exactly
    # that residual, capped here. The faster the target, the more px each
    # unmodeled millisecond costs (20 px per 10 ms at 2000 px/s) — this is
    # the 跟得紧 knob. 0 disables. Old servers publish no horizon → no-op.
    max_extra_lead_ms: float = 80.0
    # ── inter-packet coast (control rate ≥ inference rate) ───────────────
    # Control packets arrive at the INFERENCE rate; the control-exec thread
    # ticks every ~8 ms regardless. With coasting, ticks between packets keep
    # stepping the cursor toward the last aim point extrapolated along its
    # server velocity, so pursuit of a fast target is continuous micro-steps
    # instead of inference-rate jumps (and a late packet does not freeze the
    # chase mid-flight). At rest the server's velocity deadband zeroes
    # predicted_v → coast holds position, adding zero jitter. Window capped
    # here (must stay < watchdog_ms); 0 disables.
    coast_max_ms: float = 80.0


@dataclass(slots=True)
class AimContext:
    """Where the most recent video frame was captured from, in *screen pixels*,
    plus the display's backing scale (1.0 on Windows, kept for API symmetry).

    The executor uses this to convert the server's head_x/head_y (which live
    in the captured ROI image, origin at the ROI top-left) into absolute
    screen coordinates that `SetCursorPos` can consume.
    """

    roi_x: float
    roi_y: float
    scale: float


class DryRunExecutor:
    """Logs the control packet instead of touching the OS input layer."""

    def set_aim_context(self, ctx: AimContext) -> None:  # noqa: D401 — no-op
        return

    def coast(self) -> None:  # noqa: D401 — no-op (no cursor to walk)
        return

    def apply(self, control: ControlPacket) -> None:
        print(
            f"control frame={control.frame_id} mode={control.mode} "
            f"valid={control.valid} dx={control.dx:.2f} dy={control.dy:.2f} "
            f"head=({control.head_x:.1f},{control.head_y:.1f}) "
            f"pred=({control.predicted_x:.1f},{control.predicted_y:.1f}) "
            f"latency={control.latency_estimate_ms:.1f}ms"
        )

    def stop(self) -> None:
        return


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
        self._last_ts_s: Optional[float] = None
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

    def plan(
        self, error_x: float, error_y: float, now_s: float, gain: float = 1.0
    ) -> tuple[int, int]:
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
        scale = step_len / dist
        sx = error_x * scale
        sy = error_y * scale

        # Velocity feed-forward: chase a moving aim point at its own speed
        # instead of trailing at the profile's equilibrium gap. The combined
        # step is clamped to the REMAINING ERROR right below, so this can
        # only accelerate convergence — never push past the aim point. After
        # a sudden stop the EMA velocity decays within ~2 frames, and every
        # intermediate step still lands at-or-before the (now static) target.
        if lim.velocity_ff > 0.0:
            sx += lim.velocity_ff * self._ff_vx * dt
            sy += lim.velocity_ff * self._ff_vy * dt
            mag = math.hypot(sx, sy)
            if mag > dist:
                k = dist / mag
                sx *= k
                sy *= k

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

        self._last_step_x = sx
        self._last_step_y = sy

        # Sub-pixel residual carry → integer cursor step.
        sx += self._residual_x
        sy += self._residual_y
        ix = int(round(sx))
        iy = int(round(sy))
        self._residual_x = sx - ix
        self._residual_y = sy - iy
        return ix, iy

    @property
    def ff_speed_px_per_s(self) -> float:
        """Magnitude of the planner's own aim-point velocity estimate. Feeds
        the dynamic predict-trust gate: fast measured motion widens the gate
        (accept the server's latency-compensated lead), and its fast EMA decay
        after a stop narrows it again within ~2 frames."""
        return math.hypot(self._ff_vx, self._ff_vy)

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
    """OS-free aim-point selection with the dynamic prediction-trust gate.

    Owns two pieces of state the selection depends on:

      * the freshness anchor (`max_predict_age_ms` bookkeeping), and
      * a velocity EMA of the MEASURED head.

    The trust allowance is `predict_trust_radius_px +
    head_speed · predict_lead_trust_s`. Measuring the head (not the followed
    aim point, and not the prediction) is load-bearing: when the target
    stops, the measured head stops INSTANTLY and the EMA collapses within
    ~2 frames, slamming the allowance back to the 16 px base while the
    server's Kalman velocity is still decaying — so the cursor stops riding
    the stale lead. Gating on the followed aim point was tried first and
    failed exactly there: the aim kept moving (it was the prediction), the
    EMA never collapsed, and a 1500 px/s stop overshot by ~85 px.
    """

    __slots__ = ("limits", "_last_keypoint_ts_s", "_head_prev", "_head_vx", "_head_vy")

    def __init__(self, limits: ExecutorLimits) -> None:
        self.limits = limits
        self._last_keypoint_ts_s: Optional[float] = None
        self._head_prev: Optional[tuple[float, float, float]] = None  # x, y, ts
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

    def select(
        self,
        control: ControlPacket,
        ctx: AimContext,
        now_s: float,
        extra_lead_s: float = 0.0,
    ) -> Optional[tuple[float, float]]:
        if control.keypoint_valid:
            if self._head_prev is not None:
                px, py, pts = self._head_prev
                dt = now_s - pts
                if 1e-3 <= dt <= 0.2:
                    # Asymmetric EMA: speed RISES with the full ff_tau_ms
                    # smoothing (noise robustness) but FALLS three times
                    # faster. The fall path is what bounds stop overshoot —
                    # every frame the gate stays open after a hard stop is a
                    # frame the cursor rides the stale prediction lead, so
                    # deceleration evidence is acted on almost immediately
                    # while acceleration evidence is still averaged.
                    vx_obs = (control.head_x - px) / dt
                    vy_obs = (control.head_y - py) / dt
                    new_mag = math.hypot(vx_obs, vy_obs)
                    cur_mag = math.hypot(self._head_vx, self._head_vy)
                    tau = max(1e-3, self.limits.ff_tau_ms / 1000.0)
                    if new_mag < cur_mag:
                        tau /= 3.0
                    alpha = 1.0 - math.exp(-dt / tau)
                    self._head_vx += alpha * (vx_obs - self._head_vx)
                    self._head_vy += alpha * (vy_obs - self._head_vy)
                elif dt > 0.2:
                    # Long gap — stale velocity is worse than none.
                    self._head_vx = 0.0
                    self._head_vy = 0.0
            self._head_prev = (control.head_x, control.head_y, now_s)

        trust = self.limits.predict_trust_radius_px
        if self.limits.predict_lead_trust_s > 0.0:
            trust += self.head_speed_px_per_s * self.limits.predict_lead_trust_s
        if extra_lead_s > 0.0:
            # The residual-age extrapolation legitimately moves the aim a
            # further v·extra ahead of the measured head; the gate must admit
            # it or it would silently clamp the very lead it was asked for.
            # Still keyed to the MEASURED head speed, so a hard stop collapses
            # the whole allowance (base + lead) within ~2 frames as before.
            trust += self.head_speed_px_per_s * extra_lead_s

        point, self._last_keypoint_ts_s = _select_aim_point(
            control,
            ctx,
            now_s,
            self._last_keypoint_ts_s,
            self.limits.max_predict_age_ms,
            aim_point=self.limits.aim_point,
            predict_trust_radius_px=trust,
            extra_lead_s=extra_lead_s,
        )
        return point


class MouseInput(ctypes.Structure):
    _fields_ = [
        ("dx", wintypes.LONG),
        ("dy", wintypes.LONG),
        ("mouseData", wintypes.DWORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ctypes.POINTER(ctypes.c_ulong)),
    ]


class Input(ctypes.Structure):
    _fields_ = [
        ("type", wintypes.DWORD),
        ("mi", MouseInput),
    ]


class WindowsSendInputExecutor:
    """Steers the Windows cursor toward the detected head.

    Aim point: with `aim_point="auto"` (default) the executor follows the
    server's Kalman-smoothed, latency-compensated `predicted_x/y` whenever
    the packet carries one within `predict_trust_radius_px` of the measured
    head — detection noise is filtered server-side, and the fresh→hold
    transition follows ONE continuous trajectory instead of stuttering
    between raw and predicted points. It falls back to the raw head when the
    prediction is absent (old servers) or diverged.

    Motion: `FollowPlanner` — full-speed approach beyond `snap_radius_px`
    (instant lock-on), first-order exponential convergence inside it (no
    overshoot by construction), hysteresis deadzone at rest (no dither),
    sub-pixel residual carry (no rounding stall), plus the burst and px/s
    clamps.

    Uses `SetCursorPos` for the actual move: it writes absolute screen
    coordinates and bypasses the OS pointer-acceleration curve that
    `SendInput` MOUSEEVENTF_MOVE would otherwise apply.
    """

    INPUT_MOUSE = 0
    MOUSEEVENTF_MOVE = 0x0001

    def __init__(self, limits: ExecutorLimits | None = None) -> None:
        self.limits = limits or ExecutorLimits()
        self._planner = FollowPlanner(self.limits)
        self._selector = AimSelector(self.limits)
        self._aim_ctx: Optional[AimContext] = None
        # Coast basis: (aim_x, aim_y, vx, vy, t_apply_s, gain) of the last
        # applied packet, in SCREEN px / px-per-s. Inter-packet ticks
        # extrapolate the aim from here — never incrementally, so repeated
        # coast calls cannot compound drift.
        self._coast_basis: Optional[
            tuple[float, float, float, float, float, float]
        ] = None
        self._user32 = ctypes.windll.user32

    def set_aim_context(self, ctx: AimContext) -> None:
        self._aim_ctx = ctx

    def apply(self, control: ControlPacket) -> None:
        if not control.valid or control.mode != "track":
            return
        ctx = self._aim_ctx
        if ctx is None or ctx.scale <= 0:
            return

        now = time.perf_counter()
        extra_lead_s = self._residual_lead_s(control)
        resolved = self._selector.select(control, ctx, now, extra_lead_s=extra_lead_s)
        if resolved is None:
            self._coast_basis = None
            return
        target_x, target_y = resolved
        gain = min(1.0, max(0.0, float(getattr(control, "aim_weight", 1.0))))

        # Refresh the coast basis even if this frame's step rounds to zero —
        # the server's Kalman velocity is the freshest motion truth we have.
        # At rest the server velocity deadband zeroes it: coasting holds.
        self._coast_basis = (
            target_x,
            target_y,
            float(getattr(control, "predicted_vx", 0.0)) / ctx.scale,
            float(getattr(control, "predicted_vy", 0.0)) / ctx.scale,
            now,
            gain,
        )

        self._step_toward(target_x, target_y, now, gain)

    def coast(self) -> None:
        """One inter-packet micro-step toward the last aim point extrapolated
        along its server velocity. Called by the control-exec thread on ticks
        where no packet arrived (~125 Hz), so a fast target is pursued
        continuously between inference results instead of in inference-rate
        jumps. Hard-bounded by `coast_max_ms` since the last applied packet;
        a stop()/lost/watchdog clears the basis entirely."""
        ctx = self._aim_ctx
        if ctx is None or ctx.scale <= 0:
            return
        now = time.perf_counter()
        target = _coast_point(self._coast_basis, now, self.limits.coast_max_ms)
        if target is None:
            return
        self._step_toward(target[0], target[1], now, target[2])

    def _step_toward(self, target_x: float, target_y: float, now: float, gain: float) -> None:
        point = wintypes.POINT()
        if not self._user32.GetCursorPos(ctypes.byref(point)):
            return
        dx, dy = self._planner.plan(target_x - point.x, target_y - point.y, now, gain=gain)
        if dx == 0 and dy == 0:
            return
        self._user32.SetCursorPos(point.x + dx, point.y + dy)

    def _residual_lead_s(self, control: ControlPacket) -> float:
        """Seconds of UNMODELED frame age: (now − capture_ts) minus the
        horizon the server already predicted ahead, clamped to
        [0, max_extra_lead_ms]. Both timestamps live on this machine's clock
        (capture is stamped client-side in every mode), so this is skew-free.
        Old servers publish pred_horizon_ms=0 → returns 0 → legacy behaviour."""
        cap = max(0.0, self.limits.max_extra_lead_ms) / 1000.0
        horizon_ms = float(getattr(control, "pred_horizon_ms", 0.0))
        if cap <= 0.0 or horizon_ms <= 0.0 or not control.timestamp_capture_ns:
            return 0.0
        age_s = (time.time_ns() - control.timestamp_capture_ns) / 1e9
        extra = age_s - horizon_ms / 1000.0
        if extra <= 0.0:
            return 0.0
        return min(cap, extra)

    def stop(self) -> None:
        self._planner.reset()
        self._selector.reset()
        self._coast_basis = None


def _coast_point(
    basis: Optional[tuple[float, float, float, float, float, float]],
    now_s: float,
    coast_max_ms: float,
) -> Optional[tuple[float, float, float]]:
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
    last_keypoint_ts_s: Optional[float],
    max_predict_age_ms: float,
) -> tuple[Optional[tuple[float, float]], Optional[float]]:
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
    last_keypoint_ts_s: Optional[float],
    max_predict_age_ms: float,
    *,
    aim_point: str = "auto",
    predict_trust_radius_px: float = 16.0,
    extra_lead_s: float = 0.0,
) -> tuple[Optional[tuple[float, float]], Optional[float]]:
    """Aim-point selection with the "auto" smoothing upgrade.

    "head" → exactly `_resolve_target_point` (raw measurement aiming).

    "auto" → on a fresh-keypoint frame, prefer the server's Kalman-smoothed
    + latency-compensated `predicted_x/y` when the packet carries one (new
    servers fill it on every track frame) AND it lies within
    `predict_trust_radius_px` of the measured head. Detection noise is then
    absorbed by the server filter instead of buzzing the cursor, and the
    fresh→hold handover follows one continuous trajectory. The freshness
    anchor still updates on every fresh keypoint, and hold frames keep the
    exact legacy age-gated behaviour — so the safety contract (never coast
    past `max_predict_age_ms`) is unchanged. Old servers leave predicted_x/y
    at 0 on fresh frames, which fails the trust check and falls back to the
    raw head: fully backward compatible.
    """
    if aim_point != "auto":
        return _resolve_target_point(
            control, ctx, now_s, last_keypoint_ts_s, max_predict_age_ms
        )
    if not control.keypoint_valid:
        point, anchor = _resolve_target_point(
            control, ctx, now_s, last_keypoint_ts_s, max_predict_age_ms
        )
        if point is not None and extra_lead_s > 0.0:
            # Hold frame followed beyond the server's horizon: keep walking
            # the prediction along the server velocity for the residual age.
            # Bounded by max_extra_lead_ms upstream and max_predict_age_ms
            # here (point is None past it), on top of the server's own
            # 260 px offset clamp — the coast can lead, never run away.
            point = (
                point[0] + control.predicted_vx * extra_lead_s / ctx.scale,
                point[1] + control.predicted_vy * extra_lead_s / ctx.scale,
            )
        return point, anchor

    has_prediction = (
        control.prediction_valid
        or control.predicted_x != 0.0
        or control.predicted_y != 0.0
    )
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
        if omag > allow and omag > 0.0:
            k = allow / omag
            ox *= k
            oy *= k
        screen_x = (ctx.roi_x + control.head_x + ox) / ctx.scale
        screen_y = (ctx.roi_y + control.head_y + oy) / ctx.scale
        return (screen_x, screen_y), now_s
    screen_x = (ctx.roi_x + control.head_x) / ctx.scale
    screen_y = (ctx.roi_y + control.head_y) / ctx.scale
    return (screen_x, screen_y), now_s
