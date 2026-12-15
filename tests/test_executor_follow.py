"""Unit tests for the cursor follow planner and aim-point selection.

Everything here is OS-free: `FollowPlanner` and `_select_aim_point` are pure
logic, so the no-overshoot / no-jitter / lock-on-speed guarantees the live
`WindowsSendInputExecutor` relies on are pinned down deterministically.
"""

from __future__ import annotations

import math
import unittest

from app.executor import (
    AimContext,
    AimSelector,
    ExecutorLimits,
    FollowPlanner,
    _select_aim_point,
)
from server.protocol import ControlPacket

DT = 1.0 / 60.0


def _limits(**overrides) -> ExecutorLimits:
    return ExecutorLimits(**overrides)


def _control(**overrides) -> ControlPacket:
    fields = dict(
        frame_id=1,
        timestamp_capture_ns=0,
        timestamp_server_recv_ns=0,
        timestamp_infer_end_ns=0,
        timestamp_track_end_ns=0,
        timestamp_control_end_ns=0,
        timestamp_server_send_ns=0,
        valid=True,
        target_id=1,
        dx=0.0,
        dy=0.0,
        confidence=0.9,
        mode="track",
        latency_estimate_ms=0.0,
        keypoint_valid=True,
        head_x=100.0,
        head_y=50.0,
    )
    fields.update(overrides)
    return ControlPacket(**fields)


def _converge(planner: FollowPlanner, x: float, y: float, frames: int = 240):
    """Drive the planner against a STATIC target; return per-frame cursor
    positions. The cursor starts at (0, 0)."""
    cx, cy = 0.0, 0.0
    track = []
    for k in range(frames):
        sx, sy = planner.plan(x - cx, y - cy, k * DT)
        cx += sx
        cy += sy
        track.append((cx, cy))
    return track


class TestNoOvershoot(unittest.TestCase):
    """|step| never exceeds |error| → a static target is never passed."""

    def test_never_passes_static_target(self):
        for dist in (5.0, 30.0, 64.0, 200.0, 1000.0):
            planner = FollowPlanner(_limits())
            track = _converge(planner, dist, 0.0)
            for cx, _ in track:
                self.assertLessEqual(cx, dist + 1e-9, f"overshot static target at distance {dist}")

    def test_monotonic_approach(self):
        planner = FollowPlanner(_limits())
        prev_err = 200.0
        cx = 0.0
        for k in range(120):
            sx, _ = planner.plan(200.0 - cx, 0.0, k * DT)
            cx += sx
            err = abs(200.0 - cx)
            self.assertLessEqual(err, prev_err + 1e-9, "error must never grow")
            prev_err = err

    def test_diagonal_no_overshoot(self):
        planner = FollowPlanner(_limits())
        tx, ty = 150.0, -90.0
        target_dist = math.hypot(tx, ty)
        cx = cy = 0.0
        for k in range(240):
            sx, sy = planner.plan(tx - cx, ty - cy, k * DT)
            step = math.hypot(sx, sy)
            remaining = math.hypot(tx - cx, ty - cy)
            self.assertLessEqual(step, remaining + 1.0, "integer rounding margin only")
            cx += sx
            cy += sy
        self.assertLess(
            math.hypot(tx - cx, ty - cy), 4.0, f"must converge near ({tx},{ty}); dist={target_dist}"
        )


class TestLockOnSpeed(unittest.TestCase):
    """Large errors must close almost entirely in one frame (instant lock-on)."""

    def test_first_frame_closes_excess_beyond_snap_radius(self):
        lim = _limits()
        planner = FollowPlanner(lim)
        sx, _ = planner.plan(200.0, 0.0, 0.0)
        # The easing radius only applies to the final part of the approach.
        self.assertGreaterEqual(sx, 200.0 - lim.snap_radius_px - 1)

    def test_converges_fast_from_200px(self):
        planner = FollowPlanner(_limits())
        track = _converge(planner, 200.0, 0.0)
        # within 5 px of the target in <= 10 frames (~167ms)
        for k, (cx, _) in enumerate(track):
            if abs(200.0 - cx) <= 5.0:
                self.assertLessEqual(k, 10, "lock-on too slow")
                return
        self.fail("never converged to within 5 px")

    def test_burst_clamp_direction_preserved(self):
        planner = FollowPlanner(_limits(max_dx=50.0, max_dy=50.0))
        sx, sy = planner.plan(400.0, 300.0, 0.0)
        # direction 4:3 must be preserved by the direction-preserving clamp
        self.assertAlmostEqual(sx / sy, 4.0 / 3.0, places=1)
        self.assertLessEqual(abs(sx), 50.0)
        self.assertLessEqual(abs(sy), 50.0)

    def test_rate_budget_enforced(self):
        lim = _limits(max_rate_px_per_s=600.0)
        planner = FollowPlanner(lim)
        planner.plan(1000.0, 0.0, 0.0)  # arms the clock (nominal dt)
        sx, _ = planner.plan(1000.0, 0.0, DT)  # real dt = 1/60
        self.assertLessEqual(abs(sx), 600.0 * DT + 1.0)


class TestRestHysteresis(unittest.TestCase):
    """No dither at rest: enter at deadzone_px, leave only past exit_px."""

    def test_rests_inside_enter_threshold(self):
        planner = FollowPlanner(_limits(deadzone_px=1.0, deadzone_exit_px=3.0))
        self.assertEqual(planner.plan(0.5, 0.5, 0.0), (0, 0))

    def test_noise_between_thresholds_does_not_wake(self):
        planner = FollowPlanner(_limits(deadzone_px=1.0, deadzone_exit_px=3.0))
        planner.plan(0.5, 0.0, 0.0)  # enter rest
        # 2.5 px of "noise" — above enter, below exit — must NOT move.
        for k in range(1, 30):
            self.assertEqual(
                planner.plan(2.5, 0.0, k * DT),
                (0, 0),
                "noise inside the hysteresis band must not wake the cursor",
            )

    def test_wakes_past_exit_threshold(self):
        planner = FollowPlanner(_limits(deadzone_px=1.0, deadzone_exit_px=3.0))
        planner.plan(0.5, 0.0, 0.0)  # enter rest
        sx, sy = planner.plan(20.0, 0.0, DT)
        self.assertGreater(abs(sx) + abs(sy), 0, "real motion must wake the cursor")

    def test_rest_jitter_rms_is_zero(self):
        """Measurement noise bounded by the hysteresis band → zero output.

        (Noise that exceeds deadzone_exit_px is indistinguishable from real
        motion and SHOULD wake the cursor, so the guarantee is scoped to the
        band — that is the limit-cycle the hysteresis exists to kill.)"""
        import random

        rng = random.Random(7)
        planner = FollowPlanner(_limits(deadzone_px=1.0, deadzone_exit_px=3.0))
        planner.plan(0.0, 0.0, 0.0)  # converged → rest
        moved = 0
        for k in range(1, 300):
            r = rng.uniform(0.0, 2.9)  # radial noise inside the band
            a = rng.uniform(0.0, 2 * math.pi)
            sx, sy = planner.plan(r * math.cos(a), r * math.sin(a), k * DT)
            moved += abs(sx) + abs(sy)
        self.assertEqual(moved, 0, "deadzone hysteresis must silence rest noise")


class TestSubPixelResidual(unittest.TestCase):
    def test_slow_drift_still_moves(self):
        """A 0.4 px/frame commanded step must not round to zero forever."""
        planner = FollowPlanner(_limits(deadzone_px=0.0, deadzone_exit_px=0.0, smooth_tau_ms=1000.0))
        total = 0
        for k in range(60):
            sx, _ = planner.plan(25.0, 0.0, k * DT)  # tiny frac of 25 px
            total += sx
        self.assertGreater(total, 5, "sub-pixel residual must accumulate into motion")

    def test_frame_rate_independence(self):
        """30 FPS and 60 FPS must land in the same place after the same time."""

        def run(fps: int) -> float:
            dt = 1.0 / fps
            planner = FollowPlanner(_limits(deadzone_px=0.0, deadzone_exit_px=0.0))
            cx = 0.0
            for k in range(int(0.5 * fps)):  # 500 ms
                sx, _ = planner.plan(40.0 - cx, 0.0, k * dt)
                cx += sx
            return cx

        self.assertLess(abs(run(30) - run(60)), 3.0)


class TestVelocityFeedForward(unittest.TestCase):
    """FF must close pursuit lag on moving targets without ever buying that
    speed back as overshoot (the step is clamped to the remaining error)."""

    def _chase(self, aim_track):
        planner = FollowPlanner(_limits())
        cx = 0.0
        cursor = []
        for k, ax in enumerate(aim_track):
            sx, _ = planner.plan(ax - cx, 0.0, k * DT)
            cx += sx
            cursor.append(cx)
        return cursor

    def test_chases_moving_target_with_small_lag(self):
        v = 600.0  # px/s
        track = [v * DT * k for k in range(180)]
        cursor = self._chase(track)
        lags = [track[k] - cursor[k] for k in range(60, 180)]
        self.assertLess(max(lags), 12.0, "FF must keep pursuit lag small")
        self.assertGreaterEqual(min(lags), -1.0, "must never lead the aim point")

    def test_no_overshoot_when_target_stops(self):
        v = 900.0
        track = [v * DT * k for k in range(90)]
        final = track[-1]
        track += [final] * 90
        cursor = self._chase(track)
        self.assertLessEqual(
            max(cursor),
            final + 1.0,
            "FF momentum must never carry the cursor past a stopped target",
        )
        self.assertLess(abs(final - cursor[-1]), 4.0, "must settle on the stop point")

    def test_ff_disabled_still_converges(self):
        planner = FollowPlanner(_limits(velocity_ff=0.0))
        cx = 0.0
        for k in range(120):
            sx, _ = planner.plan(120.0 - cx, 0.0, k * DT)
            cx += sx
        self.assertLess(abs(120.0 - cx), 4.0)

    def test_momentum_cannot_steer_away_after_turn(self):
        for error in ((-5.0, 0.0), (0.0, 5.0)):
            with self.subTest(error=error):
                planner = FollowPlanner(_limits())
                for k in range(20):
                    planner.plan(20.0, 0.0, k * DT)
                dx, dy = planner.plan(*error, 20 * DT)
                self.assertGreater(dx * error[0] + dy * error[1], 0)
                self.assertEqual(dx * error[1] - dy * error[0], 0)


class TestAimPointSelection(unittest.TestCase):
    CTX = AimContext(roi_x=1000.0, roi_y=500.0, scale=1.0)

    def _select(self, control, *, aim="auto", last_ts=None, now=10.0, trust=64.0):
        return _select_aim_point(
            control,
            self.CTX,
            now,
            last_ts,
            40.0,
            aim_point=aim,
            predict_trust_radius_px=trust,
        )

    def test_auto_prefers_smoothed_prediction(self):
        control = _control(
            head_x=100.0,
            head_y=50.0,
            prediction_valid=False,  # fresh frame: flag stays False
            predicted_x=104.0,
            predicted_y=52.0,  # new server fills it anyway
        )
        (point, ts) = self._select(control)
        self.assertIsNotNone(point)
        self.assertAlmostEqual(point[0], 1000.0 + 104.0)
        self.assertAlmostEqual(point[1], 500.0 + 52.0)
        self.assertEqual(ts, 10.0, "fresh keypoint must refresh the anchor")

    def test_auto_falls_back_to_head_on_old_server(self):
        """Old servers leave predicted_x/y at 0 on fresh frames."""
        control = _control(head_x=100.0, head_y=50.0, predicted_x=0.0, predicted_y=0.0)
        (point, _) = self._select(control)
        self.assertAlmostEqual(point[0], 1000.0 + 100.0)
        self.assertAlmostEqual(point[1], 500.0 + 50.0)

    def test_auto_caps_diverged_prediction(self):
        """A prediction far from the head can displace the aim by at most the
        trust allowance, in the prediction's direction (cap, not reject)."""
        control = _control(
            head_x=100.0,
            head_y=50.0,
            predicted_x=400.0,
            predicted_y=300.0,  # 390 px from head
        )
        (point, _) = self._select(control, trust=64.0)
        off = math.hypot(point[0] - (1000.0 + 100.0), point[1] - (500.0 + 50.0))
        self.assertLessEqual(off, 64.0 + 1e-6, "offset must be capped at the allowance")
        self.assertGreater(off, 60.0, "cap should bind (offset ≈ allowance)")
        # Direction preserved: toward the prediction (positive x and y).
        self.assertGreater(point[0], 1000.0 + 100.0)
        self.assertGreater(point[1], 500.0 + 50.0)

    def test_head_mode_is_legacy(self):
        control = _control(
            head_x=100.0,
            head_y=50.0,
            predicted_x=104.0,
            predicted_y=52.0,
            prediction_valid=True,
        )
        (point, _) = self._select(control, aim="head")
        self.assertAlmostEqual(point[0], 1000.0 + 100.0)

    def test_hold_frame_age_gate_unchanged(self):
        control = _control(
            keypoint_valid=False,
            prediction_valid=True,
            predicted_x=104.0,
            predicted_y=52.0,
        )
        # within age → coast on prediction
        (point, ts) = self._select(control, last_ts=9.99)
        self.assertIsNotNone(point)
        self.assertAlmostEqual(point[0], 1000.0 + 104.0)
        self.assertEqual(ts, 9.99, "coasting must not refresh the anchor")
        # past age → halt
        (point, _) = self._select(control, last_ts=9.0)
        self.assertIsNone(point)

    def test_hold_without_anchor_halts(self):
        control = _control(
            keypoint_valid=False,
            prediction_valid=True,
            predicted_x=104.0,
            predicted_y=52.0,
        )
        (point, ts) = self._select(control, last_ts=None)
        self.assertIsNone(point)
        self.assertIsNone(ts)


class TestAimSelectorDynamicGate(unittest.TestCase):
    """The trust allowance must scale with MEASURED head speed and collapse
    within a couple of frames of a stop — the property that lets a fast
    target keep its latency-compensation lead (跟得紧) without buying it back
    as sail-past when it stops (不过冲)."""

    CTX = AimContext(roi_x=0.0, roi_y=0.0, scale=1.0)

    def _run(self, frames):
        sel = AimSelector(ExecutorLimits())
        out = []
        for k, (head, pred) in enumerate(frames):
            control = _control(head_x=head, head_y=0.0, predicted_x=pred, predicted_y=0.0)
            out.append(sel.select(control, self.CTX, k * DT))
        return sel, out

    def test_fast_target_keeps_prediction_lead(self):
        v = 1500.0
        lead = 45.0  # ≈ v * 30ms
        frames = [(v * DT * k, v * DT * k + lead) for k in range(30)]
        sel, out = self._run(frames)
        self.assertGreater(sel.head_speed_px_per_s, 1000.0)
        # Steady state: aim ≈ prediction (full lead admitted).
        head_x = frames[-1][0]
        self.assertGreater(
            out[-1][0] - head_x, lead - 2.0, "fast target must keep the server's full lead"
        )

    def test_speed_does_not_expand_trust_behind_measurement(self):
        frames = [(100 + 15 * k, 70 + 15 * k) for k in range(20)]
        sel, out = self._run(frames)
        self.assertGreater(sel.head_speed_px_per_s, 800.0)
        self.assertAlmostEqual(frames[-1][0] - out[-1][0], sel.limits.predict_trust_radius_px)

    def test_velocity_uses_capture_intervals_even_if_results_arrive_in_bursts(self):
        regular, bursty = AimSelector(_limits()), AimSelector(_limits())
        for k in range(16):
            control = _control(timestamp_capture_ns=1_000_000_000 + k * 20_000_000, head_x=10 * k)
            regular.select(control, self.CTX, 1.030 + k * 0.020)
            bursty.select(control, self.CTX, 1.030 + k * 0.020 + (k % 2) * 0.018)
        self.assertAlmostEqual(regular.head_speed_px_per_s, bursty.head_speed_px_per_s)
        self.assertAlmostEqual(bursty.head_speed_px_per_s, 500.0, delta=1.0)

    def test_reversal_cancels_stale_lead_and_coasting(self):
        sel, _ = self._run([(100 + 20 * k, 135 + 20 * k) for k in range(12)])
        control = _control(head_x=300, head_y=0, predicted_x=355, predicted_vx=1200)
        point = sel.select(control, self.CTX, 12 * DT, extra_lead_s=0.015)
        self.assertLessEqual(point[0], control.head_x + sel.limits.predict_trust_radius_px)
        self.assertEqual(sel.coast_velocity(control), (0.0, 0.0))

    def test_stop_collapses_allowance_within_frames(self):
        v = 1500.0
        lead = 45.0
        frames = [(v * DT * k, v * DT * k + lead) for k in range(30)]
        stop_x = frames[-1][0]
        # Target freezes; server prediction keeps (stale) full lead for a while.
        frames += [(stop_x, stop_x + lead)] * 12
        sel, out = self._run(frames)
        self.assertLess(sel.head_speed_px_per_s, 200.0, "head-speed EMA must collapse at a stop")
        offsets = [out[30 + i][0] - stop_x for i in range(12)]
        self.assertLess(
            offsets[-1],
            sel.limits.predict_trust_radius_px + 1.0,
            f"aim must fall back to ≈head within a few frames of a stop (offsets={['%.0f' % o for o in offsets]})",
        )
