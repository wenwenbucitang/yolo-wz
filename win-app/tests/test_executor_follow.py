"""Unit tests for the cursor follow planner and aim-point selection.

Everything here is OS-free: `FollowPlanner` and `_select_aim_point` are pure
logic, so the no-overshoot / no-jitter / lock-on-speed guarantees the live
`WindowsSendInputExecutor` relies on are pinned down deterministically.
"""
from __future__ import annotations

import math
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.executor import (  # noqa: E402
    AimContext,
    ExecutorLimits,
    FollowPlanner,
    _select_aim_point,
)
from app.protocol import ControlPacket  # noqa: E402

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
                self.assertLessEqual(
                    cx, dist + 1e-9, f"overshot static target at distance {dist}"
                )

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
        self.assertLess(math.hypot(tx - cx, ty - cy), 4.0, f"must converge near ({tx},{ty}); dist={target_dist}")


class TestLockOnSpeed(unittest.TestCase):
    """Large errors must close almost entirely in one frame (instant lock-on)."""

    def test_first_frame_closes_excess_beyond_snap_radius(self):
        lim = _limits()
        planner = FollowPlanner(lim)
        sx, _ = planner.plan(200.0, 0.0, 0.0)
        # Profile: (dist - snap) + snap*frac. With dist=200, snap=64 the step
        # must close at least the 136 px excess.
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
        planner.plan(1000.0, 0.0, 0.0)          # arms the clock (nominal dt)
        sx, _ = planner.plan(1000.0, 0.0, DT)   # real dt = 1/60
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
                planner.plan(2.5, 0.0, k * DT), (0, 0),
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
            r = rng.uniform(0.0, 2.9)        # radial noise inside the band
            a = rng.uniform(0.0, 2 * math.pi)
            sx, sy = planner.plan(r * math.cos(a), r * math.sin(a), k * DT)
            moved += abs(sx) + abs(sy)
        self.assertEqual(moved, 0, "deadzone hysteresis must silence rest noise")


class TestSubPixelResidual(unittest.TestCase):
    def test_slow_drift_still_moves(self):
        """A 0.4 px/frame commanded step must not round to zero forever."""
        planner = FollowPlanner(
            _limits(deadzone_px=0.0, deadzone_exit_px=0.0, smooth_tau_ms=1000.0)
        )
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
            max(cursor), final + 1.0,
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


class TestAimPointSelection(unittest.TestCase):
    CTX = AimContext(roi_x=1000.0, roi_y=500.0, scale=1.0)

    def _select(self, control, *, aim="auto", last_ts=None, now=10.0, trust=64.0):
        return _select_aim_point(
            control, self.CTX, now, last_ts, 40.0,
            aim_point=aim, predict_trust_radius_px=trust,
        )

    def test_auto_prefers_smoothed_prediction(self):
        control = _control(
            head_x=100.0, head_y=50.0,
            prediction_valid=False,        # fresh frame: flag stays False
            predicted_x=104.0, predicted_y=52.0,  # new server fills it anyway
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

    def test_auto_distrusts_diverged_prediction(self):
        control = _control(
            head_x=100.0, head_y=50.0,
            predicted_x=400.0, predicted_y=300.0,  # 390 px from head
        )
        (point, _) = self._select(control)
        self.assertAlmostEqual(point[0], 1000.0 + 100.0, msg="diverged prediction must be ignored")

    def test_head_mode_is_legacy(self):
        control = _control(
            head_x=100.0, head_y=50.0, predicted_x=104.0, predicted_y=52.0,
            prediction_valid=True,
        )
        (point, _) = self._select(control, aim="head")
        self.assertAlmostEqual(point[0], 1000.0 + 100.0)

    def test_hold_frame_age_gate_unchanged(self):
        control = _control(
            keypoint_valid=False, prediction_valid=True,
            predicted_x=104.0, predicted_y=52.0,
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
            keypoint_valid=False, prediction_valid=True,
            predicted_x=104.0, predicted_y=52.0,
        )
        (point, ts) = self._select(control, last_ts=None)
        self.assertIsNone(point)
        self.assertIsNone(ts)


if __name__ == "__main__":
    unittest.main()
