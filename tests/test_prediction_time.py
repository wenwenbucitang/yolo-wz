"""Simulate capture and execution clocks without desktop access."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

from app.capture import Roi
from app.executor import CursorExecutor, ExecutorLimits
from app.session import Session, Settings
from server.protocol import ControlPacket


def sample(t_ms, x=200, *, measured=True, horizon=30, vx=600):
    return ControlPacket(
        1,
        round(t_ms * 1e6),
        0,
        0,
        0,
        0,
        0,
        True,
        1,
        0,
        0,
        0.9,
        "track",
        0,
        track_id=1,
        keypoint_valid=measured,
        head_x=x if measured else 0,
        head_y=240 if measured else 0,
        prediction_valid=not measured,
        predicted_x=x + vx * horizon / 1000,
        predicted_y=240,
        predicted_vx=vx,
        pred_horizon_ms=horizon,
    )


class PredictionTimeTests(unittest.TestCase):
    def setUp(self):
        self.clock = 1000
        self.enterContext(patch("app.executor.now_ns", lambda: round(self.clock * 1e6)))
        self.enterContext(
            patch("app.executor.time", SimpleNamespace(perf_counter=lambda: self.clock / 1000))
        )
        self.x = 200

        def move(x, y):
            self.x = x

        pointer = SimpleNamespace(
            position=lambda: (self.x, 240), held=lambda: True, escape=lambda: False, move=move
        )
        self.cursor = CursorExecutor(
            ExecutorLimits(), pointer, Roi(0, 0, 640, 480), Session(Settings()), 120
        )

    def test_hold_does_not_subtract_time_without_a_measurement_twice(self):
        self.clock = 1050
        self.cursor.apply(sample(1000))
        # 20 ms elapsed before the next capture. At application time the
        # last measurement is 70 ms old, so 50 ms of projection needs +20 ms.
        self.clock = 1070
        hold = sample(1020, measured=False, horizon=50)
        self.cursor.apply(hold)
        self.assertAlmostEqual(self.cursor._coast_basis[0], 242)
        # The executor may have missed a newer observation at 1040.
        self.clock = 1110
        self.cursor.apply(sample(1060, 224, measured=False, horizon=50))
        self.assertAlmostEqual(self.cursor._coast_basis[0], 266)
        self.clock = 1121
        self.cursor.apply(sample(1080, 224, measured=False, horizon=70))
        self.assertIsNone(self.cursor._coast_basis)

    def test_early_hold_and_clipped_velocity_never_rewind_past_measurement(self):
        self.clock = 1015
        self.cursor.apply(sample(1000))
        self.clock = 1035
        self.cursor.apply(sample(1020, measured=False, horizon=50))
        self.assertAlmostEqual(self.cursor._coast_basis[0], 221)
        self.clock = 1055
        fast = sample(1040, vx=2000)
        fast.predicted_x = 204
        self.cursor.apply(fast)
        self.assertGreaterEqual(self.cursor._coast_basis[0], 200)
        self.assertLessEqual(self.cursor._coast_basis[0], 204)

    def test_bounds_and_legacy_fallback(self):
        self.clock = 1115
        self.assertAlmostEqual(self.cursor._residual_lead_s(sample(1000)), 0.080)
        self.assertEqual(self.cursor._residual_lead_s(sample(1000, horizon=0)), 0)
        self.cursor.limits.early_lead_correction = 0
        self.assertEqual(self.cursor._residual_lead_s(sample(1100)), 0)
        self.assertAlmostEqual(self.cursor._residual_lead_s(sample(1065)), 0.020)
        self.cursor.limits.max_extra_lead_ms = 0
        self.assertEqual(self.cursor._residual_lead_s(sample(1065)), 0)
        self.assertEqual(self.cursor._residual_lead_s(sample(1100)), 0)

    def test_slow_velocity_noise_does_not_wake_resting_pointer(self):
        self.cursor.apply(sample(1000, vx=0))
        for i in range(1, 40):
            t = 1000 + 20 * i
            sign = (-1) ** i
            self.clock = t + 15 + 3 * sign
            self.cursor.apply(sample(t, 200 + sign, vx=20 * sign))
            self.clock += 8
            self.cursor.coast()
            self.assertEqual(self.x, 200)

    def test_short_latency_motion_then_sudden_stop(self):
        # The source moves by 10 px each frame at 60 Hz. After reaching
        # x=440, the old velocity persists through one inter-frame coast.
        errors, after_stop = [], []
        for k in range(45):
            t = 1000 + k * 1000 / 60
            x = min(440, 200 + 10 * k)
            self.clock = t + 15
            self.cursor.apply(sample(t, x, vx=600 if k <= 24 else 0))
            for tick in (0, 8, 16):
                self.clock = t + 15 + tick
                if tick:
                    self.cursor.coast()
                if 12 <= k < 22:
                    errors.append(abs(self.x - (x + 0.6 * (15 + tick))))
                if self.clock >= 1400:
                    after_stop.append(self.x - 440)
        self.assertLess(sum(errors) / len(errors), 5)
        self.assertLess(max(after_stop), 20)
        self.assertLessEqual(abs(after_stop[-1]), 3)
