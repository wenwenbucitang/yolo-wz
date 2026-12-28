import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from app.stillness import Stillness


def point(ts, x=320.0, y=240.0, *, track=1, kind="measured"):
    return SimpleNamespace(
        timestamp_capture_ns=ts,
        valid=kind != "lost",
        mode="track" if kind != "lost" else "lost",
        track_id=track,
        keypoint_valid=kind == "measured",
        prediction_valid=kind == "predicted",
        head_x=x,
        head_y=y,
    )


class StillnessTests(unittest.TestCase):
    def setUp(self):
        self.now = 42.0
        self.wall = 100
        self.enterContext(patch("app.stillness.time", SimpleNamespace(monotonic=lambda: self.now)))
        self.enterContext(patch("app.stillness.now_ns", lambda: self.wall))
        self.test = Stillness()

    def start(self):
        self.test.start()
        self.wall += 100

    def test_only_fresh_measurements_and_coverage(self):
        self.test.observe(point(99))
        self.assertEqual(self.test.snapshot()["state"], "idle")
        self.start()
        for ts in (99, 100, 201):
            self.test.observe(point(ts))
        for i in range(10):
            sign = (-1) ** i
            # Large offsets make sum(x²) - n*mean(x)² numerically unreliable.
            self.test.observe(point(101 + i, 1e10 + 3 * sign, 1e10 + 4 * sign))
        self.test.observe(point(110, track=3))
        self.test.observe(point(109, track=3))
        self.test.observe(point(111, kind="predicted"))
        self.test.observe(point(112, kind="lost", track=-1))
        self.test.observe(point(113, x=float("nan")))
        self.now += 1.5
        running = self.test.snapshot()
        self.assertEqual(running["remaining_s"], 1.5)
        self.assertEqual(running["state"], "running")
        self.assertIsNone(running["rms_px"])
        self.now += 1.5
        self.test.observe(point(114, track=2))
        done = self.test.snapshot()
        self.assertEqual(done["state"], "done")
        self.assertEqual((done["samples"], done["total"]), (10, 13))
        self.assertAlmostEqual(done["rms_px"], 5, places=5)
        self.test.cancel()
        self.assertEqual(self.test.snapshot(), done)
        json.dumps(done, allow_nan=False)

    def test_target_switch_invalidates_until_manual_restart(self):
        self.start()
        self.test.observe(point(101))
        self.test.observe(point(102, kind="lost", track=-1))
        self.test.observe(point(103, track=2))
        self.test.observe(point(104))
        result = self.test.snapshot()
        self.assertEqual(result["state"], "invalid")
        self.assertIn("切换", result["reason"])
        self.assertEqual(result["samples"], 1)
        self.assertIsNone(result["rms_px"])
        self.start()
        for i in range(10):
            self.test.observe(point(201 + i, track=2))
        self.now += 3
        self.test.cancel()
        done = self.test.snapshot()
        self.assertEqual(done["state"], "done")
        self.assertEqual(done["rms_px"], 0.0)
        self.assertEqual(done["total"], 10)

    def test_timeout_without_frames_and_too_few_samples(self):
        for count in (0, 9):
            self.start()
            for i in range(count):
                self.test.observe(point(self.wall - count + i))
            self.now += 3
            result = self.test.snapshot()
            self.assertEqual(result["state"], "invalid")
            self.assertEqual(result["samples"], count)
            self.assertEqual(result["remaining_s"], 0.0)
            self.assertIsNone(result["rms_px"])
            self.assertTrue(result["reason"])

    def test_cancel_interrupts_only_active_window(self):
        self.test.cancel()
        self.assertEqual(self.test.snapshot()["state"], "idle")
        self.start()
        self.test.cancel()
        self.assertEqual(self.test.snapshot()["state"], "invalid")
        self.assertIn("取消", self.test.snapshot()["reason"])
