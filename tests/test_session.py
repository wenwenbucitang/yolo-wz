import threading
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from app.capture import Roi, ScreenCapture
from app.executor import CursorExecutor, ExecutorLimits, FollowPlanner
from app.local_pipeline import LocalPipelineTransport
from app.main import RunConfig, _why_stop, run
from app.platform_io import make_pointer, select_platform
from app.session import Session, Settings
from server.common import LatencyStat, LatestSlot
from server.protocol import ControlPacket, VideoPacket, now_ns


def sample(ts=None):
    return ControlPacket(
        1,
        ts or now_ns(),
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
        keypoint_valid=True,
        head_x=85,
        head_y=85,
    )


class BoundaryTests(unittest.TestCase):
    def setUp(self):
        self.session = Session(Settings())
        self.pointer = Mock()
        self.pointer.held.return_value = True
        self.pointer.escape.return_value = False
        self.pointer.position.return_value = (40, 40)
        self.executor = CursorExecutor(
            ExecutorLimits(), self.pointer, Roi(0, 0, 100, 100), self.session, 120
        )

    def test_axes_and_gain(self):
        self.session.update(Settings(speed_x=0))
        self.executor.apply(sample())
        x, y = self.pointer.move.call_args.args
        self.assertEqual(x, 40)
        self.assertGreater(y, 40)
        for speed in (0, 0.25, 1):
            planner = FollowPlanner(ExecutorLimits(speed_y=speed))
            dx, dy = planner.plan(100, 100, 1)
            self.assertAlmostEqual(dy, dx * speed, delta=1)

    def test_roi_and_release(self):
        p = sample()
        p.head_x = 100
        self.executor.apply(p)
        self.pointer.position.return_value = (-1, 40)
        self.executor.apply(sample())
        self.pointer.position.return_value = (40, 40)
        self.pointer.held.return_value = False
        self.executor.apply(sample())
        self.pointer.move.assert_not_called()

    def test_projection_cannot_make_outside_measurement_valid(self):
        p = sample()
        p.head_x = 101
        p.prediction_valid = True
        p.predicted_x = p.predicted_y = 85
        self.executor.apply(p)
        self.executor.coast()
        self.pointer.move.assert_not_called()

    def test_reject_wrapping_native_coordinates(self):
        for region in ((2**32, 0, 64, 64), (0, -(2**32), 64, 64), (0, 0, -1, 0)):
            with self.assertRaises(ValueError):
                RunConfig(roi=region).validate()
        with self.assertRaises(ValueError):
            RunConfig(capture_output_index=-1, capture_method="native_dxgi", roi=(0, 0, 1, 1)).validate()

    def test_stop_and_pause(self):
        old = sample()
        self.session.pause(True)
        self.executor.apply(sample())
        self.session.pause(False)
        self.executor.apply(old)
        self.session.cancel()
        self.executor.apply(sample())
        self.pointer.move.assert_not_called()

    def test_escape(self):
        self.pointer.escape.return_value = True
        self.executor.apply(sample())
        self.assertTrue(self.session.stop.is_set())
        self.pointer.move.assert_not_called()

    def test_age_and_nan(self):
        for offset in (-200_000_000, 200_000_000):
            p = sample(now_ns() + offset)
            self.assertTrue(_why_stop(p, now_ns(), 120))
            self.executor.apply(p)
        p = sample()
        p.predicted_vy = float("nan")
        self.assertTrue(_why_stop(p, now_ns(), 120))
        self.pointer.move.assert_not_called()

    def test_configuration(self):
        with self.assertRaises(ValueError):
            RunConfig(execute=True, local_enabled=False).validate()
        with self.assertRaises(ValueError):
            Settings(conf=float("nan"))
        for key in ("off", "none", "escape"):
            with self.assertRaises(ValueError):
                make_pointer("windows", key)
        with patch("sys.platform", "win32"):
            self.assertEqual(select_platform(), "windows")
            with self.assertRaises(ValueError):
                select_platform("macos")

    def test_conf_invalidates_inflight_work(self):
        old = sample()
        self.session.update(Settings(conf=0.42))
        self.assertFalse(self.session.accepts(old.timestamp_capture_ns))
        self.executor.apply(old)
        self.pointer.move.assert_not_called()


class PipelineTests(unittest.TestCase):
    def test_slot_close_wakes_all(self):
        slot = LatestSlot()
        slot.put(1)
        slot.put(2)
        self.assertEqual(slot.overwrites, 1)
        self.assertEqual(slot.get(), 2)
        threads = [threading.Thread(target=slot.get, daemon=True) for _ in range(4)]
        for t in threads:
            t.start()
        slot.close()
        slot.put(3)
        self.assertIsNone(slot.get())
        for t in threads:
            t.join(1)
            self.assertFalse(t.is_alive())

    def test_metrics(self):
        stat = LatencyStat("test", capacity=4)
        self.assertEqual(stat.snapshot().mean, 0)
        for value in range(5):
            stat.record_value(value)
        self.assertEqual(stat.snapshot().mean, 2.5)
        self.assertEqual(stat.snapshot().p99, 4)

    def test_owned_buffer(self):
        pixels = bytearray([12, 23, 34, 255])
        cap = ScreenCapture(Roi(0, 0, 1, 1), codec="raw")
        cap._mss = SimpleNamespace(grab=lambda _: SimpleNamespace(size=(1, 1), raw=pixels))
        self.assertIs(cap._capture_mss().payload, pixels)
        cap.close()
        self.assertIsNone(cap._mss)

    def test_capture_to_dry_run_shutdown(self):
        cfg = RunConfig()
        session = Session(cfg.settings())
        pipe = Mock()
        pipe.detector.det_conf = 0.10

        def reply(p, _):
            result = sample(p.timestamp_capture_ns)
            result.frame_id = p.frame_id
            return result

        pipe.run.side_effect = reply
        pipe.metrics.format_line.return_value = ""
        transport = LocalPipelineTransport(pipe, session=session)
        applied = threading.Event()

        def packet():
            ts = now_ns()
            return VideoPacket(ts, ts, ts, 0, 1, 1, 0, 0, 1, 1, "raw", b"abc")

        with (
            patch("app.main.select_platform", return_value="macos"),
            patch("app.main.ScreenCapture") as capture,
            patch("app.main._create_transport", return_value=(transport, "local")),
            patch("app.main.make_pointer") as make,
            patch("app.main.DryRunExecutor.apply", side_effect=lambda p: applied.set()),
        ):
            capture.return_value.capture.side_effect = packet
            capture.return_value.last_grab_ms = capture.return_value.last_encode_ms = 0
            worker = threading.Thread(
                target=run, args=(cfg,), kwargs={"session": session, "log": lambda _: None}, daemon=True
            )
            worker.start()
            try:
                self.assertTrue(applied.wait(2))
                session.pause(True)
                session.update(Settings(conf=0.55))
                applied.clear()
                session.pause(False)
                self.assertTrue(applied.wait(2))
                self.assertEqual(pipe.detector.det_conf, 0.55)
            finally:
                session.cancel()
                worker.join(2)
            self.assertFalse(worker.is_alive())
            capture.return_value.close.assert_called_once()
            make.assert_not_called()
