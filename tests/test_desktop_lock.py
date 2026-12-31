"""Exercise acquisition, gating and native motion without sending desktop events."""

import threading
import time
import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock, patch

from app.capture import Roi
from app.executor import CursorExecutor, ExecutorLimits
from app.local_pipeline import LocalPipelineTransport
from app.main import ROOT, RunConfig, run
from app.platform_io import MacPointer
from app.session import Session, Settings
from app.tuning import TrackingOptions
from server.detector import PoseDetection
from server.main import build_pipeline, effective_args_from_config
from server.protocol import VideoPacket, now_ns


def pipeline(full_region=False):
    args = effective_args_from_config(str(ROOT / "configs/server.yaml"))
    args.model_path = args.engine_path = None
    args.synthetic = True
    replace(TrackingOptions.from_config({}), full_region=full_region).apply(args)
    pipe = build_pipeline(args)
    pipe.desktop_mode = True
    return pipe


def detection(x):
    return PoseDetection(
        int(x),
        (x - 20, 290, x + 20, 510),
        0.95,
        0,
        head_x=x,
        head_y=320,
        head_confidence=0.9,
        keypoint_valid=True,
        visible_count=3,
    )


def frame(i):
    ts = now_ns()
    return VideoPacket(i, ts, ts, ts, 640, 640, 0, 0, 640, 640, "raw", b"")


def pointer():
    p = Mock()
    p.held.return_value = True
    p.escape.return_value = False
    p.position.return_value = (320, 320)
    return p


class DesktopLockTests(unittest.TestCase):
    def test_out_of_range_lock_yields_to_visible_center_candidate(self):
        for keep_outer in (True, False):
            pipe = pipeline()
            observations = [detection(70)]
            pipe.detector = SimpleNamespace(detect=lambda _: observations)
            session = Session(Settings())
            ptr = pointer()
            ex = CursorExecutor(ExecutorLimits(), ptr, Roi(0, 0, 640, 640), session, 120)
            old = pipe.run(frame(1), now_ns())
            ex.apply(old)
            self.assertEqual(old.aim_weight, 0)
            self.assertEqual(session.pointer_status, "超出中心范围")
            ptr.move.assert_not_called()
            observations = ([detection(70)] if keep_outer else []) + [detection(355)]
            new = pipe.run(frame(2), now_ns())
            self.assertNotEqual(old.track_id, new.track_id)
            self.assertGreater(new.aim_weight, 0)
            # The center-zone gain ramps up from zero on acquisition.
            for i in range(3, 10):
                ex.apply(pipe.run(frame(i), now_ns()))
            self.assertGreater(session.pointer_moves, 0)
            self.assertGreater(ptr.move.call_args.args[0], 320)

    def test_entire_region_and_cursor_boundary(self):
        pipe = pipeline(full_region=True)
        pipe.detector = SimpleNamespace(detect=lambda _: [detection(70)])
        result = pipe.run(frame(1), now_ns())
        self.assertEqual(result.aim_weight, 1)
        s = Session(Settings())
        ptr = pointer()
        ex = CursorExecutor(ExecutorLimits(), ptr, Roi(0, 0, 640, 640), s, 120)
        ptr.position.return_value = (650, 320)
        ex.apply(result)
        self.assertEqual(s.pointer_status, "请将鼠标移入选区")
        self.assertEqual(s.pointer_moves, 0)
        ptr.position.return_value = (320, 320)
        ex.apply(pipe.run(frame(2), now_ns()))
        self.assertEqual(s.pointer_moves, 1)
        self.assertLess(ptr.move.call_args.args[0], 320)
        ptr.held.return_value = False
        ex.apply(pipe.run(frame(3), now_ns()))
        self.assertEqual(ptr.move.call_count, 1)

    def test_engagement_during_warmup_and_subsequent_reacquisition(self):
        # Real capture, inference and decision loops. Substitute only the devices and detections.
        pipe = pipeline(full_region=True)
        observed = [detection(70)]
        pipe.detector = SimpleNamespace(detect=lambda _: observed)
        cfg = RunConfig(execute=True, metrics_interval_s=0)
        s = Session(cfg.settings())
        ptr = pointer()
        ptr.held.return_value = False
        pressed_during_load = threading.Event()

        def prepare(*args):
            ptr.held.return_value = True
            pressed_during_load.set()
            return LocalPipelineTransport(pipe, session=s, metrics_interval_s=0), "local"

        def wait_for(fn):
            deadline = time.monotonic() + 3
            while not fn():
                if s.error:
                    raise s.error
                if time.monotonic() > deadline:
                    self.fail(f"Timed out: {s.pointer_status}, count={s.pointer_moves}")
                time.sleep(0.003)

        with (
            patch("app.main.ScreenCapture") as capture,
            patch("app.main._create_transport", side_effect=prepare),
            patch("app.main.make_pointer", return_value=ptr),
            patch("app.main.select_platform", return_value="macos"),
        ):
            capture.return_value.roi = Roi(0, 0, 640, 640)
            capture.return_value.capture.side_effect = lambda: frame(now_ns())
            worker = threading.Thread(
                target=run, args=(cfg,), kwargs={"session": s, "log": lambda _: None}, daemon=True
            )
            worker.start()
            try:
                wait_for(lambda: s.pointer_moves > 0)
                self.assertTrue(pressed_during_load.is_set())
                self.assertLess(ptr.move.call_args.args[0], 320)
                first_press = s.lock_since_ns
                ptr.held.return_value = False
                wait_for(lambda: s.pointer_status == "等待按键")
                count = s.pointer_moves
                observed = [detection(70), detection(355)]
                time.sleep(0.08)
                self.assertEqual(s.pointer_moves, count)
                ptr.held.return_value = True
                wait_for(lambda: s.pointer_moves > count)
                self.assertGreater(s.lock_since_ns, first_press)
                self.assertGreater(ptr.move.call_args.args[0], 320)
                ptr.escape.return_value = True
                wait_for(s.stop.is_set)
            finally:
                s.cancel()
                worker.join(2)
            self.assertFalse(worker.is_alive())
            self.assertIsNone(s.error)

    def test_mac_absolute_move_posts_one_event_with_correct_deltas(self):
        p = MacPointer.__new__(MacPointer)
        p.position = Mock(return_value=(150, 110))
        p.cg = Mock()
        p.release = Mock()
        p.cg.CGEventCreateMouseEvent.return_value = 1
        p.move(155, 108)
        _, kind, target, _ = p.cg.CGEventCreateMouseEvent.call_args.args
        self.assertEqual((kind, target.x, target.y), (5, 155, 108))
        self.assertEqual([c.args[-1] for c in p.cg.CGEventSetIntegerValueField.call_args_list], [5, -2])
        p.cg.CGEventPost.assert_called_once_with(0, 1)
        p.release.assert_called_once_with(1)
