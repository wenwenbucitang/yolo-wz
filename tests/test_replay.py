"""File replay without desktop, network, model weights, or real pointer input."""

import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import cv2
import numpy as np

from app.local_pipeline import LocalPipelineTransport
from app.main import RunConfig, build_run_config, parse_args, run
from app.replay import VideoReplay
from app.session import Session, Settings
from server.protocol import ControlPacket


class ReplayTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "回放.avi"

    def write_clip(self, count=5, size=(80, 40), fps=30):
        writer = cv2.VideoWriter(str(self.path), cv2.VideoWriter_fourcc(*"MJPG"), fps, size)
        if not writer.isOpened():
            self.skipTest("OpenCV build does not include an MJPEG writer")
        try:
            for index in range(count):
                writer.write(np.full((size[1], size[0], 3), index % 10 * 20, dtype=np.uint8))
        finally:
            writer.release()

    def test_replay_cli_never_falls_through_to_desktop(self):
        self.path.touch()
        for options in (["--mode", "remote"], ["--execute"], ["--roi", "0", "0", "10", "10"]):
            cfg = build_run_config(parse_args(["--replay", str(self.path), *options]))
            with self.assertRaises(ValueError):
                cfg.validate()
        cfg = build_run_config(parse_args(["--replay", str(self.path)]))
        self.assertEqual(cfg.replay_path, str(self.path))
        cfg.validate()
        session = Session(cfg.settings())
        session.cancel()
        with patch("app.replay.VideoReplay") as source:
            run(cfg, session=session)
        source.assert_not_called()

    def test_close_failure_still_stops_inference_and_control(self):
        self.write_clip(count=1)
        cfg, session, pipeline, transport = self.setup_engine()

        def reply(packet, _):
            ts = packet.timestamp_capture_ns
            return ControlPacket(1, ts, ts, ts, ts, ts, ts, False, -1, 0, 0, 0, "lost", 0)

        pipeline.run.side_effect = reply
        original = VideoReplay.close

        def fail_after_close(source):
            original(source)
            raise OSError("decoder close failed")

        with (
            patch.object(VideoReplay, "close", fail_after_close),
            self.assertRaisesRegex(OSError, "decoder close"),
        ):
            run(cfg, session=session, log=lambda _: None)
        self.assertFalse(transport._thread.is_alive())
        self.assertTrue(session.stop.is_set())

    def test_observe_only_config(self):
        self.path.touch()
        for forbidden in (
            dict(local_enabled=False),
            dict(execute=True),
            dict(roi=(0, 0, 2, 2)),
            dict(capture_output_index=1),
        ):
            with self.subTest(forbidden), self.assertRaises(ValueError):
                RunConfig(replay_path=str(self.path), **forbidden).validate()

    def test_local_files_only(self):
        for path in (
            "",
            "https://example.invalid/a.mp4",
            "//host/share/a.avi",
            r"\\host\a.mp4",
            "rtsp://127.0.0.1/a.mp4",
            "file:///tmp/a.webm",
            str(self.path),
        ):
            with self.subTest(path), self.assertRaises(ValueError):
                RunConfig(replay_path=path).validate()
        self.path.write_bytes(b"#EXTM3U\nhttps://example.invalid/segment.ts")
        with (
            patch("cv2.VideoCapture") as decoder,
            patch("app.main._create_transport") as transport,
            self.assertRaises(ValueError),
        ):
            run(RunConfig(replay_path=str(self.path)))
        decoder.assert_not_called()
        transport.assert_not_called()

    def test_aspect_ratio_ownership_and_live_limit(self):
        self.write_clip(size=(400, 800))
        session = Session(Settings(fps=10))
        source = VideoReplay(str(self.path), session, log=lambda _: None)
        self.addCleanup(source.close)
        source.prepare()
        first = source.capture()
        self.assertEqual((first.width, first.height, first.codec), (320, 640, "bgr"))
        self.assertIsNone(source.capture())
        self.assertIsNone(source.capture())
        fourth = source.capture()
        self.assertEqual(fourth.frame_id, 2)
        self.assertGreater(fourth.payload[0], first.payload[0] + 40)
        session.update(Settings(fps=60))
        self.assertEqual(source.capture().frame_id, 3)
        self.assertIsNone(source.capture())
        self.assertTrue(source.eof)
        self.assertEqual(session.replay_frame, 5)
        self.assertEqual(session.replay_total, 5)
        self.assertEqual(session.replay_fps, 30)
        self.assertEqual(session.diagnostics.snapshot()["replay_skipped"], 2)

    def setup_engine(self):
        cfg = RunConfig(replay_path=str(self.path), max_control_age_ms=500)
        session = Session(cfg.settings())
        pipeline = Mock()
        transport = LocalPipelineTransport(pipeline, session=session, max_frame_age_ms=500)
        self.enterContext(patch("app.local_pipeline.build_local_transport", return_value=transport))
        for name in ("ScreenCapture", "select_platform", "make_pointer", "UdpClient", "TcpClient"):
            self.enterContext(patch("app.main." + name, side_effect=AssertionError(name)))
        return cfg, session, pipeline, transport

    def test_engine_drains_last_frame_and_closes(self):
        self.write_clip(count=1, fps=100)
        cfg, session, pipeline, transport = self.setup_engine()

        def infer(packet, _):
            # The final inference outlasts the entire short input.
            time.sleep(0.035)
            ts = packet.timestamp_capture_ns
            return ControlPacket(packet.frame_id, ts, ts, ts, ts, ts, ts, False, -1, 0, 0, 0, "lost", 0)

        pipeline.run.side_effect = infer
        run(cfg, session=session, log=lambda _: None)
        self.assertFalse(transport._thread.is_alive())
        self.assertTrue(session.stop.is_set())
        self.assertEqual(session.latest[0].frame_id, 1)
        self.assertEqual(session.diagnostics.snapshot()["decisions"], 1)
        self.assertEqual(session.diagnostics.snapshot()["lost"], 1)

    def test_pause_resume_then_cancel(self):
        self.write_clip(count=60)
        cfg, session, pipeline, transport = self.setup_engine()
        starting = threading.Event()
        observed = threading.Event()

        def infer(packet, _):
            ts = packet.timestamp_capture_ns
            observed.set()
            return ControlPacket(packet.frame_id, ts, ts, ts, ts, ts, ts, False, -1, 0, 0, 0, "lost", 0)

        pipeline.run.side_effect = infer
        session.pause(True)
        thread = threading.Thread(
            target=run, args=(cfg,), kwargs=dict(session=session, log=lambda _: starting.set())
        )
        thread.start()
        try:
            self.assertTrue(starting.wait(2))
            self.assertFalse(observed.wait(0.05))
            self.assertEqual(session.replay_frame, 0)
            session.pause(False)
            self.assertTrue(observed.wait(2))
            session.pause(True)
        finally:
            session.cancel()
            thread.join(2)
        self.assertIsNone(session.error)
        self.assertFalse(thread.is_alive())
        self.assertFalse(transport._thread.is_alive())
        self.assertLess(session.replay_frame, session.replay_total)
