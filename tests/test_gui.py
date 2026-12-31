"""Exercise real Tk controls using only generated video and a simulated local model."""

import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import cv2
import numpy as np

from app import gui
from app.local_pipeline import LocalPipelineTransport
from server.protocol import ControlPacket


@unittest.skipUnless(sys.platform in ("win32", "darwin"), "desktop GUI needs Windows or macOS with Tk")
class DesktopTests(unittest.TestCase):
    def setUp(self):
        # Fail closed even if a future regression selects screen capture for video.
        for name in (
            "app.main.ScreenCapture",
            "app.main.make_pointer",
            "app.main.UdpClient",
            "app.main.TcpClient",
            "app.transport_quic.QuicClient",
            "app.platform_io.check_screen_permission",
        ):
            self.enterContext(patch(name, side_effect=AssertionError(name)))
        self.alert = self.enterContext(patch("app.gui.messagebox.showerror"))
        self.window = w = gui.Window(hidden=True)
        self.addCleanup(self.shutdown)
        self.errors = []
        w.root.report_callback_exception = lambda _, exc, tb: self.errors.append(exc)
        self.assertFalse(w.build().execute)

    def shutdown(self):
        if not self.window.closing:
            self.window.close()
        self.wait_until(lambda: not self.window.running)
        self.assertFalse(self.errors)

    def wait_until(self, check):
        deadline = time.monotonic() + 5
        while not check():
            self.window.root.update()
            if self.errors:
                raise self.errors[0]
            if time.monotonic() > deadline:
                self.fail(f"Timed out in {self.window.state.get()}")
            time.sleep(0.01)

    def choose_video(self, path):
        w = self.window
        w.mode.set(gui.VIDEO)
        with patch("app.gui.filedialog.askopenfilename", return_value=str(path)):
            w.browse_btn.invoke()
        self.assertEqual(w.filename.cget("text"), path.name)

    def test_desktop_lifecycle(self):
        # Tk on macOS shares one application event queue. Match the actual entry point:
        # one interpreter, one root, multiple independent sessions, then shutdown.
        with self.subTest("modes and preflight"):
            self.check_modes()
        self.alert.reset_mock()
        with self.subTest("worker failure and privacy"):
            self.check_failure()
        with self.subTest("pause, restart, EOF and close"):
            self.check_replay()

    def check_modes(self):
        w = self.window
        self.assertFalse(w.build().tune.full_region)
        w.lock_check.invoke()
        self.assertTrue(w.build().execute)
        self.assertTrue(w.build().tune.full_region)
        self.assertEqual(w.start_btn.cget("text"), "启动锁定")
        self.assertEqual(w.build().hotkey, "right_mouse")
        w.fields["scope"][0].set(gui.CENTER_REGION)
        self.assertFalse(w.build().tune.full_region)
        w.check.invoke()
        self.assertFalse(w.build().execute)
        w.lock_check.invoke()
        w.fields["roi"][0].set("broken")
        w.start_btn.invoke()
        self.assertTrue(self.alert.called)
        self.assertFalse(w.authorize.get())
        self.assertFalse(w.running)
        w.authorize.set(True)
        w.mode.set(gui.VIDEO)
        self.assertFalse(w.authorize.get())
        self.assertTrue(w.check.instate(["disabled"]))
        w.fields["port"][0].set("broken")
        w.start_btn.invoke()
        self.assertIn("本机", self.alert.call_args.args[1])
        self.assertEqual(w.build().replay_path, "")
        self.assertIsNone(w.build().roi)
        w.fields["port"][0].set("6006")
        w.fields["roi"][0].set("")
        w.fields["lead"][0].set("broken")
        w.mode.set(gui.REMOTE)
        w.authorize.set(True)
        w.fields["protocol"][0].set("tcp")
        w.root.update_idletasks()
        self.assertGreaterEqual(w.root.minsize()[1], w.root.winfo_reqheight())
        self.assertFalse(w.build().execute)
        self.assertIsNone(w.build().tune)
        with patch("app.gui.messagebox.askokcancel", return_value=False) as confirm:
            w.start_btn.invoke()
            confirm.assert_called_once()
        self.assertFalse(w.running)
        w.mode.set(gui.LOCAL)
        self.assertFalse(w.authorize.get())
        w.sliders["conf"][0].set(0.8)
        w.reset_btn.invoke()
        self.assertEqual(w.build().tune, w.defaults)
        self.assertEqual(w.build().conf, w.default_conf)
        w.fields["model"][0].set("missing-test.pt")
        w.start_btn.invoke()
        self.assertIn("权重", self.alert.call_args.args[1])
        w.fields["model"][0].set(w.weights.name)
        with patch("app.gui.find_spec", return_value=None):
            w.start_btn.invoke()
        self.assertIn("torch", self.alert.call_args.args[1])
        self.assertFalse(w.running)
        if sys.platform == "darwin":
            w.authorize.set(True)
            with patch(
                "app.platform_io.check_screen_permission", side_effect=PermissionError("录屏未授权")
            ) as permission:
                w.start_btn.invoke()
                permission.assert_called_once_with(request=True)
            self.assertFalse(w.authorize.get())
            self.assertFalse(w.running)
            self.assertIn("录屏未授权", self.alert.call_args.args[1])
        w.mode.set(gui.VIDEO)
        w.path.set("sample.avi")
        w.sliders["fps"][0].set(12)
        w.show_preview.set(True)
        w.restore_btn.invoke()
        self.assertEqual(w.mode.get(), gui.VIDEO)
        self.assertEqual(w.path.get(), "")
        self.assertEqual(w.settings().fps, w.cfg.fps)
        self.assertFalse(w.show_preview.get())
        self.assertFalse(w.authorize.get())

    def check_failure(self):
        w = self.window
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "非公开 名称.avi"
            path.write_bytes(b"#EXTM3U")
            self.choose_video(path)
            w.start_btn.invoke()
            self.wait_until(lambda: not w.running)
            self.assertEqual(w.state.get(), "运行失败")
            log = w.log.get("1.0", "end")
            self.assertIn("回放失败", log)
            self.assertNotIn(str(path), log)
            self.assertNotIn(path.name, log)
            self.assertFalse(w.authorize.get())
            self.assertTrue(w.start_btn.instate(["!disabled"]))
            w._clear_log()
            self.assertFalse(w.log.get("1.0", "end").strip())

    def check_replay(self):
        w = self.window

        def transport(*_, session, log, **kwargs):
            pipeline = Mock()
            pipeline.detector.device = "cpu"
            pipeline.detector.precision = "fp32"

            def infer(frame, _):
                ts = frame.timestamp_capture_ns
                return ControlPacket(
                    frame.frame_id, ts, ts, ts, ts, ts, ts, False, -1, 0, 0, 0, "lost", 0
                )

            pipeline.run.side_effect = infer
            log("[model] mps unavailable, using CPU")
            return LocalPipelineTransport(pipeline, session=session, max_frame_age_ms=1000)

        self.enterContext(patch("app.local_pipeline.build_local_transport", side_effect=transport))
        # Generate with an ASCII filename, then exercise Unicode decoding separately.
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "合成 观察.avi"
            temp = path.with_name("input.avi")
            writer = cv2.VideoWriter(str(temp), cv2.VideoWriter_fourcc(*"MJPG"), 20, (64, 48))
            self.assertTrue(writer.isOpened())
            try:
                for _ in range(24):
                    writer.write(np.zeros((48, 64, 3), dtype=np.uint8))
            finally:
                writer.release()
            temp.rename(path)
            self.choose_video(path)
            w.preview_btn.invoke()
            w.start_btn.invoke()
            session = w.session
            w.start()
            self.assertIs(session, w.session)
            self.assertTrue(w.restore_btn.instate(["disabled"]))
            self.wait_until(lambda: w.photo is not None)
            self.assertIn("降级", w.state.get())
            self.assertIn("CPU", w.details.get())
            w.still_btn.invoke()
            w.pause_btn.invoke()
            self.assertTrue(session.paused)
            self.assertIsNone(session.preview)
            self.assertIsNone(w.photo)
            self.assertEqual(session.diagnostics.snapshot()["stillness"]["state"], "invalid")
            w.sliders["fps"][0].set(10)
            self.assertEqual(session.settings.fps, 10)
            w.pause_btn.invoke()
            self.assertFalse(session.paused)
            w.stop_btn.invoke()
            self.assertTrue(session.stop.is_set())
            self.wait_until(lambda: not w.running)
            self.assertEqual(w.state.get(), "已停止")
            self.assertIsNone(w.preview_window)
            self.assertFalse(w.show_preview.get())
            w.start_btn.invoke()
            self.wait_until(lambda: not w.running)
            self.assertEqual(w.state.get(), "回放结束")
            self.assertIn("回放跳帧 12", w.details.get())
            self.assertFalse(self.alert.called)
            w.start_btn.invoke()
            worker = w.worker
            w.close()
            self.wait_until(lambda: not w.running)
            self.assertFalse(worker.is_alive())
