"""Drive the two desktop launch paths without showing a window or contacting a device."""

import subprocess
import sys
import tempfile
import time
import unittest
from concurrent.futures import CancelledError
from pathlib import Path
from threading import Event
from unittest.mock import Mock, patch

import launcher
from app import gui
from app.motion_stats import read_csv


@unittest.skipUnless(sys.platform in ("darwin", "win32"), "Tk desktop required")
class MotionPageTests(unittest.TestCase):
    def test_linking_uses_controller_only_and_survives_tab_changes(self):
        factory = self.enterContext(patch("app.platform_io.make_pointer", side_effect=AssertionError))
        self.enterContext(patch("app.platform_io.check_screen_permission"))
        self.errors = []
        self.window = w = gui.Window(hidden=True)
        w.root.report_callback_exception = lambda _, exc, tb: self.errors.append(exc)
        panel = w.motion_page.controls

        def fake_session(cfg, session, messages):
            session.ready = True
            session.stop.wait(5)

        self.enterContext(patch("app.gui._run_session", side_effect=fake_session))
        try:
            self.assertTrue(w.combine_check.instate(["disabled"]))
            w.lock_check.invoke()
            w.combine_check.invoke()
            self.assertTrue(w.combine.get())
            self.assertTrue(panel.linked)
            self.assertEqual(w.start_btn.cget("text"), "启动联动")
            w.book.select(w.motion_page)
            w.root.update()
            self.select(panel.key, 3)
            self.select(panel.mode, 1)
            w.book.select(0)
            w.root.update()
            w.start_btn.invoke()
            s = w.session
            self.assertEqual(s.compensation.key, "mouse5")
            self.assertTrue(s.compensation.toggle)
            self.assertIsNone(panel._timer)
            w.book.select(w.motion_page)
            w.root.update()
            self.select(panel.gun, 1)
            self.assertEqual(s.compensation.gun, "AUG")
            s.compensation_result = ("补偿中", 10, (1, 22))
            self.wait_for(lambda: panel.state.cget("text") == "补偿中")
            panel.enable.invoke()
            self.assertIsNone(s.compensation)
            self.assertTrue(w.running)
            panel.enable.invoke()
            w.pause()
            self.assertTrue(s.paused)
            self.assertTrue(panel.linked)
            w.pause()
            w.book.select(0)
            w.root.update()
            self.assertEqual(s.compensation.gun, "AUG")
            self.assertIsNone(panel._timer)
            w.stop()
            self.wait_for(lambda: not w.running)
            self.assertFalse(w.combine.get())
            self.assertIsNone(panel.linked)
            self.assertFalse(self.errors)
            factory.assert_not_called()
        finally:
            w.close()
            self.wait_for(lambda: not w.running)

    def test_game_controls_and_mouse_lifecycle(self):
        pointer = Mock()
        pointer.held.return_value = pointer.escape.return_value = False
        pointer.position.return_value = (300, 250)
        factory = self.enterContext(patch("app.platform_io.make_pointer", return_value=pointer))
        self.errors = []
        self.window = w = gui.Window(hidden=True)
        self.addCleanup(w.close)
        w.root.report_callback_exception = lambda _, exc, tb: self.errors.append(exc)
        w.book.select(w.motion_page)
        w.root.update()
        panel = w.motion_page.controls
        self.assertEqual(panel.gun.get(), "M416")
        self.assertIn("下 221", panel.total.cget("text"))
        panel._draw()  # The withdrawn root never maps its canvas.
        self.assertEqual(len(panel._bars), 30)
        self.select(panel.parts[1], 1)
        self.assertIn("下 188", panel.total.cget("text"))
        self.select(panel.gun, panel.gun.cget("values").index("Groza"))
        self.assertTrue(panel.enable.instate(["disabled"]))
        self.assertTrue(panel.parts[1].instate(["disabled"]))
        self.assertIn("缺少", panel.notice.cget("text"))
        self.select(panel.gun, 0)
        self.select(panel.key, 2)
        self.select(panel.mode, 1)
        panel.gains[0][0].set(0)
        panel.gains[1][0].set(0)
        self.assertTrue(panel.enable.instate(["disabled"]))
        panel.gains[0][0].set(10)
        panel.set_blocked(True)
        self.assertTrue(panel.enable.instate(["disabled"]))
        panel.set_blocked(False)
        factory.assert_not_called()

        factory.side_effect = PermissionError()
        panel.enable.invoke()
        self.assertIn("授权", panel.notice.cget("text"))
        self.assertIsNone(panel._timer)
        factory.side_effect = None
        surface = self.enterContext(patch.object(panel, "_surface", return_value="controls"))
        panel.enable.invoke()
        self.assertEqual(factory.call_args.args[1], "mouse4")
        self.assertTrue(panel.burst.toggle)
        pointer.held.assert_called()
        pointer.move_relative.assert_not_called()
        surface.return_value = "external"
        pointer.held.return_value = True
        self.wait_for(lambda: pointer.move_relative.called)
        self.assertGreater(pointer.move_relative.call_args.args[1], 0)
        pointer.held.return_value = False
        pointer.held.reset_mock()
        self.wait_for(lambda: pointer.held.called)
        pointer.held.return_value = True
        self.wait_for(lambda: panel.burst.started is None)
        pointer.escape.return_value = True
        self.wait_for(lambda: panel.pointer is None)
        self.assertIsNone(panel._timer)
        pointer.escape.return_value = pointer.held.return_value = False
        self.select(panel.mode, 0)
        panel.enable.invoke()
        self.assertFalse(panel.burst.toggle)
        self.select(panel.key, 3)
        self.assertEqual(factory.call_args.args[1], "mouse5")
        pointer.move_relative.side_effect = OSError()
        pointer.held.return_value = True
        self.wait_for(lambda: panel.pointer is None)
        self.assertIn("失败", panel.notice.cget("text"))
        pointer.held.return_value = False
        panel.enable.invoke()
        panel.csv_btn.invoke()
        self.assertIsNone(panel._timer)
        w.motion_page.analysis.back_btn.invoke()
        panel.enable.invoke()
        w.book.select(0)
        w.root.update()
        self.assertIsNone(panel.pointer)
        self.assertIsNone(panel._timer)
        self.assertFalse(w.authorize.get())
        self.assertFalse(self.errors)

    def test_launcher_and_tab_lifecycle(self):
        for name in (
            "app.gui.run",
            "app.gui.preflight",
            "app.main.ScreenCapture",
            "app.main.make_pointer",
            "app.platform_io.check_screen_permission",
            "app.main.UdpClient",
            "app.main.TcpClient",
            "app.transport_quic.QuicClient",
            "app.local_pipeline.build_local_transport",
        ):
            guard = self.enterContext(patch(name, side_effect=AssertionError(name)))
            self.addCleanup(guard.assert_not_called)
        original = gui.Window
        self.errors = []

        def hidden_window():
            self.window = w = original(hidden=True)
            self.addCleanup(w.close)
            w.root.report_callback_exception = lambda _, exc, tb: self.errors.append(exc)
            w.root.after_idle(w.root.quit)
            return w

        with patch.object(gui, "Window", hidden_window), patch.object(sys, "argv", ["launcher.py"]):
            launcher.main()

        w = self.window
        self.assertFalse(w.build().execute)
        before = w.build()
        motion = w.motion_page
        self.assertEqual(w.book.tab(motion, "text"), "游戏压枪")
        self.assertEqual(w.book.index("current"), 0)
        w.book.select(motion)
        w.root.update()
        self.assertEqual(w.motion_title.winfo_manager(), "grid")
        self.assertFalse(w.tracking_controls[1].winfo_manager())
        self.assertIsNone(motion.controls.pointer)
        motion.controls.csv_btn.invoke()
        w.root.update()
        page = motion.analysis
        self.assertGreaterEqual(page.demo.canvas.winfo_height(), 60)
        self.assertIsNone(page.report)
        self.assertFalse(page.demo.enabled.get())
        self.assertTrue(page.demo.start_btn.instate(["disabled"]))

        with tempfile.TemporaryDirectory() as temp:
            first = Path(temp) / "合成 第一份.csv"
            bad = Path(temp) / "错误 样本.csv"
            last = Path(temp) / "第二份.CSV"
            first.write_text(
                "配置,group,值,备注\n甲,A,1,\n甲,B,,示例\n乙,A,3,示例\n", encoding="utf-8-sig"
            )
            bad.write_text("组,组\n甲,乙\n", encoding="utf-8")
            last.write_text("字段,内容\n1,中文\n", encoding="gb18030")
            self.check_import(page, first, bad, last)
            self.check_demo(page)
            self.check_cancel(page, first, last)

        self.assertFalse(w.running)
        self.assertFalse(w.authorize.get())
        self.assertEqual(w.build(), before)
        self.assertEqual(w.log.get("1.0", "end").strip(), "")
        self.assertFalse(self.errors)
        # Exercise root destruction with a running timer.
        page.demo.toggle.invoke()
        page.demo.start_btn.invoke()
        self.assertIsNotNone(page.demo._timer)

    def wait_for(self, condition):
        deadline = time.monotonic() + 5
        while not condition():
            self.window.root.update()
            if self.errors:
                raise self.errors[0]
            if time.monotonic() > deadline:
                self.fail("Tk page did not settle in time")
            time.sleep(0.005)

    def choose(self, page, *paths):
        with patch("app.motion_page.filedialog.askopenfilenames", return_value=tuple(map(str, paths))):
            page.browse_btn.invoke()

    def select(self, widget, index):
        widget.current(index)
        widget.event_generate("<<ComboboxSelected>>")
        self.window.root.update()

    def check_import(self, page, first, bad, last):
        self.choose(page, first, bad, last)
        self.wait_for(lambda: page._job is None)
        self.assertEqual(page.paths, (first, bad, last))
        self.assertEqual(page.report.total.rows, 3)
        self.assertEqual([v.cget("text") for v in page.metrics], ["3", "2", "83.33%"])
        self.assertEqual(page.column.cget("values")[3], "3 · 值")
        index = page.config_box.cget("values").index("甲")
        self.select(page.config_box, index)
        self.assertEqual([v.cget("text") for v in page.metrics], ["2", "2", "75.00%"])
        self.assertEqual(page.missing.cget("text"), "缺失行  2")
        self.select(page.column, 3)
        self.assertEqual(page.missing.cget("text"), "缺失行  1")
        self.select(page.category, 1)
        self.assertEqual(page.config_box.current(), 0)
        self.select(page.config_box, 1)
        self.assertEqual(page.metrics[1].cget("text"), "1")
        self.choose(page)  # Closing the native picker keeps the current selection.
        self.assertEqual(page.paths, (first, bad, last))
        self.select(page.file, 1)
        self.wait_for(lambda: page._job is None)
        self.assertIsNone(page.report)
        self.assertIn("重复列名", page.status.cget("text"))
        self.assertNotIn(str(bad), page.status.cget("text"))
        self.assertTrue(page.column.instate(["disabled"]))
        self.assertEqual(page.metrics[0].cget("text"), "—")
        self.select(page.file, 2)
        self.wait_for(lambda: page._job is None)
        self.assertEqual(page.metrics[0].cget("text"), "1")
        self.assertTrue(page.config_box.instate(["disabled"]))

    def check_demo(self, page):
        w = self.window
        demo = page.demo
        demo.toggle.invoke()
        demo.start_btn.invoke()
        timer = demo._timer
        demo.start()
        self.assertEqual(timer, demo._timer)
        self.wait_for(lambda: demo._phase > 0.1)
        demo.pause_btn.invoke()
        self.assertIsNone(demo._timer)
        phase = demo._phase
        lines = [demo.canvas.coords(item) for item in demo.canvas.find_all()]
        self.assertEqual(len(lines), 5)
        self.assertNotEqual(lines[-1], lines[-2])
        self.select(page.file, 0)
        self.wait_for(lambda: page._job is None)
        self.select(page.config_box, 1)
        self.assertEqual(phase, demo._phase)
        self.assertEqual(lines, [demo.canvas.coords(item) for item in demo.canvas.find_all()])
        demo.start_btn.invoke()
        self.assertGreater(demo._phase, phase)
        w.book.select(0)
        w.root.update()
        self.assertIsNone(demo._timer)
        self.assertTrue(w.tracking_controls[1].winfo_manager())
        w.book.select(w.motion_page)
        w.root.update()
        demo.start_btn.invoke()
        demo.end_btn.invoke()
        self.assertIsNone(demo._timer)
        self.assertEqual(demo._phase, 0.0)
        demo.start_btn.invoke()
        demo.toggle.invoke()
        self.assertIsNone(demo._timer)
        page.reset_btn.invoke()
        self.assertEqual(page.paths, ())
        self.assertIsNone(page.report)
        self.assertFalse(demo.enabled.get())

    def check_cancel(self, page, first, last):
        started = Event()
        stopped = Event()

        def slow(path, cancel):
            if path == first:
                started.set()
                if cancel.wait(timeout=3):
                    stopped.set()
                    raise CancelledError()
            return read_csv(path, cancel)

        with patch("app.motion_page.read_csv", side_effect=slow):
            self.choose(page, first, last)
            self.wait_for(started.is_set)
            self.select(page.file, 1)
            self.wait_for(lambda: page._job is None and stopped.is_set())
            self.assertEqual(page.report.total.rows, 1)
            started.clear()
            stopped.clear()
            self.select(page.file, 0)
            self.wait_for(started.is_set)
            page.reset_btn.invoke()
            self.wait_for(stopped.is_set)
            self.assertIsNone(page._poll_id)
            self.assertIsNone(page.report)
            self.assertEqual(page.file.get(), "未加载文件")

    def test_standalone_entry_imports_no_tracking_code(self):
        script = """
import runpy, sys, tkinter as tk
from unittest.mock import patch
sys.argv = ['launcher.py', '--motion']
def inspect(root):
    root.update_idletasks()
    motion, = root.winfo_children()
    assert motion.controls.pointer is None
    motion.controls.csv_btn.invoke()
    page = motion.analysis
    assert page.demo.enabled.get() is False
    page.demo.toggle.invoke()
    page.demo.start_btn.invoke()
    assert page.demo._timer
    assert not {'app.gui', 'app.main', 'app.platform_io', 'app.capture', 'app.executor',
                'app.local_pipeline', 'torch', 'cv2', 'ultralytics'}.intersection(sys.modules)
    root.destroy()
    assert page.demo._timer is None
with patch.object(tk.Tk, 'deiconify'), patch.object(tk.Tk, 'mainloop', inspect):
    runpy.run_path('launcher.py', run_name='__main__')
"""
        subprocess.run(
            [sys.executable, "-B", "-c", script],
            cwd=Path(launcher.__file__).parent,
            timeout=20,
            check=True,
        )
