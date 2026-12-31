"""Two independent triggers, a single native pointer writer, and bounded endpoints."""

import ctypes
import unittest
from dataclasses import replace
from unittest.mock import Mock, patch

from app.capture import Roi
from app.combined import CombinedMotion
from app.executor import CursorExecutor, ExecutorLimits
from app.main import ControlLoop, _control_exec_loop
from app.platform_io import WindowsPointer, _MousePacket
from app.recoil import CompensationPlan, load_profiles
from app.session import Session, Settings
from server.protocol import ControlPacket, now_ns


class CombinedTests(unittest.TestCase):
    def setUp(self):
        self.s = Session(Settings())
        self.plan = CompensationPlan("test", "mouse1", False, 600, ((0, 10),) * 30)
        self.s.set_compensation(self.plan)
        self.pos = (100, 100)
        self.lock = Mock()
        self.key = Mock()
        self.lock.position.side_effect = lambda: self.pos
        self.lock.held.return_value = False
        self.lock.escape.return_value = False
        self.key.held.return_value = False
        self.lock.move.side_effect = lambda x, y: setattr(self, "pos", (x, y))
        self.roi = Roi(0, 0, 640, 640)
        self.mix = CombinedMotion(self.s, self.lock, self.roi, lambda _: self.key)
        self.executor = CursorExecutor(
            ExecutorLimits(), self.lock, self.roi, self.s, 120, combined=self.mix
        )
        self.tick(0)

    def tick(self, t, target=None):
        previous = self.lock.move.call_count
        self.mix.begin(t)
        if target is not None:
            ts = now_ns()
            self.executor.apply(
                ControlPacket(
                    1,
                    ts,
                    ts,
                    ts,
                    ts,
                    ts,
                    ts,
                    True,
                    1,
                    0,
                    0,
                    0.9,
                    "track",
                    0,
                    track_id=1,
                    head_x=target[0],
                    head_y=target[1],
                    keypoint_valid=True,
                )
            )
        self.mix.commit()
        self.assertLessEqual(self.lock.move.call_count - previous, 1)

    def test_both_axes_and_follow_does_not_cancel_accumulated_motion(self):
        self.lock.held.return_value = self.key.held.return_value = True
        self.tick(1.0)
        self.tick(1.1, (145, 100))
        self.assertGreater(self.pos[0], 100)
        self.assertEqual(self.pos[1], 110)
        self.assertEqual(self.lock.move.call_count, 1)
        self.tick(1.2, (145, 100))
        self.assertEqual(self.pos[1], 120)
        self.assertEqual(self.s.compensation_result[-1], (0, 20))
        self.lock.held.return_value = False
        x = self.pos[0]
        self.tick(1.3, (200, 100))
        self.assertEqual(self.pos, (x, 130))
        self.key.held.return_value = False
        self.tick(1.4)
        self.assertEqual(self.pos, (x, 130))
        self.assertEqual(self.mix.offset, (0, 0))
        self.lock.held.return_value = True
        self.tick(1.5, (200, 100))
        self.assertGreater(self.pos[0], x)
        self.assertLess(self.pos[1], 130)

    def test_toggle_without_fresh_frame_and_config_replacement(self):
        self.s.set_compensation(replace(self.plan, toggle=True))
        self.tick(0.1)
        self.key.held.return_value = True
        self.tick(0.2)
        self.key.held.return_value = False
        self.tick(0.3)
        self.assertEqual(self.pos, (100, 110))
        self.key.held.return_value = True
        self.tick(0.4)
        self.tick(0.5)
        self.assertEqual(self.pos, (100, 110))
        self.s.set_compensation(replace(self.plan, key="mouse5"))
        self.tick(0.6)
        self.tick(0.7)
        self.assertEqual(self.pos, (100, 110))
        self.key.held.return_value = False
        self.tick(0.8)
        self.key.held.return_value = True
        self.tick(0.9)
        self.tick(1)
        self.assertEqual(self.pos, (100, 120))

    def test_control_panel_boundary_pause_and_escape(self):
        self.s.on_controls = True
        self.key.held.return_value = True
        self.tick(0.1)
        self.s.on_controls = False
        self.tick(0.2)
        self.tick(0.3)
        self.lock.move.assert_not_called()
        self.pos = (639, 635)
        self.key.held.return_value = False
        self.tick(0.4)
        self.key.held.return_value = True
        self.tick(0.5)
        self.tick(0.6)
        self.assertEqual(self.pos, (639, 639))
        self.assertEqual(self.mix.offset, (0, 4))
        self.pos = (650, 620)
        self.tick(0.7)
        self.assertEqual(self.s.compensation_result[0], "请移入选区")
        self.assertEqual(self.lock.move.call_count, 1)
        self.pos = (200, 200)
        self.s.pause(True)
        self.s.pause(False)
        self.tick(0.8)
        self.tick(0.9)
        self.assertEqual(self.pos, (200, 200))
        self.lock.escape.return_value = True
        self.tick(1)
        self.assertTrue(self.s.stop.is_set())
        self.assertIsNone(self.s.compensation)

    def test_disabling_and_pause_in_flight_drop_the_whole_write(self):
        for stop in (lambda: self.s.set_compensation(None), lambda: self.s.pause(True)):
            self.s.set_compensation(self.plan)
            self.lock.held.return_value = True
            self.mix.begin(1)
            self.mix.stage(120, 150, self.s.settings, lambda: True)
            stop()
            self.mix.commit()
            self.lock.move.assert_not_called()

    def test_same_button_and_complete_bundled_sequence(self):
        profile = load_profiles()["M416"]
        steps = profile.steps(("无", "垂直握把", "重型枪托"), 10, 10)
        self.s.set_compensation(CompensationPlan("M416", "mouse2", False, profile.rpm, steps))
        self.mix.key_reader = lambda _: self.lock
        self.tick(0.8)
        self.lock.held.return_value = True
        for i in range(350):
            self.tick(1 + i * 0.008, (100, 100))
        total = tuple(round(sum(axis)) for axis in zip(*steps))
        self.assertEqual(self.pos, (100 + total[0], 100 + total[1]))
        self.assertEqual(self.s.compensation_result, ("已完成", 30, total))
        self.lock.held.return_value = False
        self.tick(4)
        self.assertEqual(self.mix.offset, (0, 0))

    def test_control_thread_mixes_both_then_stops_on_escape(self):
        loop = ControlLoop(
            self.executor, None, max_control_age_ms=120, watchdog_ms=100, log=lambda _: None
        )
        transport = Mock(last_control_ts_ns=0)
        times = iter((0.0, 0.02, 0.07, 0.09))
        clock = Mock()

        def receive(timeout):
            clock.monotonic.return_value = t = next(times)
            self.key.held.return_value = self.lock.held.return_value = t > 0
            if t == 0.09:
                self.lock.escape.return_value = True
            if t == 0.07:
                ts = now_ns()
                return ControlPacket(
                    3,
                    ts,
                    ts,
                    ts,
                    ts,
                    ts,
                    ts,
                    True,
                    1,
                    0,
                    0,
                    0.9,
                    "track",
                    0,
                    track_id=1,
                    head_x=145,
                    head_y=100,
                    keypoint_valid=True,
                )
            return None

        transport.get_control.side_effect = receive
        with patch("app.combined.time", clock):
            _control_exec_loop(loop, transport, self.s, self.lock, combined=self.mix)
        self.assertIsNone(self.s.error)
        self.assertTrue(self.s.stop.is_set())
        self.assertEqual(self.lock.move.call_count, 1)
        self.assertGreater(self.pos[0], 100)
        self.assertEqual(self.pos[1], 105)


class WindowsInputTests(unittest.TestCase):
    def test_virtual_desktop_packet_and_buttons(self):
        p = WindowsPointer.__new__(WindowsPointer)
        p.api = Mock()
        p.api.GetSystemMetrics.side_effect = {76: -1920, 77: -120, 78: 4480, 79: 1560}.__getitem__
        p.api.SendInput.return_value = 1
        for x, y in ((-1920, -120), (-822, 132), (0, 0), (2559, 1439)):
            p.move(x, y)
            n, data, size = p.api.SendInput.call_args.args
            packet = ctypes.cast(data, ctypes.POINTER(_MousePacket)).contents
            self.assertEqual((n, size, packet.type, packet.mi.dwFlags), (1, 40, 0, 0xC001))
            self.assertEqual(packet.mi.dx * 4480 // 65536 - 1920, x)
            self.assertEqual(packet.mi.dy * 1560 // 65536 - 120, y)
        with self.assertRaises(OSError):
            p.move(-1921, 0)
        p.api.GetAsyncKeyState.side_effect = lambda key: -32768 if key in (1, 2, 5, 6) else 0
        for p.vk in (1, 2, 5, 6):
            self.assertTrue(p.held())
        self.assertFalse(p.escape())
