"""Game data, timing and native packet tests. Never submit an OS input event."""

import ctypes
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, call

from app.platform_io import MacPointer, WindowsPointer, _MousePacket, parse_hotkey
from app.recoil import DATA, SHOTS, Burst, load_profiles


class ProfileTests(unittest.TestCase):
    def test_curves_and_attachments(self):
        profiles = load_profiles()
        self.assertEqual(len(profiles), 11)
        self.assertEqual(sum(len(p.combinations) for p in profiles.values()), 402)
        p = profiles["M416"]
        self.assertEqual(p.rpm, 700)
        raw = p.steps(("无", "无", "无"), 10, 10)
        self.assertAlmostEqual(raw[0][1], 3.6)
        self.assertAlmostEqual(raw[-1][1], 9.8977)
        self.assertAlmostEqual(raw[0][0], 0.095)
        reduced = p.steps(("无", "垂直握把", "重型枪托"), 10, 10)
        self.assertAlmostEqual(reduced[0][1], 3.6 * 0.765)
        self.assertAlmostEqual(reduced[0][0], 0.095 * 0.9)
        right = profiles["SCAR-L"]
        self.assertLess(right.steps(next(iter(right.combinations)), 5, 5)[0][0], 0)
        with self.assertRaises(ValueError):
            p.steps(("无", "无", "无"), float("nan"), 0)

    def test_bundled_combinations_and_fractional_carry(self):
        supported = 0
        for name, p in load_profiles().items():
            for parts in p.combinations:
                if name == "Groza":
                    with self.assertRaises(ValueError):
                        p.steps(parts, 10, 10)
                    continue
                supported += 1
                steps = p.steps(parts, 10, 10)
                self.assertEqual(len(steps), SHOTS)
                timer = Burst(steps, p.rpm, toggle=False)
                timer.sample(False, 0)
                # Unequal polling intervals independent of the profile's shot interval.
                moves = [timer.sample(True, i * 0.011 + i % 3 * 0.002) for i in range(300)]
                self.assertIsNone(timer.started)
                self.assertEqual(timer.progress, SHOTS)
                self.assertEqual(tuple(map(sum, zip(*moves))), tuple(round(sum(a)) for a in zip(*steps)))
                self.assertTrue(all(dy >= 0 for dx, dy in moves))
                self.assertEqual(timer.sample(True, 4), (0, 0))
        self.assertEqual(supported, 400)

    def test_bad_data_is_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "bad.json"
            for key, value in (("rpm", 0), ("vertical", [1]), ("bias", 9), ("horizontal", [-1] * 30)):
                data = json.loads(DATA.read_text(encoding="utf-8"))
                data["M416"][key] = value
                path.write_text(json.dumps(data), encoding="utf-8")
                with self.assertRaises(ValueError):
                    load_profiles(path)


class TriggerTests(unittest.TestCase):
    def test_hold_waits_for_release_then_restarts_from_first_step(self):
        b = Burst(((0.2, 10), (0.8, 20)), 600, toggle=False)
        for t in (1, 2, 3):
            self.assertEqual(b.sample(True, t), (0, 0))
        b.sample(False, 3.1)
        b.sample(True, 3.2)
        self.assertEqual(b.sample(True, 3.25), (0, 5))
        self.assertEqual(b.sample(False, 3.26), (0, 0))
        self.assertIsNone(b.started)
        b.sample(True, 4)
        self.assertEqual(b.sample(True, 4.1), (0, 10))
        self.assertEqual(b.sample(True, 4.21), (1, 20))
        self.assertEqual(b.sample(True, 4.32), (0, 0))
        self.assertIsNone(b.started)

    def test_toggle_edges_stall_and_reset(self):
        b = Burst(((0, 10),) * 30, 600, toggle=True)
        b.sample(False, 0)
        b.sample(True, 1)
        self.assertEqual(b.sample(True, 1.05), (0, 5))
        self.assertEqual(b.sample(False, 1.1), (0, 5))
        self.assertEqual(b.sample(True, 1.12), (0, 0))
        self.assertIsNone(b.started)
        b.sample(False, 1.2)
        b.sample(True, 1.3)
        self.assertEqual(b.sample(False, 1.35), (0, 5))
        self.assertEqual(b.sample(False, 3), (0, 0))
        self.assertIsNone(b.started)
        b.sample(False, 3.1)
        b.sample(True, 3.2)
        b.reset()
        self.assertEqual(b.sample(True, 3.29), (0, 0))
        self.assertIsNone(b.started)


class RelativePointerTests(unittest.TestCase):
    def test_button_mapping_and_windows_motion_only(self):
        self.assertEqual([parse_hotkey(f"mouse{i}") for i in (1, 2, 4, 5)], [1, 2, 5, 6])
        pointer = WindowsPointer.__new__(WindowsPointer)
        pointer.api = Mock()
        pointer.api.SendInput.return_value = 1
        pointer.move_relative(-3, 8)
        count, data, size = pointer.api.SendInput.call_args.args
        packet = ctypes.cast(data, ctypes.POINTER(_MousePacket)).contents
        self.assertEqual((count, size), (1, 40 if ctypes.sizeof(ctypes.c_void_p) == 8 else 28))
        self.assertEqual((packet.type, packet.mi.dwFlags, packet.mi.dx, packet.mi.dy), (0, 1, -3, 8))

    def test_macos_position_deltas_and_release(self):
        pointer = MacPointer.__new__(MacPointer)
        pointer.cg = cg = Mock()
        pointer.release = Mock()
        pointer.position = Mock(return_value=(400, 100))
        cg.CGEventCreateMouseEvent.return_value = 123
        pointer.move_relative(-1, 7)
        _, kind, point, button = cg.CGEventCreateMouseEvent.call_args.args
        self.assertEqual((kind, point.x, point.y, button), (5, 399, 107, 0))
        self.assertEqual(
            cg.CGEventSetIntegerValueField.call_args_list, [call(123, 4, -1), call(123, 5, 7)]
        )
        cg.CGEventPost.assert_called_once_with(0, 123)
        pointer.release.assert_called_once_with(123)
