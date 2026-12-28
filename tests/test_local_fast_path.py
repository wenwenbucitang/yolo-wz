"""Replay identical inputs through desktop and full protocol modes."""

import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock, patch

from server.detector import PoseDetection
from server.main import build_pipeline, effective_args_from_config
from server.protocol import VideoPacket


def detection(x, points=3):
    return PoseDetection(
        0,
        (x - 30, 190, x + 30, 390),
        0.95,
        0,
        head_x=x,
        head_y=212,
        head_confidence=0.9,
        keypoint_valid=points > 0,
        visible_count=points,
    )


def pipeline():
    args = effective_args_from_config()
    args.synthetic = True
    args.min_visible_head_keypoints = 2
    args.track_buffer = 2
    args.lost_after_frames = 3
    return build_pipeline(args)


class LocalFastPathTests(unittest.TestCase):
    def test_desktop_skips_pid_and_stats_with_identical_tracking(self):
        # Cover acquisition, movement, a missing head, a detection gap,
        # rejection/reset, expiry, a different ID and a session reset.
        samples = [
            None,
            detection(245),
            detection(254),
            detection(263, 0),
            None,
            detection(280),
            detection(285, 1),
            detection(290, 1),
            detection(295, 1),
            detection(310),
            None,
            None,
            None,
            detection(485),
            detection(495),
            detection(250),
        ]
        for assist in (True, False):
            with self.subTest(assist=assist):
                full = pipeline()
                self.assertFalse(full.desktop_mode)
                full.detector = SimpleNamespace(
                    detect=lambda frame: [samples[frame.frame_id]] if samples[frame.frame_id] else []
                )
                full.config.assist_zone_enabled = assist
                local = full.new_session()
                local.desktop_mode = True
                # Any PID or metrics method, even reset(), fails this test.
                local.controller = Mock(spec_set=[])
                local.metrics = Mock(spec_set=[])
                results = []
                for i in range(len(samples)):
                    if i == len(samples) - 1:
                        local.reset()
                        full.reset()
                    ts = 1_000_000_000 + i * 16_666_667
                    frame = VideoPacket(i, ts, ts, ts, 640, 480, 0, 0, 640, 480, "jpeg", b"")
                    with patch("server.pipeline.now_ns", return_value=ts + 10_000_000):
                        expected = full.run(frame, ts)
                        actual = local.run(frame, ts)
                    self.assertEqual(actual, replace(expected, dx=0.0, dy=0.0), f"frame {i}")
                    results.append(expected)

                self.assertTrue(any(r.dx or r.dy for r in results))
                self.assertTrue(results[3].prediction_valid and results[4].prediction_valid)
                self.assertEqual(results[8].mode, "lost")
                self.assertEqual(results[12].mode, "lost")
                self.assertNotEqual(results[9].track_id, results[13].track_id)
                self.assertEqual(any(0 < r.aim_weight < 1 for r in results), assist)
                report = full.metrics.format_line()
                for name in ("infer", "track_id_switch_count", "prediction_hold_count", "head_jump_px"):
                    self.assertIn(name, report)

    def test_new_session_inherits_mode_and_preserves_packet_timing(self):
        parent = pipeline()
        parent.desktop_mode = True
        parent.detector = SimpleNamespace(detect=lambda _: [detection(264)])
        child = parent.new_session()
        self.assertTrue(child.desktop_mode)
        packet = VideoPacket(1, 1, 2, 3, 640, 480, 0, 0, 0, 0, "jpeg", b"")
        with patch("server.pipeline.now_ns", side_effect=(4, 5, 6)):
            result = child.run(packet, 3)
        self.assertEqual(result.timestamp_infer_end_ns, 4)
        self.assertEqual(result.timestamp_track_end_ns, 5)
        self.assertEqual(result.timestamp_control_end_ns, 6)
        self.assertEqual(result.timestamp_server_send_ns, 6)
        self.assertEqual((result.dx, result.dy), (0, 0))
        self.assertTrue(result.keypoint_valid)
        self.assertFalse(parent.estimator.has_state)
        self.assertEqual(parent.metrics.format_line(), "")
