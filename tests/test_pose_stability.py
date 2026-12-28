"""Scripted head visibility changes on the real tracker and measurement path."""

import unittest
from pathlib import Path
from types import SimpleNamespace

from app.local_pipeline import LocalPipelineTransport
from app.session import Session, Settings
from server.detector import PoseDetection
from server.main import build_effective_args, build_pipeline, effective_args_from_config, parse_args
from server.pose import KeypointFilter, KeypointFilterConfig, select_head
from server.protocol import VideoPacket, now_ns

CONFIG = str(Path(__file__).resolve().parents[1] / "configs/server.yaml")


def face(cx, indices=range(5), *, box_conf=0.95):
    xy = [(cx, 324), (cx - 8, 318), (cx + 8, 318), (cx - 20, 320), (cx + 20, 320)]
    conf = [0.95 if i in indices else 0.1 for i in range(5)]
    head = select_head(xy, conf)
    return PoseDetection(
        0,
        (cx - 40, 295, cx + 40, 520),
        box_conf,
        0,
        xy,
        conf,
        head.x,
        head.y,
        head.confidence,
        head.valid,
        head.valid_count,
    )


class PoseStabilityTests(unittest.TestCase):
    def setUp(self):
        args = effective_args_from_config(CONFIG)
        args.model_path = args.engine_path = None
        args.synthetic = True
        self.pipe = build_pipeline(args)
        self.frame = 0

    def step(self, det, dt_ms=16):
        self.frame += dt_ms
        ts = 1_000_000_000 + self.frame * 1_000_000
        packet = VideoPacket(self.frame, ts, ts, ts, 640, 640, 0, 0, 640, 640, "jpeg", b"")
        self.pipe.detector = SimpleNamespace(detect=lambda _: [det] if det else [])
        return self.pipe.run(packet, recv_ns=ts)

    def test_one_ear_keeps_static_head_center_and_recovers(self):
        self.step(face(320))
        for _ in range(4):
            det = face(320, (4,))
            out = self.step(det)
            self.assertTrue(out.keypoint_valid)
            self.assertFalse(out.prediction_valid)
            self.assertAlmostEqual(out.head_x, 320)
            self.assertAlmostEqual(out.head_y, 320)
            self.assertAlmostEqual(out.head_confidence, 0.95)
            self.assertEqual(det.head_x, 340)
        out = self.step(face(320))
        self.assertAlmostEqual(out.head_x, 320)

    def test_subset_follows_current_motion_including_low_conf_box(self):
        first = self.step(face(290))
        for i, subset in enumerate(((4,), (1, 3), (3,), (0, 2, 4), range(5)), 1):
            cx = 290 + 15 * i
            out = self.step(face(cx, subset, box_conf=0.2 if i == 1 else 0.95))
            self.assertEqual(out.track_id, first.track_id)
            self.assertTrue(out.keypoint_valid)
            self.assertAlmostEqual(out.head_x, cx)
            self.assertAlmostEqual(out.head_y, 320)

    def test_subset_uses_current_weights_and_configured_indices(self):
        gate = KeypointFilter(KeypointFilterConfig(visibility_memory_s=0.2))
        coords = [(1, 2), (10, 10), (20, 10), (30, 10)]
        first = select_head(coords, [1, 0.9, 0.9, 0.9], [1, 2, 3])
        gate.measure(first, 1)
        moved = [(x + 15, y + 6) for x, y in coords]
        subset = select_head(moved, [1, 0.4, 0.2, 1], [1, 2, 3])
        out = gate.measure(subset, 1.03)
        self.assertAlmostEqual(out.x, 35)
        self.assertAlmostEqual(out.y, 16)
        self.assertEqual(out.valid_count, 2)
        self.assertAlmostEqual(out.confidence, 0.7)

    def test_missing_and_rejected_points_do_not_become_measurements(self):
        self.step(face(320))
        self.pipe.keypoint_filter.config.min_visible_head_keypoints = 2
        for det in (None, face(320, ()), face(320, (4,))):
            out = self.step(det)
            self.assertFalse(out.keypoint_valid)
            self.assertTrue(out.prediction_valid)
        self.assertAlmostEqual(self.step(face(320, (2, 4))).head_x, 320)

    def test_reference_expires_without_being_refreshed_by_subsets(self):
        self.step(face(320))
        ear = face(320, (4,))
        self.assertAlmostEqual(self.step(ear, 50).head_x, 320)
        self.assertAlmostEqual(self.step(ear, 100).head_x, 330)
        self.assertAlmostEqual(self.step(ear, 60).head_x, 340)
        for _ in range(30):
            self.assertAlmostEqual(self.step(ear).head_x, 340)
        self.assertAlmostEqual(self.step(face(320)).head_x, 320)
        self.step(face(320))
        self.assertAlmostEqual(self.step(ear, 500).head_x, 340)

    def test_rejection_reset_forgets_reference(self):
        self.step(face(320))
        self.pipe.keypoint_filter.config.min_visible_head_keypoints = 2
        for _ in range(3):
            out = self.step(face(320, (4,)))
        self.assertEqual(out.mode, "lost")
        self.assertAlmostEqual(self.step(face(320, (2, 4))).head_x, 334)

    def test_detection_threshold_change_resets_reference(self):
        session = Session(Settings(conf=0.1))
        self.pipe.detector = SimpleNamespace(
            det_conf=0.1, detect=lambda p: [face(320) if p.frame_id == 1 else face(320, (4,))]
        )
        transport = LocalPipelineTransport(self.pipe, session=session, max_frame_age_ms=1000)
        self.addCleanup(transport.close)
        transport.start()
        for fid in (1, 2, 3):
            if fid == 3:
                session.update(Settings(conf=0.25))
            ts = now_ns()
            transport.send_video(VideoPacket(fid, ts, ts, ts, 640, 640, 0, 0, 640, 640, "jpeg", b""))
            result = transport.get_control(1)
            self.assertIsNotNone(result)
            self.assertAlmostEqual(result.head_x, 340 if fid == 3 else 320)

    def test_track_change_and_reset_cannot_reuse_offsets(self):
        self.pipe.tracker.config.track_buffer = 0
        first = self.step(face(140))
        second = self.step(face(500, (4,)))
        self.assertNotEqual(second.track_id, first.track_id)
        self.assertAlmostEqual(second.head_x, 520)
        self.step(face(500))
        self.pipe.reset()
        self.assertAlmostEqual(self.step(face(500, (4,))).head_x, 520)

    def test_disabled_and_non_overlapping_views_use_raw_measurements(self):
        self.step(face(320, (1, 2, 3)))
        self.assertAlmostEqual(self.step(face(320, (4,))).head_x, 340)
        self.pipe.keypoint_filter.config.visibility_memory_s = 0
        self.step(face(320))
        self.assertAlmostEqual(self.step(face(320, (4,))).head_x, 340)

    def test_visibility_memory_config(self):
        self.assertEqual(self.pipe.keypoint_filter.config.visibility_memory_s, 0.2)
        args = build_effective_args(parse_args(["--config", CONFIG, "--visibility-memory-s", "0"]))
        self.assertEqual(args.visibility_memory_s, 0)
        for value in ("-1", "inf", "nan"):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "visibility_memory_s"):
                build_effective_args(parse_args(["--visibility-memory-s", value]))
