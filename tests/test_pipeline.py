"""Deterministic pipeline state transitions without model files or native input."""

import math
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from app.capture import Roi
from app.executor import AimContext, CursorExecutor, ExecutorLimits, _resolve_target_point
from app.session import Session, Settings
from server.common import MetricsRegistry
from server.controller import PidConfig, PidController
from server.detector import NullDetector, PoseDetection
from server.estimator import KalmanConfig, KalmanEstimator2D
from server.pipeline import METRIC_SPECS, InferencePipeline, PipelineConfig
from server.pose import KeypointFilter, KeypointFilterConfig
from server.protocol import ControlPacket, VideoPacket
from server.tracker import ByteTracker, Track, TrackerConfig


def pipeline(*, tracker=None, keypoint_filter=None, lost_after=5):
    return InferencePipeline(
        detector=NullDetector(),
        tracker=tracker or ByteTracker(TrackerConfig(track_buffer=10)),
        estimator=KalmanEstimator2D(KalmanConfig()),
        controller=PidController(PidConfig()),
        metrics=MetricsRegistry(METRIC_SPECS),
        config=PipelineConfig(lost_after_frames=lost_after, filter_reject_reset_after=3),
        keypoint_filter=keypoint_filter,
    )


def step(pipe, frame_id):
    ts = 1_000_000_000 + frame_id * 16_000_000
    packet = VideoPacket(frame_id, ts, ts, ts, 640, 480, 0, 0, 640, 480, "jpeg", b"")
    return pipe.run(packet, recv_ns=ts)


class PipelineTests(unittest.TestCase):
    def test_cursor_follows_reversals_without_waking_on_small_noise(self):
        # Simulate a 32 ms capture-to-apply delay and one inter-frame tick.
        # Only the detector and desktop are substituted.
        pipe = pipeline()
        pointer = Mock()
        pointer.held.return_value = True
        pointer.escape.return_value = False
        cursor = [320, 240]
        pointer.position.side_effect = lambda: tuple(cursor)

        def move(x, y):
            cursor[:] = x, y

        pointer.move.side_effect = move
        executor = CursorExecutor(
            ExecutorLimits(), pointer, Roi(0, 0, 640, 480), Session(Settings()), 120
        )
        errors = []
        dt = 0.016

        def position(t):
            return 320 + 60 * math.sin(3 * math.pi * max(0.0, t - 1.0))

        pipe.detector = SimpleNamespace(detect=lambda packet: [detection])
        with (
            patch("app.executor.now_ns", lambda: round(now * 1e9)),
            patch("app.executor.time", SimpleNamespace(perf_counter=lambda: now)),
        ):
            for frame in range(200):
                t = frame * dt
                x = position(t) + (1 if frame % 2 else -1)
                detection = PoseDetection(
                    frame,
                    (x - 40, 210, x + 40, 430),
                    0.95,
                    0,
                    head_x=x,
                    head_y=240,
                    head_confidence=0.95,
                    keypoint_valid=True,
                )
                result = step(pipe, frame)
                self.assertTrue(result.keypoint_valid)
                now = 1.0 + t + 0.032
                executor.apply(result)
                if t < 1.0:
                    pointer.move.assert_not_called()
                if t > 1.2:
                    errors.append(abs(cursor[0] - position(t + 0.032)))
                now += 0.008
                executor.coast()
        self.assertLess(sum(errors) / len(errors), 12)
        self.assertLess(max(errors), 25)

    def test_measurement_then_dropout(self):
        pipe = pipeline()
        first = step(pipe, 0)
        self.assertTrue(first.valid and first.keypoint_valid)
        self.assertFalse(first.prediction_valid)
        self.assertGreater(min(first.head_x, first.head_y, first.track_id), 0)
        self.assertEqual(first.target_type, "head")
        self.assertEqual(first.mode, "track")
        pipe.detector = Mock()
        pipe.detector.detect.return_value = []
        for i in range(1, 7):
            reply = step(pipe, i)
            self.assertFalse(reply.keypoint_valid)
            self.assertEqual(reply.target_type, "head")
            self.assertEqual((reply.head_x, reply.head_y), (0, 0))
            if i < 5:
                self.assertEqual(reply.mode, "track")
                self.assertTrue(reply.valid and reply.prediction_valid)
                self.assertNotEqual((reply.predicted_x, reply.predicted_y), (0, 0))
            else:
                self.assertEqual(reply.mode, "lost")
                self.assertFalse(reply.valid)
                self.assertEqual((reply.dx, reply.dy), (0, 0))

    def test_new_track_resets_filter(self):
        tracker = Mock()
        tracker.get_track.return_value = None
        tracker.main_target.side_effect = lambda tracks: tracks[0]
        pipe = pipeline(tracker=tracker)
        for fid, x in enumerate((100.0, 2000.0)):
            track = Track(
                fid + 1,
                x - 20,
                x - 20,
                x + 20,
                x + 20,
                0.9,
                0,
                0,
                1,
                head_x=x,
                head_y=x,
                head_confidence=0.9,
                keypoint_valid=True,
            )
            tracker.update.return_value = [track]
            result = step(pipe, fid)
            self.assertEqual(result.track_id, fid + 1)
            self.assertTrue(result.keypoint_valid and pipe.estimator.has_state)
            self.assertEqual((result.head_x, result.head_y), (x, x))

    def test_repeated_rejections_clear_estimator(self):
        gate = KeypointFilter(
            KeypointFilterConfig(min_head_conf=0.1, max_jump_px=5, max_target_speed_px_per_s=0)
        )
        pipe = pipeline(keypoint_filter=gate)
        pipe.detector = Mock()
        # Keep the box fixed so that only the keypoint filter sees the jump.
        for fid, x in enumerate((100.0, 500.0, 500.0, 500.0, 500.0)):
            pipe.detector.detect.return_value = [
                PoseDetection(
                    fid,
                    (60.0, 60.0, 140.0, 140.0),
                    0.9,
                    0,
                    head_x=x,
                    head_y=x,
                    head_confidence=0.9,
                    keypoint_valid=True,
                )
            ]
            result = step(pipe, fid)
            self.assertEqual(result.keypoint_valid, fid in (0, 4))
            self.assertEqual(pipe.estimator.has_state, fid != 3)
            if fid == 3:
                self.assertFalse(result.prediction_valid)

    def test_measurement_and_prediction_age(self):
        result = ControlPacket(
            7,
            1,
            2,
            3,
            4,
            5,
            6,
            True,
            11,
            0,
            0,
            0.9,
            "track",
            0,
            head_x=42,
            head_y=24,
            keypoint_valid=True,
            prediction_valid=True,
            predicted_x=200,
            predicted_y=100,
        )
        ctx = AimContext(0, 0, 1)
        self.assertEqual(_resolve_target_point(result, ctx, 10, None, 40), ((42, 24), 10))
        result.keypoint_valid = False
        self.assertEqual(_resolve_target_point(result, ctx, 10.02, 10, 40), ((200, 100), 10))
        self.assertEqual(_resolve_target_point(result, ctx, 10.06, 10, 40), (None, 10))
        self.assertEqual(_resolve_target_point(result, ctx, 10, None, 40), (None, None))
        result.prediction_valid = False
        self.assertEqual(_resolve_target_point(result, ctx, 10, 10, 40), (None, 10))

    def test_executor_limits(self):
        limits = ExecutorLimits()
        for field in ("max_dx", "max_dy", "max_rate_px_per_s", "deadzone_px", "max_predict_age_ms"):
            self.assertTrue(hasattr(limits, field))
        for field in ("max_accel_px_per_s2", "follow_time_s"):
            self.assertFalse(hasattr(limits, field))
