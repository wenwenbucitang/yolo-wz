import unittest

from app import executor
from server import common, controller, estimator, pipeline, protocol, tracker
from server.detector import PoseDetection
from server.tracker import ByteTracker, TrackerConfig


def _det(
    detection_id: int,
    bbox: tuple[float, float, float, float],
    box_conf: float,
    *,
    head_conf: float,
):
    return PoseDetection(
        detection_id=detection_id,
        bbox_xyxy=bbox,
        box_confidence=box_conf,
        class_id=0,
        keypoints_xy=[((bbox[0] + bbox[2]) / 2.0, bbox[1])] * 17,
        keypoints_conf=[head_conf] * 17,
        head_x=(bbox[0] + bbox[2]) / 2.0,
        head_y=bbox[1],
        head_confidence=head_conf,
        keypoint_valid=head_conf > 0.0,
    )


def _make_det(cx: float, cy: float, half: float = 50.0, conf: float = 0.9):
    return PoseDetection(
        detection_id=0,
        bbox_xyxy=(cx - half, cy - half, cx + half, cy + half),
        box_confidence=conf,
        class_id=0,
        keypoints_xy=[(cx, cy - half * 0.6)],
        keypoints_conf=[conf],
        head_x=cx,
        head_y=cy - half * 0.6,
        head_confidence=conf,
        keypoint_valid=True,
    )


class TrackingTests(unittest.TestCase):
    def setUp(self):
        self.cfg = TrackerConfig(
            match_iou_thresh=0.3,
            track_buffer=2,
            track_high_thresh=0.5,
            track_low_thresh=0.1,
            new_track_thresh=0.6,
            min_head_conf=0.35,
        )

    def test_empty(self):
        tracker = ByteTracker(self.cfg)
        self.assertEqual(tracker.update([]), [])
        self.assertIsNone(tracker.main_target([]))
        self.assertFalse(tracker._tracks)

    def test_recovery(self):
        tracker = ByteTracker(self.cfg)

        # --- Stable track_id across consecutive high-conf frames.
        first = tracker.update([_det(1, (10, 10, 50, 70), 0.9, head_conf=0.9)])
        self.assertTrue(len(first) == 1, "high-confidence detection should spawn a track")
        track_id = first[0].track_id
        self.assertTrue(track_id == 1, f"first track_id should be 1, got {track_id}")
        self.assertTrue(first[0].keypoint_valid, "spawn must carry head keypoint_valid through")
        self.assertTrue(first[0].head_confidence > 0.0, "spawn must carry head_confidence through")

        second_high = tracker.update([_det(1, (11, 11, 51, 71), 0.85, head_conf=0.9)])
        self.assertTrue(len(second_high) == 1, "high-conf follow-up should keep one track")
        self.assertTrue(
            second_high[0].track_id == track_id, "consecutive high-conf detections must keep track_id"
        )
        self.assertTrue(
            second_high[0].keypoint_valid,
            "consecutive high-conf detections must keep keypoint_valid=True",
        )
        self.assertTrue(
            second_high[0].head_x != 0.0 or second_high[0].head_y != 0.0,
            "head_x/head_y must be carried through",
        )

        # --- Stage-2 low-conf rescue: track survives but keypoint goes predict-only.
        low_rescue = tracker.update([_det(2, (12, 12, 52, 72), 0.2, head_conf=0.2)])
        self.assertTrue(
            len(low_rescue) == 1, "low-confidence matching detection should keep track active"
        )
        self.assertTrue(
            low_rescue[0].track_id == track_id, "low-confidence rescue should preserve track_id"
        )
        self.assertTrue(low_rescue[0].lost_count == 0, "low-confidence rescue should reset lost_count")
        self.assertTrue(
            not low_rescue[0].keypoint_valid, "low-confidence weak-head match should be predict-only"
        )

        # --- Empty frame: visible-track list empty, track buffered (lost_count==1).
        missed = tracker.update([])
        self.assertTrue(missed == [], "missing frame should not return a visible track")
        self.assertTrue(track_id in tracker._tracks, "track must still be buffered after first miss")
        self.assertTrue(
            tracker._tracks[track_id].lost_count == 1, "buffered track lost_count must increment"
        )

        # --- Reacquire within buffer: same track_id, full head payload restored.
        reacquired = tracker.update([_det(3, (14, 14, 54, 74), 0.8, head_conf=0.85)])
        self.assertTrue(
            len(reacquired) == 1, "high-confidence detection should reacquire buffered lost track"
        )
        self.assertTrue(reacquired[0].track_id == track_id, "reacquire should preserve track_id")
        self.assertTrue(
            reacquired[0].keypoint_valid, "high-confidence reacquire should restore head payload"
        )
        self.assertTrue(
            reacquired[0].head_confidence >= 0.8, "reacquire must restore real head_confidence"
        )

    def test_expiration(self):
        expire_tracker = ByteTracker(self.cfg)
        spawn = expire_tracker.update([_det(10, (100, 100, 160, 200), 0.9, head_conf=0.9)])
        first_id = spawn[0].track_id
        # self.cfg.track_buffer == 2 → lost_count survives values 1, 2; removed at 3.
        for empty_idx in range(self.cfg.track_buffer + 1):
            out = expire_tracker.update([])
            self.assertTrue(out == [], f"empty frame #{empty_idx} must produce no visible tracks")
        self.assertTrue(
            first_id not in expire_tracker._tracks,
            f"expired track {first_id} must be evicted after track_buffer+1 empty frames",
        )
        # New detection at the same place after eviction must NOT reuse the old id.
        fresh = expire_tracker.update([_det(99, (100, 100, 160, 200), 0.9, head_conf=0.9)])
        self.assertTrue(len(fresh) == 1, "fresh high-conf det after eviction must spawn a new track")
        self.assertTrue(
            fresh[0].track_id != first_id,
            f"new track after eviction must NOT reuse {first_id}, got {fresh[0].track_id}",
        )
        self.assertTrue(
            fresh[0].track_id > first_id,
            "new track ids must monotonically increase, not wrap",
        )

    def test_two_targets(self):
        # --- Two simultaneous targets keep distinct ids and don't swap.
        two_tracker = ByteTracker(self.cfg)
        seen = two_tracker.update(
            [
                _det(100, (10, 10, 50, 70), 0.9, head_conf=0.9),
                _det(101, (300, 300, 360, 380), 0.9, head_conf=0.9),
            ]
        )
        self.assertTrue(len(seen) == 2, "two well-separated high-conf detections must spawn two tracks")
        id_a = next(t.track_id for t in seen if t.x1 < 100)
        id_b = next(t.track_id for t in seen if t.x1 >= 100)
        self.assertTrue(id_a != id_b, "two simultaneous tracks must have different ids")
        seen2 = two_tracker.update(
            [
                _det(102, (11, 11, 51, 71), 0.9, head_conf=0.9),
                _det(103, (301, 301, 361, 381), 0.9, head_conf=0.9),
            ]
        )
        id_a2 = next(t.track_id for t in seen2 if t.x1 < 100)
        id_b2 = next(t.track_id for t in seen2 if t.x1 >= 100)
        self.assertTrue(id_a == id_a2, "left track id must stay stable across frames")
        self.assertTrue(id_b == id_b2, "right track id must stay stable across frames")

    def test_no_weak_spawn(self):
        # --- Low-conf-alone must not spawn (existing invariant kept under regression).
        tracker2 = ByteTracker(self.cfg)
        low_only = tracker2.update([_det(4, (100, 100, 150, 180), 0.2, head_conf=0.8)])
        self.assertTrue(low_only == [], "low-confidence detection alone must not spawn a new track")
        self.assertTrue(
            len(tracker2._tracks) == 0, "tracker should not store low-confidence-only tracks"
        )


class MotionTests(unittest.TestCase):
    def test_tracker_holds_id_at_high_speed(self) -> None:
        # 120 px/frame on a 100 px-wide box → consecutive boxes do NOT overlap
        # (IoU = 0). Legacy association would re-id every frame.
        tr = tracker.ByteTracker(tracker.TrackerConfig())
        ids = set()
        x = 100.0
        for k in range(20):
            tracks = tr.update([_make_det(x, 200.0)])
            self.assertTrue(len(tracks) == 1, f"frame {k}: expected exactly 1 track, got {len(tracks)}")
            ids.add(tracks[0].track_id)
            x += 120.0
        self.assertTrue(
            len(ids) == 1,
            f"track_id must survive 120 px/frame motion (7200 px/s @60FPS); saw ids={ids}",
        )

    def test_tracker_survives_dropout_mid_flight(self) -> None:
        tr = tracker.ByteTracker(tracker.TrackerConfig())
        x = 100.0
        tid = None
        for _ in range(6):  # establish velocity
            tracks = tr.update([_make_det(x, 200.0)])
            tid = tracks[0].track_id
            x += 90.0
        for _ in range(3):  # detector blind (motion blur burst); target keeps moving
            tr.update([])
            x += 90.0
        tracks = tr.update([_make_det(x, 200.0)])  # reappears ~360 px further on
        self.assertTrue(len(tracks) == 1, "exactly one track after dropout re-acquire")
        self.assertTrue(
            tracks[0].track_id == tid,
            f"id must survive a 3-frame dropout at 90 px/frame (projected search box); "
            f"got {tracks[0].track_id} != {tid}",
        )

    def test_legacy_assoc_still_switches_id(self) -> None:
        """Meta-test: with motion_assoc disabled the same scenario MUST re-id —
        proving the new path is what holds the lock (not an accident)."""
        tr = tracker.ByteTracker(tracker.TrackerConfig(motion_assoc=False))
        ids = set()
        x = 100.0
        for _ in range(6):
            tracks = [t for t in tr.update([_make_det(x, 200.0)])]
            if tracks:
                ids.add(tracks[0].track_id)
            x += 120.0
        self.assertTrue(
            len(ids) > 1,
            "legacy (motion_assoc=false) should ID-switch at 120 px/frame — if it "
            "doesn't, this smoke test's fast-motion scenario is too easy",
        )

    def test_single_jump_cannot_reverse_the_velocity_at_rest(self):
        est = estimator.KalmanEstimator2D()
        for k in range(60):
            est.update(200, 200, k / 60)
        est.update(300, 200, 1.0)
        est.update(200, 200, 1 + 1 / 60)
        ahead = est.predict_ahead(0.032)
        self.assertEqual((ahead.x, ahead.vx), (200, 0))

    def test_confirmed_step_ignores_small_noise_in_reset_velocity(self):
        for fps in (30, 60, 120):
            with self.subTest(fps=fps):
                est = estimator.KalmanEstimator2D()
                for k in range(fps):
                    est.update(200, 200, k / fps)
                est.update(200, 225, 1.0)
                est.update(201, 224, 1 + 1 / fps)
                ahead = est.predict_ahead(0.032)
                self.assertEqual((ahead.x, ahead.y), (201, 224))
                self.assertEqual((ahead.vx, ahead.vy), (0, 0))

    def test_innovation_reset_preserves_velocity(self) -> None:
        est = estimator.KalmanEstimator2D(estimator.KalmanConfig())
        dt = 1.0 / 60.0
        # 3500 px/s: per-frame innovation ≈ 58 px exceeds the gate. With a v=0 re-seed
        # this would re-trigger every frame and predict_ahead would never lead.
        x = 0.0
        for k in range(30):
            est.update(x, 0.0, k * dt)
            x += 3500.0 * dt
        ahead = est.predict_ahead(0.030)
        filt = est.predict_ahead(0.0)
        self.assertTrue(
            ahead.vx > 1000.0, f"velocity must survive divergence recovery (vx={ahead.vx:.0f})"
        )
        self.assertTrue(
            ahead.x - filt.x > 20.0,
            f"predict_ahead must lead a 3500 px/s target (lead={ahead.x - filt.x:.1f}px)",
        )

    def test_pipeline_coast_extrapolates(self) -> None:

        class _ScriptedDetector:
            def __init__(self):
                self.x = 100.0
                self.blind = False

            def detect(self, _packet):
                if self.blind:
                    return []
                return [_make_det(self.x, 200.0)]

        det = _ScriptedDetector()
        pipe = pipeline.InferencePipeline(
            detector=det,
            tracker=tracker.ByteTracker(tracker.TrackerConfig()),
            estimator=estimator.KalmanEstimator2D(estimator.KalmanConfig()),
            controller=controller.PidController(controller.PidConfig()),
            metrics=common.MetricsRegistry(pipeline.METRIC_SPECS),
            config=pipeline.PipelineConfig(lost_after_frames=30),
        )

        def packet(fid: int):
            ts = 1_000_000_000 + fid * 16_666_667
            return protocol.VideoPacket(
                frame_id=fid,
                timestamp_capture_ns=ts,
                timestamp_encode_ns=ts,
                timestamp_client_send_ns=ts,
                width=640,
                height=480,
                roi_x=0,
                roi_y=0,
                roi_w=640,
                roi_h=480,
                codec="jpeg",
                payload=b"",
            )

        # Prime with steady 30 px/frame motion (1800 px/s) so Kalman locks the velocity.
        fid = 0
        for _ in range(12):
            pipe.run(packet(fid), recv_ns=fid)
            det.x += 30.0
            fid += 1

        # Dropout burst: detector blind 4 frames. The emitted prediction must
        # keep advancing in the motion direction (extrapolated coast), not freeze.
        det.blind = True
        preds = []
        for _ in range(4):
            ctrl = pipe.run(packet(fid), recv_ns=fid)
            self.assertTrue(ctrl.mode == "track", "must hold mode=track through a short dropout")
            self.assertTrue(ctrl.prediction_valid, "dropout frames must carry prediction_valid=True")
            preds.append(ctrl.predicted_x)
            fid += 1
        advances = [preds[i + 1] - preds[i] for i in range(len(preds) - 1)]
        self.assertTrue(
            all(a > 10.0 for a in advances),
            f"predicted_x must ADVANCE ≈30 px/frame during dropout (got deltas {advances})",
        )

    def test_client_chase_3000px_s_with_dropout(self) -> None:

        import random

        rng = random.Random(5)
        dt = 1.0 / 60.0
        est = estimator.KalmanEstimator2D(estimator.KalmanConfig())
        lim = executor.ExecutorLimits()
        planner = executor.FollowPlanner(lim)
        ctx = executor.AimContext(roi_x=0.0, roi_y=0.0, scale=1.0)

        def pkt(kp_valid, head, pred):
            return protocol.ControlPacket(
                frame_id=0,
                timestamp_capture_ns=0,
                timestamp_server_recv_ns=0,
                timestamp_infer_end_ns=0,
                timestamp_track_end_ns=0,
                timestamp_control_end_ns=0,
                timestamp_server_send_ns=0,
                valid=True,
                target_id=1,
                dx=0.0,
                dy=0.0,
                confidence=0.9,
                mode="track",
                latency_estimate_ms=0.0,
                keypoint_valid=kp_valid,
                head_x=head,
                head_y=0.0,
                prediction_valid=not kp_valid,
                predicted_x=pred,
                predicted_y=0.0,
            )

        selector = executor.AimSelector(lim)
        v = 3000.0
        target = 0.0
        cursor = 0.0
        worst_gap_moving = 0.0
        last_update_ts = 0.0
        for k in range(150):
            now = k * dt
            target += v * dt
            blind = 60 <= k < 64  # 4-frame blur burst mid-flight
            if not blind:
                meas = target + rng.gauss(0, 2.5)
                est.update(meas, 0.0, now)
                last_update_ts = now
            coast = max(0.0, now - last_update_ts)
            ahead = est.predict_ahead(0.030 + coast)
            control = pkt(not blind, meas if not blind else 0.0, ahead.x)

            point = selector.select(control, ctx, now)
            self.assertTrue(point is not None, f"frame {k}: aim must resolve (blind={blind})")
            step, _ = planner.plan(point[0] - cursor, 0.0, now)
            cursor += step
            if k > 30:
                worst_gap_moving = max(worst_gap_moving, abs(target - cursor))
        self.assertTrue(
            worst_gap_moving < 220.0,
            f"cursor must stay within ~loop-latency reach of a 3000 px/s target "
            f"through a 4-frame dropout (worst gap {worst_gap_moving:.0f}px)",
        )
        self.assertTrue(abs(target - cursor) < 120.0, "must re-converge after the dropout")
