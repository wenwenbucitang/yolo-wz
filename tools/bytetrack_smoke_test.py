from __future__ import annotations

import importlib
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    sys.path.insert(0, str(ROOT / "yolo-server"))
    try:
        detector = importlib.import_module("server.detector")
        tracker_mod = importlib.import_module("server.tracker")
        server_main = importlib.import_module("server.main")
        pipeline_mod = importlib.import_module("server.pipeline")
        controller_mod = importlib.import_module("server.controller")
        estimator_mod = importlib.import_module("server.estimator")
        common_mod = importlib.import_module("server.common")
    finally:
        sys.path.remove(str(ROOT / "yolo-server"))

    PoseDetection = detector.PoseDetection
    NullDetector = detector.NullDetector
    ByteTracker = tracker_mod.ByteTracker
    TrackerConfig = tracker_mod.TrackerConfig

    # --- Empty-detector-from-start: must not crash, must not spawn anything.
    tracker_empty = ByteTracker(TrackerConfig(track_buffer=2))
    _assert(tracker_empty.update([]) == [], "empty detector on cold tracker must return []")
    _assert(tracker_empty.main_target([]) is None, "main_target on empty list must return None")
    _assert(len(tracker_empty._tracks) == 0, "empty cold tracker must not store any tracks")

    cfg = TrackerConfig(
        match_iou_thresh=0.3,
        track_buffer=2,
        track_high_thresh=0.5,
        track_low_thresh=0.1,
        new_track_thresh=0.6,
        min_head_conf=0.35,
    )

    tracker = ByteTracker(cfg)

    # --- Stable track_id across consecutive high-conf frames.
    first = tracker.update([
        _det(PoseDetection, 1, (10, 10, 50, 70), 0.9, head_conf=0.9)
    ])
    _assert(len(first) == 1, "high-confidence detection should spawn a track")
    track_id = first[0].track_id
    _assert(track_id == 1, f"first track_id should be 1, got {track_id}")
    _assert(first[0].keypoint_valid, "spawn must carry head keypoint_valid through")
    _assert(first[0].head_confidence > 0.0, "spawn must carry head_confidence through")

    second_high = tracker.update([
        _det(PoseDetection, 1, (11, 11, 51, 71), 0.85, head_conf=0.9)
    ])
    _assert(len(second_high) == 1, "high-conf follow-up should keep one track")
    _assert(second_high[0].track_id == track_id, "consecutive high-conf detections must keep track_id")
    _assert(second_high[0].keypoint_valid, "consecutive high-conf detections must keep keypoint_valid=True")
    _assert(second_high[0].head_x != 0.0 or second_high[0].head_y != 0.0, "head_x/head_y must be carried through")

    # --- Stage-2 low-conf rescue: track survives but keypoint goes predict-only.
    low_rescue = tracker.update([
        _det(PoseDetection, 2, (12, 12, 52, 72), 0.2, head_conf=0.2)
    ])
    _assert(len(low_rescue) == 1, "low-confidence matching detection should keep track active")
    _assert(low_rescue[0].track_id == track_id, "low-confidence rescue should preserve track_id")
    _assert(low_rescue[0].lost_count == 0, "low-confidence rescue should reset lost_count")
    _assert(not low_rescue[0].keypoint_valid, "low-confidence weak-head match should be predict-only")

    # --- Empty frame: visible-track list empty, track buffered (lost_count==1).
    missed = tracker.update([])
    _assert(missed == [], "missing frame should not return a visible track")
    _assert(track_id in tracker._tracks, "track must still be buffered after first miss")
    _assert(tracker._tracks[track_id].lost_count == 1, "buffered track lost_count must increment")

    # --- Reacquire within buffer: same track_id, full head payload restored.
    reacquired = tracker.update([
        _det(PoseDetection, 3, (14, 14, 54, 74), 0.8, head_conf=0.85)
    ])
    _assert(len(reacquired) == 1, "high-confidence detection should reacquire buffered lost track")
    _assert(reacquired[0].track_id == track_id, "reacquire should preserve track_id")
    _assert(reacquired[0].keypoint_valid, "high-confidence reacquire should restore head payload")
    _assert(reacquired[0].head_confidence >= 0.8, "reacquire must restore real head_confidence")

    # --- Buffered disappearance beyond track_buffer → track gets evicted → next
    # detection spawns a *new* track_id. This is the regression we were missing:
    # we need to prove that after track_buffer+1 empty frames the tracker actually
    # drops the old id (so identity doesn't silently linger).
    expire_tracker = ByteTracker(cfg)
    spawn = expire_tracker.update([
        _det(PoseDetection, 10, (100, 100, 160, 200), 0.9, head_conf=0.9)
    ])
    first_id = spawn[0].track_id
    # cfg.track_buffer == 2 → lost_count survives values 1, 2; removed at 3.
    for empty_idx in range(cfg.track_buffer + 1):
        out = expire_tracker.update([])
        _assert(out == [], f"empty frame #{empty_idx} must produce no visible tracks")
    _assert(
        first_id not in expire_tracker._tracks,
        f"expired track {first_id} must be evicted after track_buffer+1 empty frames",
    )
    # New detection at the same place after eviction must NOT reuse the old id.
    fresh = expire_tracker.update([
        _det(PoseDetection, 99, (100, 100, 160, 200), 0.9, head_conf=0.9)
    ])
    _assert(len(fresh) == 1, "fresh high-conf det after eviction must spawn a new track")
    _assert(
        fresh[0].track_id != first_id,
        f"new track after eviction must NOT reuse {first_id}, got {fresh[0].track_id}",
    )
    _assert(
        fresh[0].track_id > first_id,
        "new track ids must monotonically increase, not wrap",
    )

    # --- Two simultaneous targets keep distinct ids and don't swap.
    two_tracker = ByteTracker(cfg)
    seen = two_tracker.update([
        _det(PoseDetection, 100, (10, 10, 50, 70), 0.9, head_conf=0.9),
        _det(PoseDetection, 101, (300, 300, 360, 380), 0.9, head_conf=0.9),
    ])
    _assert(len(seen) == 2, "two well-separated high-conf detections must spawn two tracks")
    id_a = next(t.track_id for t in seen if t.x1 < 100)
    id_b = next(t.track_id for t in seen if t.x1 >= 100)
    _assert(id_a != id_b, "two simultaneous tracks must have different ids")
    seen2 = two_tracker.update([
        _det(PoseDetection, 102, (11, 11, 51, 71), 0.9, head_conf=0.9),
        _det(PoseDetection, 103, (301, 301, 361, 381), 0.9, head_conf=0.9),
    ])
    id_a2 = next(t.track_id for t in seen2 if t.x1 < 100)
    id_b2 = next(t.track_id for t in seen2 if t.x1 >= 100)
    _assert(id_a == id_a2, "left track id must stay stable across frames")
    _assert(id_b == id_b2, "right track id must stay stable across frames")

    # --- Low-conf-alone must not spawn (existing invariant kept under regression).
    tracker2 = ByteTracker(cfg)
    low_only = tracker2.update([
        _det(PoseDetection, 4, (100, 100, 150, 180), 0.2, head_conf=0.8)
    ])
    _assert(low_only == [], "low-confidence detection alone must not spawn a new track")
    _assert(len(tracker2._tracks) == 0, "tracker should not store low-confidence-only tracks")

    # --- Pipeline-level: empty detector output never crashes the whole inference
    # path, and never regresses the head-keypoint contract. We use NullDetector
    # for the structural plumbing (detector → tracker → pipeline → ControlPacket).
    pipeline = pipeline_mod.InferencePipeline(
        detector=NullDetector(),
        tracker=ByteTracker(cfg),
        estimator=estimator_mod.KalmanEstimator2D(estimator_mod.KalmanConfig()),
        controller=controller_mod.PidController(controller_mod.PidConfig()),
        metrics=common_mod.MetricsRegistry(pipeline_mod.METRIC_SPECS),
        config=pipeline_mod.PipelineConfig(lost_after_frames=3),
    )

    protocol = importlib.import_module("server.protocol")
    VideoPacket = protocol.VideoPacket

    def _packet(frame_id: int) -> "protocol.VideoPacket":
        ts = 1_000_000_000 + frame_id * 16_000_000
        return VideoPacket(
            frame_id=frame_id,
            timestamp_capture_ns=ts,
            timestamp_encode_ns=ts,
            timestamp_client_send_ns=ts,
            width=640, height=480,
            roi_x=0, roi_y=0, roi_w=640, roi_h=480,
            codec="jpeg", payload=b"",
        )

    first_control = pipeline.run(_packet(0), recv_ns=1_000_000_000)
    _assert(first_control.target_type == "head", "ControlPacket target_type must be 'head'")
    _assert(first_control.keypoint_valid, "NullDetector emits a valid head — keypoint_valid must be True")
    _assert(first_control.head_x != 0.0 or first_control.head_y != 0.0, "head_x/head_y must be carried through")
    _assert(first_control.mode == "track", "frame with valid head must emit mode=track")
    _assert(first_control.track_id > 0, "track_id must be positive once a track is alive")

    # Now stub the detector to return [] for a few frames, ensuring no crash and
    # that the head-keypoint contract is preserved (no bbox-center substitution).
    class _EmptyDetector:
        def detect(self, _packet):
            return []

    pipeline.detector = _EmptyDetector()
    for empty_frame in range(5):
        ctrl = pipeline.run(_packet(empty_frame + 1), recv_ns=1_000_000_000 + (empty_frame + 1) * 16_000_000)
        _assert(ctrl.target_type == "head", "empty detector must still emit target_type='head'")
        _assert(not ctrl.keypoint_valid, "empty detector frame must report keypoint_valid=False")
        _assert(ctrl.head_x == 0.0 and ctrl.head_y == 0.0, "empty detector frame must NOT emit a head position")

    # --- Config wiring (unchanged from before — guards regression on YAML loading).
    args = server_main.build_effective_args(
        server_main.parse_args(["--config", str(ROOT / "configs/server.yaml")])
    )
    _assert(args.tracker_type == "bytetrack", "server config should enable ByteTrack")
    _assert(args.track_low_thresh == 0.1, "track_low_thresh should load from config")
    _assert(args.new_track_thresh == 0.6, "new_track_thresh should load from config")
    cli_args = server_main.build_effective_args(
        server_main.parse_args(["--track-thresh", "0.42"])
    )
    _assert(cli_args.track_high_thresh == 0.42, "--track-thresh should alias ByteTrack high threshold")

    print("bytetrack smoke ok")
    return 0


def _det(
    PoseDetection,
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


def _assert(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


if __name__ == "__main__":
    raise SystemExit(main())
