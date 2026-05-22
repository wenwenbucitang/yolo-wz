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
    finally:
        sys.path.remove(str(ROOT / "yolo-server"))

    PoseDetection = detector.PoseDetection
    ByteTracker = tracker_mod.ByteTracker
    TrackerConfig = tracker_mod.TrackerConfig

    cfg = TrackerConfig(
        match_iou_thresh=0.3,
        track_buffer=2,
        track_high_thresh=0.5,
        track_low_thresh=0.1,
        new_track_thresh=0.6,
        min_head_conf=0.35,
    )

    tracker = ByteTracker(cfg)
    first = tracker.update([
        _det(PoseDetection, 1, (10, 10, 50, 70), 0.9, head_conf=0.9)
    ])
    _assert(len(first) == 1, "high-confidence detection should spawn a track")
    track_id = first[0].track_id
    _assert(track_id == 1, f"first track_id should be 1, got {track_id}")

    low_rescue = tracker.update([
        _det(PoseDetection, 2, (12, 12, 52, 72), 0.2, head_conf=0.2)
    ])
    _assert(len(low_rescue) == 1, "low-confidence matching detection should keep track active")
    _assert(low_rescue[0].track_id == track_id, "low-confidence rescue should preserve track_id")
    _assert(low_rescue[0].lost_count == 0, "low-confidence rescue should reset lost_count")
    _assert(not low_rescue[0].keypoint_valid, "low-confidence weak-head match should be predict-only")

    missed = tracker.update([])
    _assert(missed == [], "missing frame should not return a visible track")

    reacquired = tracker.update([
        _det(PoseDetection, 3, (14, 14, 54, 74), 0.8, head_conf=0.85)
    ])
    _assert(len(reacquired) == 1, "high-confidence detection should reacquire buffered lost track")
    _assert(reacquired[0].track_id == track_id, "reacquire should preserve track_id")
    _assert(reacquired[0].keypoint_valid, "high-confidence reacquire should restore head payload")

    tracker2 = ByteTracker(cfg)
    low_only = tracker2.update([
        _det(PoseDetection, 4, (100, 100, 150, 180), 0.2, head_conf=0.8)
    ])
    _assert(low_only == [], "low-confidence detection alone must not spawn a new track")
    _assert(len(tracker2._tracks) == 0, "tracker should not store low-confidence-only tracks")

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
