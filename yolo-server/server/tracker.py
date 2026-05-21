from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from .detector import PoseDetection


@dataclass(slots=True)
class Track:
    track_id: int
    x1: float
    y1: float
    x2: float
    y2: float
    confidence: float
    class_id: int
    lost_count: int
    hits: int
    # Head/keypoint payload carried through from the matched detection.
    # Tracking itself is bbox-only (doc §3.4) — these fields exist so the
    # pipeline can drive Kalman/PID off the head point of the active track.
    head_x: float = 0.0
    head_y: float = 0.0
    head_confidence: float = 0.0
    keypoint_valid: bool = False

    @property
    def center_x(self) -> float:
        return (self.x1 + self.x2) / 2.0

    @property
    def center_y(self) -> float:
        return (self.y1 + self.y2) / 2.0


@dataclass(slots=True)
class TrackerConfig:
    track_thresh: float = 0.5
    match_iou_thresh: float = 0.3
    track_buffer: int = 30


class IouTracker:
    """Minimal IoU + greedy-assignment tracker.

    NOTE: This is NOT ByteTrack. It implements the doc §3.4 contract
    (stable track_id, lost_count, short-occlusion survival) with the
    bare-minimum logic, since the `bytetracker` package is not available
    in this environment. Drop in a real ByteTrack later by replacing
    `update()`.

    Association is bbox-IoU only; per-frame head/keypoint payload is
    attached to the matched track so the pipeline can read it back.
    """

    def __init__(self, config: TrackerConfig | None = None) -> None:
        self.config = config or TrackerConfig()
        self._tracks: dict[int, Track] = {}
        self._next_id = 1

    def update(self, detections: list[PoseDetection]) -> list[Track]:
        candidates = [d for d in detections if d.confidence >= self.config.track_thresh]

        # Greedy match by descending confidence × best-IoU.
        unmatched_dets = list(range(len(candidates)))
        unmatched_tracks = list(self._tracks.keys())
        pairs: list[tuple[int, int, float]] = []
        for di, det in enumerate(candidates):
            for tid in unmatched_tracks:
                iou = _iou(det, self._tracks[tid])
                if iou >= self.config.match_iou_thresh:
                    pairs.append((di, tid, iou))
        pairs.sort(key=lambda p: p[2], reverse=True)

        used_dets: set[int] = set()
        used_tracks: set[int] = set()
        for di, tid, _ in pairs:
            if di in used_dets or tid in used_tracks:
                continue
            self._absorb(tid, candidates[di])
            used_dets.add(di)
            used_tracks.add(tid)

        # Age unmatched existing tracks BEFORE spawning new ones, so new
        # tracks aren't immediately marked as lost.
        for tid in list(self._tracks.keys()):
            if tid in used_tracks:
                continue
            track = self._tracks[tid]
            track.lost_count += 1
            if track.lost_count > self.config.track_buffer:
                self._tracks.pop(tid, None)

        for di in unmatched_dets:
            if di in used_dets:
                continue
            self._spawn(candidates[di])

        return [t for t in self._tracks.values() if t.lost_count == 0]

    def main_target(self, tracks: list[Track]) -> Optional[Track]:
        if not tracks:
            return None
        return max(tracks, key=lambda t: (t.hits, t.confidence))

    def _absorb(self, tid: int, det: PoseDetection) -> None:
        track = self._tracks[tid]
        track.x1 = det.x1
        track.y1 = det.y1
        track.x2 = det.x2
        track.y2 = det.y2
        track.confidence = det.box_confidence
        track.class_id = det.class_id
        track.lost_count = 0
        track.hits += 1
        track.head_x = det.head_x
        track.head_y = det.head_y
        track.head_confidence = det.head_confidence
        track.keypoint_valid = det.keypoint_valid

    def _spawn(self, det: PoseDetection) -> None:
        track = Track(
            track_id=self._next_id,
            x1=det.x1,
            y1=det.y1,
            x2=det.x2,
            y2=det.y2,
            confidence=det.box_confidence,
            class_id=det.class_id,
            lost_count=0,
            hits=1,
            head_x=det.head_x,
            head_y=det.head_y,
            head_confidence=det.head_confidence,
            keypoint_valid=det.keypoint_valid,
        )
        self._next_id += 1
        self._tracks[track.track_id] = track


def _iou(a: PoseDetection, b: Track) -> float:
    ix1 = max(a.x1, b.x1)
    iy1 = max(a.y1, b.y1)
    ix2 = min(a.x2, b.x2)
    iy2 = min(a.y2, b.y2)
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    area_a = max(0.0, a.x2 - a.x1) * max(0.0, a.y2 - a.y1)
    area_b = max(0.0, b.x2 - b.x1) * max(0.0, b.y2 - b.y1)
    union = area_a + area_b - inter
    if union <= 0.0:
        return 0.0
    return inter / union
