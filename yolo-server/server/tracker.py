from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Protocol

try:
    from scipy.optimize import linear_sum_assignment
except ImportError:  # pragma: no cover - exercised only in lean deploy envs
    linear_sum_assignment = None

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
    # Shared
    track_thresh: float = 0.5          # IouTracker: detection acceptance floor
    match_iou_thresh: float = 0.3      # both: IoU floor for an accepted match
    track_buffer: int = 30             # both: frames a lost track survives

    # ByteTracker — two-stage association thresholds
    track_high_thresh: float = 0.5     # stage-1 detection floor
    track_low_thresh: float = 0.1      # stage-2 detection floor (low-conf rescue band)
    new_track_thresh: float = 0.6      # only unmatched stage-1 dets at/above this spawn new tracks
    min_head_conf: float = 0.35        # head payload trust gate for stage-2 matches


class Tracker(Protocol):
    def update(self, detections: list[PoseDetection]) -> list[Track]:
        ...

    def main_target(self, tracks: list[Track]) -> Optional[Track]:
        ...

    def get_track(self, track_id: int) -> Optional[Track]:
        """Return the buffered Track with this id, regardless of lost_count.

        update() only returns tracks with lost_count==0 — fine for "what
        am I seeing this frame", but the pipeline also needs to ask "is
        my locked target still alive within track_buffer?" so it doesn't
        switch targets the instant the active one drops a single frame.
        Returns None once the tracker has fully evicted the id.
        """
        ...


class IouTracker:
    """Minimal IoU + greedy-assignment tracker.

    NOTE: This is NOT ByteTrack. It remains as a tiny fallback for
    `tracker.type: iou` and for comparing ByteTracker behavior against the
    previous implementation.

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

    def get_track(self, track_id: int) -> Optional[Track]:
        return self._tracks.get(track_id)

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


class ByteTracker:
    """ByteTrack-style two-stage IoU tracker.

    Stage 1: high-confidence detections (>= track_high_thresh) associate
    against ALL non-removed tracks (active + lost-but-within-buffer).
    Stage 2: low-confidence detections in [track_low_thresh, track_high_thresh)
    associate against tracks that survived stage 1 unmatched (active only).
    This second pass is the "rescue" that recovers partially occluded
    targets whose detection score dropped below the stage-1 floor.

    Bbox motion is approximated by the last observed bbox — at 60 Hz with
    a near-static gimbal, frame-to-frame displacement is small and the
    downstream head-point Kalman in pipeline.py already does the heavy
    smoothing. A per-track Kalman can be added later if track_id_switch_count
    stays high.

    Head/keypoint payload semantics:
      - stage-1 match: copy through verbatim (same as IouTracker).
      - stage-2 match: only trust head payload if det.keypoint_valid AND
        det.head_confidence >= min_head_conf; otherwise update the bbox but
        mark keypoint_valid=False so the pipeline falls into its predict-only
        branch (pipeline.py §"keypoint_valid is False" path).

    Output contract matches IouTracker: returns tracks with lost_count == 0,
    so InferencePipeline needs zero changes.
    """

    def __init__(self, config: TrackerConfig | None = None) -> None:
        self.config = config or TrackerConfig()
        self._tracks: dict[int, Track] = {}
        self._next_id = 1

    def update(self, detections: list[PoseDetection]) -> list[Track]:
        cfg = self.config
        high_dets: list[PoseDetection] = []
        low_dets: list[PoseDetection] = []
        for det in detections:
            if det.box_confidence >= cfg.track_high_thresh:
                high_dets.append(det)
            elif det.box_confidence >= cfg.track_low_thresh:
                low_dets.append(det)

        track_list = list(self._tracks.values())

        # Stage 1: high-conf dets ↔ all tracks
        m1, _, un_tr1 = self._associate(high_dets, track_list)
        for di, ti in m1:
            self._absorb(track_list[ti], high_dets[di], stage=1)
        matched_track_ids: set[int] = {track_list[ti].track_id for _, ti in m1}
        matched_high_dets: set[int] = {di for di, _ in m1}

        # Stage 2: low-conf dets ↔ active tracks unmatched in stage 1.
        # Lost-but-not-removed tracks are intentionally excluded here —
        # re-finding from low-conf alone is too noisy.
        stage2_tracks = [track_list[ti] for ti in un_tr1 if track_list[ti].lost_count == 0]
        m2, _, _ = self._associate(low_dets, stage2_tracks)
        for di, local_ti in m2:
            self._absorb(stage2_tracks[local_ti], low_dets[di], stage=2)
            matched_track_ids.add(stage2_tracks[local_ti].track_id)

        # Age every track we did not match this frame.
        for tid in list(self._tracks.keys()):
            if tid in matched_track_ids:
                continue
            track = self._tracks[tid]
            track.lost_count += 1
            if track.lost_count > cfg.track_buffer:
                self._tracks.pop(tid, None)

        # Spawn from unmatched stage-1 dets above the (stricter) new-track gate.
        for di, det in enumerate(high_dets):
            if di in matched_high_dets:
                continue
            if det.box_confidence >= cfg.new_track_thresh:
                self._spawn(det)

        return [t for t in self._tracks.values() if t.lost_count == 0]

    def main_target(self, tracks: list[Track]) -> Optional[Track]:
        if not tracks:
            return None
        return max(tracks, key=lambda t: (t.hits, t.confidence))

    def get_track(self, track_id: int) -> Optional[Track]:
        return self._tracks.get(track_id)

    def _associate(
        self,
        dets: list[PoseDetection],
        tracks: list[Track],
    ) -> tuple[list[tuple[int, int]], list[int], list[int]]:
        """Hungarian assignment over 1 - IoU, then filter by IoU floor.

        Returns (matches, unmatched_det_idxs, unmatched_track_idxs).
        """
        if not dets or not tracks:
            return [], list(range(len(dets))), list(range(len(tracks)))

        iou_matrix = [
            [_iou(det, track) for track in tracks]
            for det in dets
        ]

        if linear_sum_assignment is not None:
            row_ind, col_ind = linear_sum_assignment(
                [[1.0 - iou for iou in row] for row in iou_matrix]
            )
            candidate_pairs = [(int(r), int(c)) for r, c in zip(row_ind, col_ind)]
        else:
            candidate_pairs = _greedy_iou_pairs(iou_matrix)

        matches: list[tuple[int, int]] = []
        matched_dets: set[int] = set()
        matched_tracks: set[int] = set()
        floor = self.config.match_iou_thresh
        for r, c in candidate_pairs:
            if iou_matrix[r][c] >= floor:
                matches.append((r, c))
                matched_dets.add(r)
                matched_tracks.add(c)
        unmatched_dets = [i for i in range(len(dets)) if i not in matched_dets]
        unmatched_tracks = [j for j in range(len(tracks)) if j not in matched_tracks]
        return matches, unmatched_dets, unmatched_tracks

    def _absorb(self, track: Track, det: PoseDetection, stage: int) -> None:
        track.x1 = det.x1
        track.y1 = det.y1
        track.x2 = det.x2
        track.y2 = det.y2
        track.confidence = det.box_confidence
        track.class_id = det.class_id
        track.lost_count = 0
        track.hits += 1
        if stage == 1:
            track.head_x = det.head_x
            track.head_y = det.head_y
            track.head_confidence = det.head_confidence
            track.keypoint_valid = det.keypoint_valid
        else:
            # Stage-2 (low-conf detection): keypoints are often garbage at
            # this score band. Only trust them when the head itself self-reports
            # above min_head_conf; otherwise keep the bbox update but tell the
            # pipeline to go predict-only.
            if det.keypoint_valid and det.head_confidence >= self.config.min_head_conf:
                track.head_x = det.head_x
                track.head_y = det.head_y
                track.head_confidence = det.head_confidence
                track.keypoint_valid = True
            else:
                track.keypoint_valid = False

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


def build_tracker(
    tracker_type: str | None,
    config: TrackerConfig,
) -> IouTracker | ByteTracker:
    """Factory for tracker.type. Unknown values fall back to IouTracker."""
    if tracker_type == "bytetrack":
        return ByteTracker(config)
    if tracker_type not in ("iou", None):
        print(f"[config] tracker.type={tracker_type!r} unknown; using IouTracker")
    return IouTracker(config)


def _greedy_iou_pairs(iou_matrix: list[list[float]]) -> list[tuple[int, int]]:
    pairs: list[tuple[int, int, float]] = []
    for di, row in enumerate(iou_matrix):
        for ti, iou in enumerate(row):
            pairs.append((di, ti, iou))
    pairs.sort(key=lambda p: p[2], reverse=True)

    out: list[tuple[int, int]] = []
    used_dets: set[int] = set()
    used_tracks: set[int] = set()
    for di, ti, _ in pairs:
        if di in used_dets or ti in used_tracks:
            continue
        out.append((di, ti))
        used_dets.add(di)
        used_tracks.add(ti)
    return out
