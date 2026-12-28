from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

from scipy.optimize import linear_sum_assignment

from .detector import PoseDetection
from .pose import HeadLandmarks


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
    head_x: float = 0.0
    head_y: float = 0.0
    head_confidence: float = 0.0
    keypoint_valid: bool = False
    visible_count: int = 1
    vx_pf: float = 0.0
    vy_pf: float = 0.0
    head_landmarks: HeadLandmarks = ()

    @property
    def center_x(self) -> float:
        return (self.x1 + self.x2) / 2.0

    @property
    def center_y(self) -> float:
        return (self.y1 + self.y2) / 2.0


@dataclass(slots=True)
class TrackerConfig:
    # Shared
    track_thresh: float = 0.5  # IouTracker: detection acceptance floor
    match_iou_thresh: float = 0.3  # both: IoU floor for an accepted match
    track_buffer: int = 30  # both: frames a lost track survives

    # ByteTracker — two-stage association thresholds
    track_high_thresh: float = 0.5  # stage-1 detection floor
    track_low_thresh: float = 0.1  # stage-2 detection floor (low-conf rescue band)
    new_track_thresh: float = 0.6  # only unmatched stage-1 dets at/above this spawn new tracks
    min_head_conf: float = 0.35  # head payload trust gate for stage-2 matches

    motion_assoc: bool = True
    motion_proj_max_px: float = 160.0
    rescue_dist_factor: float = 1.0


class Tracker(ABC):
    """Common track lifetime. A reset invalidates old IDs without recycling them."""

    def __init__(self, config: TrackerConfig | None = None) -> None:
        self.config = config or TrackerConfig()
        self._tracks: dict[int, Track] = {}
        self._next_id = 1

    def reset(self) -> None:
        self._tracks.clear()

    @abstractmethod
    def update(self, detections: list[PoseDetection]) -> list[Track]: ...

    def main_target(self, tracks: list[Track]) -> Track | None:
        return max(tracks, key=lambda t: (t.hits, t.confidence), default=None)

    def get_track(self, track_id: int) -> Track | None:
        return self._tracks.get(track_id)

    def _age_unmatched(self, tracks, matched_ids: set[int]) -> None:
        for track in tracks:
            if track.track_id not in matched_ids:
                track.lost_count += 1
                if track.lost_count > self.config.track_buffer:
                    del self._tracks[track.track_id]

    @staticmethod
    def _update_detection(track: Track, det: PoseDetection, *, accept_head: bool = True) -> None:
        track.x1, track.y1, track.x2, track.y2 = det.bbox_xyxy
        track.confidence = det.box_confidence
        track.class_id = det.class_id
        track.lost_count = 0
        track.hits += 1
        track.visible_count = det.visible_count
        track.keypoint_valid = accept_head and det.keypoint_valid
        track.head_landmarks = det.head_landmarks if track.keypoint_valid else ()
        if accept_head:
            track.head_x = det.head_x
            track.head_y = det.head_y
            track.head_confidence = det.head_confidence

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
            visible_count=det.visible_count,
            head_landmarks=det.head_landmarks,
        )
        self._next_id += 1
        self._tracks[track.track_id] = track


class IouTracker(Tracker):
    """Greedy matching in order of decreasing overlap."""

    def update(self, detections: list[PoseDetection]) -> list[Track]:
        candidates = [d for d in detections if d.confidence >= self.config.track_thresh]
        tracks = list(self._tracks.values())
        pairs = []
        for di, det in enumerate(candidates):
            for track in tracks:
                iou = _iou_box(det.bbox_xyxy, (track.x1, track.y1, track.x2, track.y2))
                if iou >= self.config.match_iou_thresh:
                    pairs.append((di, track, iou))
        pairs.sort(key=lambda p: p[2], reverse=True)

        used_dets, used_tracks = set(), set()
        for di, track, _ in pairs:
            if di not in used_dets and track.track_id not in used_tracks:
                self._update_detection(track, candidates[di])
                used_dets.add(di)
                used_tracks.add(track.track_id)

        self._age_unmatched(tracks, used_tracks)
        for di, det in enumerate(candidates):
            if di not in used_dets:
                self._spawn(det)
        return [t for t in self._tracks.values() if t.lost_count == 0]


def _iou_box(
    a: tuple[float, float, float, float],
    b: tuple[float, float, float, float],
) -> float:
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = (ix2 - ix1) * (iy2 - iy1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    if union <= 0.0:
        return 0.0
    return inter / union


class ByteTracker(Tracker):
    """Prefer strong matches. Weak boxes can continue, but never create, an ID."""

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

        # Stage 1: high-conf dets ↔ all tracks (IoU on motion-PROJECTED boxes
        # when motion_assoc is on — see _projected_box).
        m1, un_det1, un_tr1 = self._associate(high_dets, track_list)
        for di, ti in m1:
            self._absorb(track_list[ti], high_dets[di], stage=1)
        matched_track_ids: set[int] = {track_list[ti].track_id for _, ti in m1}
        matched_high_dets: set[int] = {di for di, _ in m1}

        # Recover unmatched detections near a projected track center.
        if self.config.motion_assoc and un_det1 and un_tr1:
            rescued = self._rescue_by_distance(
                [(di, high_dets[di]) for di in un_det1],
                [(ti, track_list[ti]) for ti in un_tr1],
            )
            for di, ti in rescued:
                self._absorb(track_list[ti], high_dets[di], stage=1)
                matched_track_ids.add(track_list[ti].track_id)
                matched_high_dets.add(di)
            un_tr1 = [ti for ti in un_tr1 if track_list[ti].track_id not in matched_track_ids]

        if low_dets and un_tr1:
            active = [track_list[i] for i in un_tr1 if track_list[i].lost_count == 0]
            matches, remaining, _ = self._associate(low_dets, active)
            for di, ti in matches:
                self._absorb(active[ti], low_dets[di], stage=2)
                matched_track_ids.add(active[ti].track_id)
            # One missed detection used to make all subsequent weak matches
            # invisible until the detector returned a high score again.
            recent = [track_list[i] for i in un_tr1 if 1 <= track_list[i].lost_count <= 2]
            if remaining and recent:
                for det, track in self._recover_recent([low_dets[i] for i in remaining], recent):
                    self._absorb(track, det, stage=2)
                    matched_track_ids.add(track.track_id)

        self._age_unmatched(track_list, matched_track_ids)
        for di in un_det1:
            det = high_dets[di]
            if di not in matched_high_dets and det.confidence >= cfg.new_track_thresh:
                self._spawn(det)
        return [t for t in self._tracks.values() if t.lost_count == 0]

    def _recover_recent(self, detections, tracks):
        """Require unique, mutually unambiguous overlap after a short gap."""
        gate = max(0.50, self.config.match_iou_thresh)
        boxes = [(t, self._projected_box(t)) for t in tracks]
        pairs = []
        seen, ambiguous = set(), set()
        for det in detections:
            if not (
                det.keypoint_valid and det.head_confidence >= self.config.min_head_conf
                and det.visible_count >= 2 and det.box_confidence >= 0.25
            ):
                continue
            candidates = [
                t for t, box in boxes
                if t.class_id == det.class_id and _iou_box(det.bbox_xyxy, box) >= gate
            ]
            if len(candidates) != 1:
                ambiguous.update(t.track_id for t in candidates)
                continue
            track = candidates[0]
            if track.track_id in seen:
                ambiguous.add(track.track_id)
            seen.add(track.track_id)
            pairs.append((det, track))
        return [(d, t) for d, t in pairs if t.hits >= 2 and t.track_id not in ambiguous]

    def _associate(
        self,
        dets: list[PoseDetection],
        tracks: list[Track],
    ) -> tuple[list[tuple[int, int]], list[int], list[int]]:
        """Maximize total overlap, then apply the IoU threshold."""
        if not dets or not tracks:
            return [], list(range(len(dets))), list(range(len(tracks)))
        floor = self.config.match_iou_thresh
        if len(dets) == len(tracks) == 1:
            if _iou_box(dets[0].bbox_xyxy, self._projected_box(tracks[0])) >= floor:
                return [(0, 0)], [], []
            return [], [0], [0]

        boxes = [self._projected_box(t) for t in tracks]
        overlaps = [[_iou_box(det.bbox_xyxy, box) for box in boxes] for det in dets]
        rows, cols = linear_sum_assignment(overlaps, maximize=True)
        matches = []
        matched_dets, matched_tracks = set(), set()
        for r, c in zip(rows.tolist(), cols.tolist()):
            if overlaps[r][c] >= floor:
                matches.append((r, c))
                matched_dets.add(r)
                matched_tracks.add(c)
        unmatched_dets = [i for i in range(len(dets)) if i not in matched_dets]
        unmatched_tracks = [j for j in range(len(tracks)) if j not in matched_tracks]
        return matches, unmatched_dets, unmatched_tracks

    def _projected_box(self, track: Track) -> tuple[float, float, float, float]:
        """Cap velocity per frame, then project over the entire observation gap."""
        if not self.config.motion_assoc:
            return (track.x1, track.y1, track.x2, track.y2)
        vx, vy = track.vx_pf, track.vy_pf
        cap = max(0.0, self.config.motion_proj_max_px)
        vmag = (vx * vx + vy * vy) ** 0.5
        if cap > 0.0 and vmag > cap:
            k = cap / vmag
            vx *= k
            vy *= k
        frames = float(track.lost_count + 1)
        sx = vx * frames
        sy = vy * frames
        return (track.x1 + sx, track.y1 + sy, track.x2 + sx, track.y2 + sy)

    def _rescue_by_distance(
        self,
        dets: list[tuple[int, PoseDetection]],
        tracks: list[tuple[int, Track]],
    ) -> list[tuple[int, int]]:
        """Greedy nearest-first matching of IoU-orphaned high-conf dets to
        unmatched tracks via projected-center distance. Returns (det_idx,
        track_idx) pairs in the ORIGINAL index spaces."""
        candidates: list[tuple[float, int, int]] = []
        centers = []
        for ti, track in tracks:
            x1, y1, x2, y2 = self._projected_box(track)
            diag = ((x2 - x1) ** 2 + (y2 - y1) ** 2) ** 0.5
            centers.append((ti, (x1 + x2) / 2, (y1 + y2) / 2, diag))
        for di, det in dets:
            dcx, dcy = det.center_x, det.center_y
            ddiag = ((det.x2 - det.x1) ** 2 + (det.y2 - det.y1) ** 2) ** 0.5
            for ti, tcx, tcy, tdiag in centers:
                dist = ((dcx - tcx) ** 2 + (dcy - tcy) ** 2) ** 0.5
                gate = self.config.rescue_dist_factor * max(ddiag, tdiag, 1.0)
                if dist <= gate:
                    candidates.append((dist, di, ti))
        candidates.sort()
        out: list[tuple[int, int]] = []
        used_d: set[int] = set()
        used_t: set[int] = set()
        for dist, di, ti in candidates:
            if di in used_d or ti in used_t:
                continue
            out.append((di, ti))
            used_d.add(di)
            used_t.add(ti)
        return out

    def _absorb(self, track: Track, det: PoseDetection, stage: int) -> None:
        # Per-frame center velocity observation (spanning the dropout gap if
        # the track was lost) feeding the EMA used for motion projection.
        span = float(max(1, track.lost_count + 1)) if track.hits > 0 else 1.0
        new_cx = (det.x1 + det.x2) / 2.0
        new_cy = (det.y1 + det.y2) / 2.0
        vx_obs = (new_cx - track.center_x) / span
        vy_obs = (new_cy - track.center_y) / span
        if track.hits <= 1:
            track.vx_pf = vx_obs
            track.vy_pf = vy_obs
        else:
            track.vx_pf += 0.5 * (vx_obs - track.vx_pf)
            track.vy_pf += 0.5 * (vy_obs - track.vy_pf)

        # Low-confidence matches may refresh the box without replacing the last good keypoints.
        accept_head = stage == 1 or (
            det.keypoint_valid and det.head_confidence >= self.config.min_head_conf
        )
        self._update_detection(track, det, accept_head=accept_head)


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
