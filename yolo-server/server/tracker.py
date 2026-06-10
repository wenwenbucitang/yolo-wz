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
    # Bbox-center velocity in px/FRAME (EMA over recent matches). Used by
    # ByteTracker's motion-compensated association: the track's box is
    # projected along this velocity before IoU so a fast lateral target
    # whose new detection no longer overlaps its LAST box still matches its
    # PROJECTED box. Without this, an 80 px-wide person breaks the IoU≥0.3
    # floor at ≈2600 px/s @60FPS (half that @30FPS) → track-id switch →
    # Kalman/PID reset → the exact "fast target shakes the lock off"
    # failure this stack must never have.
    vx_pf: float = 0.0
    vy_pf: float = 0.0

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

    # ── fast-target association (ByteTracker only) ───────────────────────
    # motion_assoc: project each track's bbox along its px/frame velocity
    # (× frames since last match) before computing IoU, and run a center-
    # distance RESCUE pass for high-conf detections that still failed IoU.
    # Together these keep the SAME track_id on targets fast enough to leave
    # their previous bbox entirely between frames — the first commandment of
    # this stack: never lose the lock because the target moved fast.
    motion_assoc: bool = True
    # Cap on the PER-FRAME velocity used for projection (px/frame; 160 ≈
    # 9600 px/s @60FPS). One corrupted velocity sample can't teleport the
    # search box; the projection itself still spans the full dropout gap so
    # fast movers are re-acquired where they actually are.
    motion_proj_max_px: float = 160.0
    # Rescue gate: unmatched high-conf det matches an unmatched track when
    # the det center is within rescue_dist_factor × max(box diagonals) of
    # the track's PROJECTED center. 1.0 ≈ "within one body length".
    rescue_dist_factor: float = 1.0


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
    return _iou_box((a.x1, a.y1, a.x2, a.y2), (b.x1, b.y1, b.x2, b.y2))


def _iou_box(
    a: tuple[float, float, float, float],
    b: tuple[float, float, float, float],
) -> float:
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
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

        # Stage 1: high-conf dets ↔ all tracks (IoU on motion-PROJECTED boxes
        # when motion_assoc is on — see _projected_box).
        m1, un_det1, un_tr1 = self._associate(high_dets, track_list)
        for di, ti in m1:
            self._absorb(track_list[ti], high_dets[di], stage=1)
        matched_track_ids: set[int] = {track_list[ti].track_id for _, ti in m1}
        matched_high_dets: set[int] = {di for di, _ in m1}

        # Stage 1.5 — center-distance RESCUE for fast targets. A target fast
        # enough to leave its previous bbox entirely (zero IoU even after
        # projection error) would otherwise age its old track AND spawn a new
        # id — a track switch that resets Kalman/PID downstream and visibly
        # drops the lock mid-flick. High-conf dets that failed IoU get one
        # more chance against unmatched tracks by projected-center distance,
        # gated to ~one body length so crossing strangers don't swap ids.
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

        boxes = [self._projected_box(t) for t in tracks]
        iou_matrix = [
            [_iou_box((det.x1, det.y1, det.x2, det.y2), box) for box in boxes]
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

    def _projected_box(self, track: Track) -> tuple[float, float, float, float]:
        """Track bbox shifted along its px/frame velocity to where the target
        plausibly IS this frame. Projection spans (lost_count + 1) frames so a
        track that dropped frames mid-flight searches proportionally further
        along its heading — re-acquiring a fast mover after a blur burst NEEDS
        the full v×gap displacement (capping the total would strand the search
        box behind the target). What IS capped is the per-frame velocity
        magnitude (motion_proj_max_px, i.e. px/frame ≈ 9600 px/s @60FPS at the
        default 160): one corrupted velocity sample cannot teleport the box. A
        long-lost track with a stale heading projects into empty space and
        simply matches nothing — harmless, and the buffer evicts it."""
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
        for di, det in dets:
            dcx = (det.x1 + det.x2) / 2.0
            dcy = (det.y1 + det.y2) / 2.0
            ddiag = ((det.x2 - det.x1) ** 2 + (det.y2 - det.y1) ** 2) ** 0.5
            for ti, track in tracks:
                px1, py1, px2, py2 = self._projected_box(track)
                tcx = (px1 + px2) / 2.0
                tcy = (py1 + py2) / 2.0
                tdiag = ((px2 - px1) ** 2 + (py2 - py1) ** 2) ** 0.5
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
