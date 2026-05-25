from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

from .head_selector import HeadPoint


@dataclass(slots=True)
class KeypointFilterConfig:
    min_head_conf: float = 0.35
    # "Completeness" gate, decoupled from min_head_conf. head_selector now
    # reports confidence as the AVERAGE of valid head-keypoint scores
    # (sum_w / valid_count) so a single visible nose at 0.95 can pass the
    # confidence floor; this counter is what gates "must see at least N
    # head points at all". Default 1 = accept lone nose / lone ear; raise
    # to 2+ if a deployment wants multi-point confirmation. Was implicitly
    # ≈2 before the head_confidence口径改动 (sum_w/5 needed two ~0.9 points
    # to clear 0.35), which dropped a lot of valid single-nose frames into
    # keypoint_filter_rejected_count.
    min_visible_head_keypoints: int = 1
    # Jump gate is intentionally loose: this stack is optimised for
    # instant lock-on to fast-moving targets, so legitimate big jumps
    # (sudden appearance, large camera pan, very fast lateral motion)
    # MUST get through and not be misread as outliers — every rejected
    # frame is a frame the client coasts on a stale prediction instead
    # of snapping to the real head. ByteTrack already provides per-track
    # continuity, so the remaining job here is single-frame keypoint
    # noise on a stable track, which min_head_conf handles. Accept a
    # measurement when distance < max(max_jump_px, speed*dt).
    max_jump_px: float = 600.0
    max_jump_window_s: float = 0.1
    max_target_speed_px_per_s: float = 30000.0


class KeypointFilter:
    """Lightweight per-track outlier rejector for the head point.

    The Kalman estimator does the smoothing; this only rejects obviously
    bad samples (too low confidence, or an implausibly large jump in a
    short window) so they don't pollute the filter state. The intent is
    to keep the surface small — one rule per failure mode.
    """

    __slots__ = ("config", "_last_x", "_last_y", "_last_ts_s", "_jumps")

    def __init__(self, config: KeypointFilterConfig | None = None) -> None:
        self.config = config or KeypointFilterConfig()
        self._last_x: Optional[float] = None
        self._last_y: Optional[float] = None
        self._last_ts_s: Optional[float] = None
        self._jumps = 0

    def reset(self) -> None:
        self._last_x = None
        self._last_y = None
        self._last_ts_s = None

    @property
    def jump_count(self) -> int:
        return self._jumps

    def accept(self, head: HeadPoint, ts_s: float) -> bool:
        if not head.valid or head.confidence < self.config.min_head_conf:
            return False
        if head.valid_count < self.config.min_visible_head_keypoints:
            return False
        if self._last_x is not None and self._last_ts_s is not None:
            dt = ts_s - self._last_ts_s
            if 0.0 <= dt <= self.config.max_jump_window_s and self.config.max_jump_px > 0.0:
                dist = math.hypot(head.x - self._last_x, head.y - self._last_y)
                # max(): small dt → constant guard rejects single-frame jitter,
                # large dt → speed*dt admits legitimate fast pans / 30→60 FPS
                # transitions without poisoning the filter.
                allowed = max(
                    self.config.max_jump_px,
                    max(0.0, self.config.max_target_speed_px_per_s) * dt,
                )
                if dist > allowed:
                    self._jumps += 1
                    return False
        self._last_x = head.x
        self._last_y = head.y
        self._last_ts_s = ts_s
        return True
