from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

# COCO 17-keypoint head indices: 0 nose, 1 left_eye, 2 right_eye, 3 left_ear, 4 right_ear.
COCO_HEAD_KEYPOINTS: tuple[int, ...] = (0, 1, 2, 3, 4)


@dataclass(slots=True)
class HeadPoint:
    x: float
    y: float
    confidence: float  # mean confidence over visible points
    valid_count: int
    valid: bool


def select_head(
    keypoints_xy: Sequence[Sequence[float]],
    keypoints_conf: Sequence[float],
    head_indices: Sequence[int] = COCO_HEAD_KEYPOINTS,
    min_keypoint_conf: float = 0.35,
) -> HeadPoint | None:
    """Confidence-weighted center of the head keypoints.

    Returns None when none of the configured head keypoints pass
    `min_keypoint_conf`. The reported `confidence` is the AVERAGE of the
    per-keypoint confidences that passed `min_keypoint_conf` (i.e.
    `sum_w / valid_count`, not `sum_w / len(head_indices)`). With this
    contract, a single visible nose @ 0.95 yields head_confidence ≈ 0.95
    instead of 0.19 — eyes/ears being absent should not be read as
    "low-quality head"; the per-keypoint floor already guarantees each
    counted point is itself reliable. "How many head keypoints are
    visible" is a separate signal, surfaced via `valid_count` and
    enforced by `KeypointFilter.min_visible_head_keypoints`.
    """
    if not head_indices:
        return None

    sum_w = 0.0
    sx = 0.0
    sy = 0.0
    valid_count = 0
    n_kpts = min(len(keypoints_xy), len(keypoints_conf))

    for idx in head_indices:
        if idx < 0 or idx >= n_kpts:
            continue
        c = float(keypoints_conf[idx])
        if not min_keypoint_conf <= c <= 1.0:
            continue
        pt = keypoints_xy[idx]
        if len(pt) < 2:
            continue
        x = float(pt[0])
        y = float(pt[1])
        if not (math.isfinite(x) and math.isfinite(y)):
            continue
        sx += x * c
        sy += y * c
        sum_w += c
        valid_count += 1

    if valid_count == 0 or sum_w <= 0.0:
        return HeadPoint(0.0, 0.0, 0.0, 0, False)
    return HeadPoint(
        x=sx / sum_w,
        y=sy / sum_w,
        confidence=sum_w / float(valid_count),
        valid_count=valid_count,
        valid=True,
    )


@dataclass(slots=True)
class KeypointFilterConfig:
    min_head_conf: float = 0.35
    # Minimum count is independent of the average confidence.
    min_visible_head_keypoints: int = 1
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

    __slots__ = ("config", "_last_x", "_last_y", "_last_ts_s")

    def __init__(self, config: KeypointFilterConfig | None = None) -> None:
        self.config = config or KeypointFilterConfig()
        self._last_x: float | None = None
        self._last_y: float | None = None
        self._last_ts_s: float | None = None

    def reset(self) -> None:
        self._last_x = None
        self._last_y = None
        self._last_ts_s = None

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
                    return False
        self._last_x = head.x
        self._last_y = head.y
        self._last_ts_s = ts_s
        return True
