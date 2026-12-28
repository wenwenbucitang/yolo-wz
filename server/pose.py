from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

# COCO 17-keypoint head indices: 0 nose, 1 left_eye, 2 right_eye, 3 left_ear, 4 right_ear.
COCO_HEAD_KEYPOINTS: tuple[int, ...] = (0, 1, 2, 3, 4)
# (COCO index, x, y, confidence) for exactly the points used by select_head.
HeadLandmarks = tuple[tuple[int, float, float, float], ...]


@dataclass(slots=True)
class HeadPoint:
    x: float
    y: float
    confidence: float  # mean confidence over visible points
    valid_count: int
    valid: bool
    landmarks: HeadLandmarks = ()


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
    landmarks = []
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
        landmarks.append((idx, x, y, c))

    valid_count = len(landmarks)
    if valid_count == 0 or sum_w <= 0.0:
        return HeadPoint(0.0, 0.0, 0.0, 0, False)
    return HeadPoint(
        x=sx / sum_w,
        y=sy / sum_w,
        confidence=sum_w / float(valid_count),
        valid_count=valid_count,
        valid=True,
        landmarks=tuple(landmarks),
    )


@dataclass(slots=True)
class KeypointFilterConfig:
    min_head_conf: float = 0.35
    # Minimum count is independent of the average confidence.
    min_visible_head_keypoints: int = 1
    max_jump_px: float = 600.0
    max_jump_window_s: float = 0.1
    max_target_speed_px_per_s: float = 30000.0
    visibility_memory_s: float = 0.20


class KeypointFilter:
    """Reject outliers and align short-lived subsets of a track's head landmarks."""

    __slots__ = ("config", "_last_x", "_last_y", "_last_ts_s", "_reference", "_box")

    def __init__(self, config: KeypointFilterConfig | None = None) -> None:
        self.config = config or KeypointFilterConfig()
        self._last_x: float | None = None
        self._last_y: float | None = None
        self._last_ts_s: float | None = None
        self._reference: tuple[float, dict[int, tuple[float, float]]] | None = None
        self._box = None

    def reset(self) -> None:
        self._last_x = None
        self._last_y = None
        self._last_ts_s = None
        self._reference = None
        self._box = None

    def measure(self, head: HeadPoint, ts_s: float, box=None) -> HeadPoint | None:
        """Correct a change of visible landmarks without averaging positions over time.

        A lone ear can have excellent confidence but lies off center. Subtract
        its offset from a recent richer view. Use current weights for subsets,
        so translating all points by d moves the result by exactly d.
        """
        window = self.config.visibility_memory_s
        points = head.landmarks
        subset = False
        if self._reference is not None and points and window > 0:
            stamp, offsets = self._reference
            age = ts_s - stamp
            if 0 < age < window and len(points) < len(offsets) and all(i in offsets for i, *_ in points):
                # Fade over the second half. Partial views never refresh the clock.
                weight = min(1.0, 2.0 * (1.0 - age / window))
                sx = sy = total = 0.0
                for i, _, _, confidence in points:
                    ox, oy = offsets[i]
                    sx += confidence * ox
                    sy += confidence * oy
                    total += confidence
                if total > 0:
                    head = HeadPoint(
                        head.x - weight * sx / total,
                        head.y - weight * sy / total,
                        head.confidence,
                        head.valid_count,
                        head.valid,
                        points,
                    )
                    subset = True

        # A lone head spike on an otherwise stationary box can still pull
        # the cursor even when Kalman rejects it: the executor also uses the
        # measurement. Wait for one confirmation only in this specific case.
        if box is not None and self._box is not None and self._last_ts_s is not None:
            dt = ts_s - self._last_ts_s
            old_box, old_count = self._box
            if 0 < dt <= 0.08 and head.valid_count == old_count:
                dx = head.x - self._last_x
                dy = head.y - self._last_y
                jump = max(12.0, (box[2] - box[0]) * 0.16)
                if dx * dx + dy * dy > jump * jump and all(
                    abs(a - b) <= 3.0 for a, b in zip(old_box, box)
                ):
                    self._box = None
                    return None
        if not self.accept(head, ts_s):
            return None
        self._box = (box, head.valid_count) if box is not None else None
        if subset:
            return head
        self._reference = None
        if window > 0 and len(points) >= 2:
            self._reference = (ts_s, {i: (x - head.x, y - head.y) for i, x, y, _ in points})
        return head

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
