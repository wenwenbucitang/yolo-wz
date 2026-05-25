from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

# COCO 17-keypoint head indices: 0 nose, 1 left_eye, 2 right_eye, 3 left_ear, 4 right_ear.
COCO_HEAD_KEYPOINTS: tuple[int, ...] = (0, 1, 2, 3, 4)


@dataclass(slots=True)
class HeadPoint:
    x: float
    y: float
    confidence: float  # sum-of-valid-conf / len(head_indices)
    valid_count: int
    valid: bool


def select_head(
    keypoints_xy: Sequence[Sequence[float]],
    keypoints_conf: Sequence[float],
    head_indices: Sequence[int] = COCO_HEAD_KEYPOINTS,
    min_keypoint_conf: float = 0.35,
) -> Optional[HeadPoint]:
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
        if c < min_keypoint_conf:
            continue
        pt = keypoints_xy[idx]
        if len(pt) < 2:
            continue
        x = float(pt[0])
        y = float(pt[1])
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
