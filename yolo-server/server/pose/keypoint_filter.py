from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

from .head_selector import HeadPoint


@dataclass(slots=True)
class KeypointFilterConfig:
    min_head_conf: float = 0.35
    # Reject a new head measurement if it jumped more than `max_jump_px`
    # from the last accepted one within `max_jump_window_s`. Pure outlier
    # rejection — Kalman still handles smoothing. 0/inf disables.
    max_jump_px: float = 200.0
    max_jump_window_s: float = 0.1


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
        if self._last_x is not None and self._last_ts_s is not None:
            dt = ts_s - self._last_ts_s
            if 0.0 <= dt <= self.config.max_jump_window_s and self.config.max_jump_px > 0.0:
                dist = math.hypot(head.x - self._last_x, head.y - self._last_y)
                if dist > self.config.max_jump_px:
                    self._jumps += 1
                    return False
        self._last_x = head.x
        self._last_y = head.y
        self._last_ts_s = ts_s
        return True
