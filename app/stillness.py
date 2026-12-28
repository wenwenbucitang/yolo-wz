"""Three-second, operator-initiated head stability measurement.

The caller holds the diagnostics lock. RMS is the population RMS distance
from the measured centroid, in ROI pixels. Real target motion contributes too.
"""

import math
import time

from server.protocol import ControlPacket, now_ns

DURATION_S = 3.0
MIN_SAMPLES = 10


class Stillness:
    def __init__(self):
        self._state = "idle"
        self._reason = ""
        self._samples = self._total = 0
        self._deadline = 0.0
        self._rms = None

    def start(self):
        self._state = "running"
        self._reason = ""
        self._samples = self._total = 0
        self._rms = None
        self._track = None
        self._mean_x = self._mean_y = self._m2 = 0.0
        # Capture timestamps use the wall clock. Use only the monotonic clock
        # to bound the measurement, including when no decisions arrive.
        self._last_capture_ns = now_ns()
        self._deadline = time.monotonic() + DURATION_S

    def _invalidate(self, reason):
        self._state = "invalid"
        self._reason = reason

    def _expire(self, now):
        if self._state == "running" and now >= self._deadline:
            if self._samples < MIN_SAMPLES:
                self._invalidate(f"有效样本不足 {MIN_SAMPLES} 帧")
            else:
                self._state = "done"
                self._rms = math.sqrt(max(0.0, self._m2) / self._samples)

    def observe(self, control: ControlPacket):
        if self._state != "running":
            return
        self._expire(time.monotonic())
        if self._state != "running":
            return
        # Ignore in-flight frames captured before the click, duplicates and
        # out-of-order results. Predictions and losses count towards coverage.
        if not self._last_capture_ns < control.timestamp_capture_ns <= now_ns():
            return
        self._last_capture_ns = control.timestamp_capture_ns
        self._total += 1
        if not control.valid or control.mode != "track" or control.track_id < 0:
            return
        if self._track is not None and control.track_id != self._track:
            self._invalidate("跟踪目标已切换")
            return
        if not control.keypoint_valid or control.prediction_valid:
            return
        x, y = control.head_x, control.head_y
        if not math.isfinite(x) or not math.isfinite(y):
            return
        self._track = control.track_id
        # Vector Welford update. Only a centroid and sum of squared distances
        # are retained, independently of the frame rate.
        self._samples += 1
        dx, dy = x - self._mean_x, y - self._mean_y
        self._mean_x += dx / self._samples
        self._mean_y += dy / self._samples
        self._m2 += dx * (x - self._mean_x) + dy * (y - self._mean_y)
        if not math.isfinite(self._m2):
            self._invalidate("头点坐标异常")

    def cancel(self):
        self._expire(time.monotonic())
        if self._state == "running":
            self._invalidate("测量已取消")

    def snapshot(self):
        now = time.monotonic()
        self._expire(now)
        return dict(
            state=self._state,
            remaining_s=self._deadline - now if self._state == "running" else 0.0,
            samples=self._samples,
            total=self._total,
            rms_px=self._rms,
            reason=self._reason,
        )
