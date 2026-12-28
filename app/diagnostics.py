"""Bounded, session-local telemetry. Snapshots contain no pixels or coordinates."""

from __future__ import annotations

import math
import time
from collections import deque
from threading import Lock

from server.protocol import ControlPacket

from .stillness import Stillness

WINDOW = 512


def _percentile(ordered, q):
    """Linear interpolation, matching the replay tools for small samples too."""
    if not ordered:
        return None
    pos = (len(ordered) - 1) * q
    i = int(pos)
    return ordered[i] + (pos - i) * (ordered[math.ceil(pos)] - ordered[i])


class Diagnostics:
    """Session totals, last-second rates and rolling percentiles.

    Decisions include lost and prediction-only results. A step requires the
    same track and two adjacent measured frames. It includes real movement.
    """

    def __init__(self):
        self._lock = Lock()
        self._captures = deque(maxlen=WINDOW)
        self._decisions = deque(maxlen=WINDOW)
        self._latency = deque(maxlen=WINDOW)
        self._steps = deque(maxlen=WINDOW)
        self._totals = dict(
            captured=0,
            decisions=0,
            measured=0,
            predicted=0,
            lost=0,
            target_switches=0,
            input_overwrites=0,
            result_overwrites=0,
            stale_before=0,
            stale_after=0,
            invalidated=0,
            replay_skipped=0,
        )
        self._track_id = None
        self._previous = None
        self._finished = None
        self._still = Stillness()

    def measure_stillness(self):
        with self._lock:
            if self._finished is None:
                self._still.start()

    def capture(self):
        with self._lock:
            self._captures.append(time.monotonic())
            self._totals["captured"] += 1

    def drop(self, reason):
        with self._lock:
            self._totals[reason] += 1

    def decision(self, result: ControlPacket, end_ns: int):
        with self._lock:
            self._still.observe(result)
            self._decisions.append(time.monotonic())
            self._totals["decisions"] += 1
            if 0 < result.timestamp_capture_ns <= end_ns:
                self._latency.append((end_ns - result.timestamp_capture_ns) / 1e6)
            track = result.valid and result.mode == "track"
            previous, self._previous = self._previous, None
            if (
                track
                and result.keypoint_valid
                and all(map(math.isfinite, (result.head_x, result.head_y)))
            ):
                self._totals["measured"] += 1
                if result.track_id < 0:
                    return
                if self._track_id is not None and self._track_id != result.track_id:
                    self._totals["target_switches"] += 1
                elif previous and previous[0] + 1 == result.frame_id:
                    step = math.hypot(result.head_x - previous[1], result.head_y - previous[2])
                    if math.isfinite(step):
                        self._steps.append(step)
                self._track_id = result.track_id
                self._previous = result.frame_id, result.head_x, result.head_y
            elif track and result.prediction_valid:
                self._totals["predicted"] += 1
            else:
                self._totals["lost"] += 1

    def break_series(self):
        """A tracking reset by the operator does not count as a target switch."""
        with self._lock:
            self._still.cancel()
            self._track_id = self._previous = None
            self._captures.clear()
            self._decisions.clear()

    def finish(self):
        with self._lock:
            self._still.cancel()
            if self._finished is None:
                self._finished = time.monotonic()

    def snapshot(self):
        with self._lock:
            now = time.monotonic() if self._finished is None else self._finished
            totals = self._totals.copy()
            totals["stillness"] = self._still.snapshot()
            for samples, name in ((self._captures, "capture_fps"), (self._decisions, "decision_fps")):
                while samples and samples[0] <= now - 1.0:
                    samples.popleft()
                totals[name] = len(samples)
            latency, steps = list(self._latency), list(self._steps)
        # Keep sorting and formatting out of the capture and inference paths.
        latency.sort()
        steps.sort()
        n = totals["decisions"] or 1
        return dict(
            **totals,
            measured_ratio=totals["measured"] / n,
            predicted_ratio=totals["predicted"] / n,
            lost_ratio=totals["lost"] / n,
            stale=totals["stale_before"] + totals["stale_after"],
            latency_samples=len(latency),
            p50_ms=_percentile(latency, 0.50),
            p95_ms=_percentile(latency, 0.95),
            head_step_samples=len(steps),
            head_step_p95_px=_percentile(steps, 0.95),
        )
