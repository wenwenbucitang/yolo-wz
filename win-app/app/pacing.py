"""Frame pacing + (optional) OS timer-resolution control.

Two independent pieces:

* `FramePacer` — paces a loop to a fixed period against an ABSOLUTE schedule, so
  per-frame scheduling error doesn't accumulate into drift and an occasional
  slow frame is corrected rather than compounded. This is the durable pacing
  fix and is always worth using.

* `timer_resolution` — opt-in wrapper around the WinMM `timeBeginPeriod` /
  `timeEndPeriod` global timer tick. NOTE: Python 3.11+ already implements
  `time.sleep` on Windows with a high-resolution waitable timer
  (`CREATE_WAITABLE_TIMER_HIGH_RESOLUTION`), so sub-millisecond sleeps are
  accurate WITHOUT touching the global tick. `timeBeginPeriod` raises the system
  tick process-wide (a power cost; Microsoft says call it as infrequently as
  possible), so it is OFF by default and only useful as a defensive knob for odd
  VMs / old Windows. Both the clock and sleep are injectable so the pacer is
  unit-testable without real time.
"""
from __future__ import annotations

import contextlib
import sys
import time
from typing import Callable, Iterator


class FramePacer:
    """Pace a loop to `period_s` using a fixed (absolute) schedule.

    Call `wait()` once per iteration. The first call only arms the schedule and
    returns immediately; each later call sleeps until the next scheduled tick.
    If a frame runs long enough to fall more than one period behind, the
    schedule resyncs to "now" instead of firing a burst of catch-up iterations.

    `spin_margin_s` busy-waits the final stretch for sub-`time.sleep`-resolution
    precision; it defaults to 0 (pure sleep) because on Python 3.11+ Windows
    sleeps are already ~1 ms accurate and the capture period (16.6 ms @ 60 fps)
    does not need tighter pacing — don't pay the CPU without evidence.
    """

    __slots__ = ("period", "spin", "_clock", "_sleep", "_next")

    def __init__(
        self,
        period_s: float,
        *,
        spin_margin_s: float = 0.0,
        clock: Callable[[], float] = time.perf_counter,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.period = max(0.0, period_s)
        self.spin = max(0.0, spin_margin_s)
        self._clock = clock
        self._sleep = sleep
        self._next: float | None = None

    def reset(self) -> None:
        """Forget the schedule; the next `wait()` re-arms from "now"."""
        self._next = None

    def wait(self) -> None:
        now = self._clock()
        if self._next is None or self.period <= 0.0:
            # First call (or no pacing): arm the schedule, don't sleep.
            self._next = now + self.period
            return

        target = self._next
        while True:
            remaining = target - self._clock()
            if remaining <= 0.0:
                break
            if remaining > self.spin:
                self._sleep(remaining - self.spin)
            # else: busy-spin the final `spin` seconds (re-check the clock).

        # Advance the schedule by exactly one period so ticks stay phase-locked.
        self._next += self.period
        # If we fell more than a whole period behind (a long stall), resync to
        # now rather than replaying missed ticks back-to-back.
        if self._clock() - self._next > self.period:
            self._next = self._clock() + self.period


@contextlib.contextmanager
def timer_resolution(ms: int) -> Iterator[bool]:
    """Request a finer global timer tick for the duration of the block.

    No-op (yields False) when `ms <= 0`, off Windows, or if the call fails.
    Yields True only when `timeBeginPeriod` succeeded — in which case the
    matching `timeEndPeriod` runs on exit. See the module docstring: usually
    unnecessary on Python 3.11+, kept as an opt-in.
    """
    if not ms or ms <= 0 or sys.platform != "win32":
        yield False
        return

    winmm = None
    enabled = False
    try:
        import ctypes

        winmm = ctypes.WinDLL("winmm")
        # TIMERR_NOERROR == 0
        enabled = winmm.timeBeginPeriod(int(ms)) == 0
        if not enabled:
            print(f"[pacing] timeBeginPeriod({ms}) was rejected by the OS")
    except Exception as exc:  # missing winmm, etc. — degrade silently
        print(f"[pacing] timeBeginPeriod({ms}) unavailable ({exc})")
        enabled = False

    try:
        yield enabled
    finally:
        if enabled and winmm is not None:
            try:
                winmm.timeEndPeriod(int(ms))
            except Exception:
                pass
