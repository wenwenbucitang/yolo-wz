"""Tests for app.pacing: the absolute-schedule FramePacer (deterministic via an
injected fake clock) and the opt-in timer_resolution context manager."""
from __future__ import annotations

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.pacing import FramePacer, timer_resolution  # noqa: E402


class _FakeClock:
    """A clock whose only advance is explicit `advance()` or `sleep()`."""

    def __init__(self) -> None:
        self.t = 0.0

    def time(self) -> float:
        return self.t

    def sleep(self, s: float) -> None:
        self.t += max(0.0, s)

    def advance(self, s: float) -> None:
        self.t += s


class TestFramePacer(unittest.TestCase):
    def test_first_wait_only_arms(self):
        fk = _FakeClock()
        p = FramePacer(0.010, clock=fk.time, sleep=fk.sleep)
        p.wait()
        self.assertAlmostEqual(fk.t, 0.0)          # no sleep on the first call
        self.assertAlmostEqual(p._next, 0.010)

    def test_sleeps_to_absolute_target_no_drift(self):
        fk = _FakeClock()
        p = FramePacer(0.010, clock=fk.time, sleep=fk.sleep)
        p.wait()                   # arm: next tick at 0.010
        fk.advance(0.003)          # 3 ms of work
        p.wait()                   # must sleep exactly to 0.010, not 0.003+0.010
        self.assertAlmostEqual(fk.t, 0.010)
        self.assertAlmostEqual(p._next, 0.020)
        fk.advance(0.004)          # 4 ms of work
        p.wait()
        self.assertAlmostEqual(fk.t, 0.020)        # phase-locked, no accumulated drift
        self.assertAlmostEqual(p._next, 0.030)

    def test_overrun_advances_exactly_one_period(self):
        fk = _FakeClock()
        p = FramePacer(0.010, clock=fk.time, sleep=fk.sleep)
        p.wait()                   # next at 0.010
        fk.advance(0.015)          # overran the tick by 5 ms
        p.wait()                   # no sleep; schedule advances by one period only
        self.assertAlmostEqual(fk.t, 0.015)
        self.assertAlmostEqual(p._next, 0.020)

    def test_long_stall_resyncs_instead_of_bursting(self):
        fk = _FakeClock()
        p = FramePacer(0.010, clock=fk.time, sleep=fk.sleep)
        p.wait()                   # next at 0.010
        fk.advance(0.050)          # a 50 ms stall (5 periods)
        p.wait()                   # resync to now+period rather than firing 5 catch-ups
        self.assertAlmostEqual(p._next, 0.060)

    def test_zero_period_never_sleeps(self):
        fk = _FakeClock()
        p = FramePacer(0.0, clock=fk.time, sleep=fk.sleep)
        for _ in range(5):
            p.wait()
        self.assertAlmostEqual(fk.t, 0.0)


class TestTimerResolution(unittest.TestCase):
    def test_noop_when_zero(self):
        with timer_resolution(0) as enabled:
            self.assertFalse(enabled)

    def test_off_windows_is_noop(self):
        # On this Mac host timeBeginPeriod must never engage and must not raise.
        with timer_resolution(1) as enabled:
            if sys.platform != "win32":
                self.assertFalse(enabled)


if __name__ == "__main__":
    unittest.main()
