"""Tests for the decoupled control/execute path.

ControlLoop.tick is the exact body of one Thread-B iteration, so testing it with
scripted inputs reproduces the live decisions (apply-once dedup, staleness/mode
stops, hotkey gating, silence watchdog) without real threads. One threaded smoke
test then exercises _control_exec_loop end-to-end to catch the shutdown/deadlock
class of bug — the part unit tests can't reach.
"""
from __future__ import annotations

import os
import sys
import threading
import time
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.common import MetricsRegistry  # noqa: E402
from app.main import CLIENT_METRICS, ControlLoop, _control_exec_loop  # noqa: E402
from app.protocol import ControlPacket  # noqa: E402

_NOW = 1_000_000_000_000  # fixed reference "now" in ns


def _control(frame_id, *, now=_NOW, mode="track", valid=True, keypoint_valid=True, age_ms=0.0):
    return ControlPacket(
        frame_id=frame_id,
        timestamp_capture_ns=now - int(age_ms * 1_000_000),
        timestamp_server_recv_ns=0,
        timestamp_infer_end_ns=0,
        timestamp_track_end_ns=0,
        timestamp_control_end_ns=0,
        timestamp_server_send_ns=0,
        valid=valid,
        target_id=0,
        dx=0.0,
        dy=0.0,
        confidence=1.0,
        mode=mode,
        latency_estimate_ms=0.0,
        keypoint_valid=keypoint_valid,
        head_x=10.0,
        head_y=10.0,
    )


class _FakeExecutor:
    def __init__(self):
        self.applied = []
        self.stops = 0
        self.ctx = None

    def set_aim_context(self, ctx):
        self.ctx = ctx

    def apply(self, control):
        self.applied.append(control.frame_id)

    def stop(self):
        self.stops += 1


def _loop(executor, *, max_age=120.0, watchdog=100.0, hotkey_logging=False):
    return ControlLoop(
        executor,
        MetricsRegistry(CLIENT_METRICS),
        max_control_age_ms=max_age,
        watchdog_ms=watchdog,
        log=lambda s: None,
        hotkey_logging=hotkey_logging,
    )


class TestControlLoopTick(unittest.TestCase):
    def test_applies_fresh_track(self):
        ex = _FakeExecutor()
        loop = _loop(ex)
        loop.tick(_control(1), hotkey_held=True, now_ns_value=_NOW, last_control_ts_ns=0)
        self.assertEqual(ex.applied, [1])
        self.assertTrue(loop.output_active)
        self.assertEqual(loop.last_applied_frame, 1)

    def test_dedup_ignores_replayed_and_reordered(self):
        ex = _FakeExecutor()
        loop = _loop(ex)
        loop.tick(_control(5), hotkey_held=True, now_ns_value=_NOW, last_control_ts_ns=0)
        loop.tick(_control(5), hotkey_held=True, now_ns_value=_NOW, last_control_ts_ns=0)  # replay
        loop.tick(_control(3), hotkey_held=True, now_ns_value=_NOW, last_control_ts_ns=0)  # reorder
        self.assertEqual(ex.applied, [5])  # applied exactly once

    def test_stale_packet_stops(self):
        ex = _FakeExecutor()
        loop = _loop(ex, max_age=120.0)
        loop.tick(_control(1), hotkey_held=True, now_ns_value=_NOW, last_control_ts_ns=0)
        self.assertTrue(loop.output_active)
        # Next frame is 200 ms old -> past max_age -> stop, not apply.
        loop.tick(_control(2, age_ms=200.0), hotkey_held=True, now_ns_value=_NOW, last_control_ts_ns=0)
        self.assertEqual(ex.applied, [1])
        self.assertGreaterEqual(ex.stops, 1)
        self.assertFalse(loop.output_active)

    def test_mode_stop_stops(self):
        ex = _FakeExecutor()
        loop = _loop(ex)
        loop.tick(_control(1), hotkey_held=True, now_ns_value=_NOW, last_control_ts_ns=0)
        loop.tick(_control(2, mode="stop"), hotkey_held=True, now_ns_value=_NOW, last_control_ts_ns=0)
        self.assertEqual(ex.applied, [1])
        self.assertGreaterEqual(ex.stops, 1)

    def test_hotkey_not_held_does_not_apply(self):
        ex = _FakeExecutor()
        loop = _loop(ex)
        loop.tick(_control(1), hotkey_held=False, now_ns_value=_NOW, last_control_ts_ns=0)
        self.assertEqual(ex.applied, [])
        self.assertEqual(ex.stops, 0)  # no edge, no stop

    def test_hotkey_release_resets_executor(self):
        ex = _FakeExecutor()
        loop = _loop(ex)
        loop.tick(_control(1), hotkey_held=True, now_ns_value=_NOW, last_control_ts_ns=0)
        self.assertTrue(loop.output_active)
        loop.tick(None, hotkey_held=False, now_ns_value=_NOW, last_control_ts_ns=0)  # release edge
        self.assertGreaterEqual(ex.stops, 1)
        self.assertFalse(loop.output_active)

    def test_watchdog_stops_on_silence(self):
        ex = _FakeExecutor()
        loop = _loop(ex, watchdog=100.0)
        loop.tick(_control(1), hotkey_held=True, now_ns_value=_NOW, last_control_ts_ns=0)
        self.assertTrue(loop.output_active)
        # No control, last packet seen 250 ms ago -> watchdog fires.
        last_ts = _NOW - 250 * 1_000_000
        loop.tick(None, hotkey_held=True, now_ns_value=_NOW, last_control_ts_ns=last_ts)
        self.assertGreaterEqual(ex.stops, 1)
        self.assertFalse(loop.output_active)

    def test_no_watchdog_before_first_packet(self):
        ex = _FakeExecutor()
        loop = _loop(ex)
        loop.tick(None, hotkey_held=True, now_ns_value=_NOW, last_control_ts_ns=0)
        self.assertEqual(ex.stops, 0)  # last_ts == 0 -> nothing seen yet


class _FakeTransport:
    """Hands out scripted control packets, then None (timeout) forever."""

    def __init__(self, packets):
        self._q = list(packets)
        self.last_control_ts_ns = 0
        self._lock = threading.Lock()

    def get_control(self, timeout):
        with self._lock:
            if self._q:
                p = self._q.pop(0)
                if p is not None:
                    self.last_control_ts_ns = time.time_ns()
                return p
        time.sleep(min(timeout, 0.002))  # emulate the blocking wait when idle
        return None


class TestControlExecThread(unittest.TestCase):
    def test_thread_applies_then_joins_cleanly(self):
        ex = _FakeExecutor()
        # Huge age/watchdog bounds so the single packet always applies.
        loop = _loop(ex, max_age=1e9, watchdog=1e9)
        transport = _FakeTransport([_control(1, now=time.time_ns())])
        stop = threading.Event()
        t = threading.Thread(
            target=_control_exec_loop,
            args=(loop, transport, stop, None, 0.002),  # hotkey_vk=None -> always held
            name="control-exec-test",
            daemon=True,
        )
        t.start()

        deadline = time.time() + 2.0
        while not ex.applied and time.time() < deadline:
            time.sleep(0.005)

        stop.set()
        t.join(timeout=2.0)
        self.assertFalse(t.is_alive(), "control-exec thread did not exit on stop_event")
        self.assertEqual(ex.applied, [1])


if __name__ == "__main__":
    unittest.main()
