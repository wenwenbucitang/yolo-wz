import json
import unittest
from unittest.mock import Mock, patch

from app.diagnostics import WINDOW, Diagnostics
from app.executor import DryRunExecutor
from app.local_pipeline import LocalPipelineTransport
from app.main import CLIENT_METRICS, ControlLoop, _capture_loop, _control_exec_loop
from app.session import Session, Settings
from server.common import MetricsRegistry
from server.protocol import ControlPacket, VideoPacket

T = 1_000_000_000


def frame(fid, ts=T):
    return VideoPacket(fid, ts, ts, ts, 1, 1, 0, 0, 1, 1, "raw", b"rgb")


def result(fid, x=0, y=0, *, track=1, kind="measured"):
    return ControlPacket(
        fid,
        T,
        T,
        T,
        T,
        T,
        T,
        kind != "lost",
        track,
        0,
        0,
        1,
        "lost" if kind == "lost" else "track",
        0,
        track_id=track,
        head_x=x,
        head_y=y,
        keypoint_valid=kind == "measured",
        prediction_valid=kind == "predicted",
    )


class DiagnosticTests(unittest.TestCase):
    def test_rolling_window_and_session_totals(self):
        d = Diagnostics()
        empty = d.snapshot()
        self.assertIsNone(empty["p50_ms"])
        self.assertIsNone(empty["head_step_p95_px"])
        self.assertEqual(empty["measured_ratio"], 0)
        for i in range(WINDOW + 1):
            d.decision(result(i), T + i * 1_000_000)
        data = d.snapshot()
        self.assertEqual(data["decisions"], WINDOW + 1)
        self.assertEqual(data["latency_samples"], WINDOW)
        self.assertEqual(data["p50_ms"], (WINDOW + 1) / 2)
        self.assertAlmostEqual(data["p95_ms"], 1 + 0.95 * (WINDOW - 1))
        self.assertEqual(data["head_step_p95_px"], 0)
        json.dumps(data, allow_nan=False)

    def test_only_consecutive_same_track_measurements_form_steps(self):
        d = Diagnostics()
        for item in (
            result(1),
            result(2, 3, 4),
            result(3, kind="predicted"),
            result(4, 40),
            result(6, 60),
            result(7, kind="lost"),
            result(8, 80, track=2),
        ):
            d.decision(item, T)
        d.break_series()
        d.decision(result(9, 100, track=3), T)
        data = d.snapshot()
        self.assertEqual(data["head_step_samples"], 1)
        self.assertEqual(data["head_step_p95_px"], 5)
        self.assertEqual(data["target_switches"], 1)
        self.assertEqual(data["measured_ratio"], 6 / 8)
        self.assertEqual(data["predicted_ratio"], 1 / 8)
        self.assertEqual(data["lost_ratio"], 1 / 8)

    def test_last_second_rates_freeze_on_stop(self):
        session = Session(Settings())
        d = session.diagnostics
        with patch("app.diagnostics.time.monotonic", return_value=3.0) as clock:
            d.capture()
            clock.return_value = 3.5
            d.capture()
            d.decision(result(1), T)
            clock.return_value = 4.0
            session.cancel()
            clock.return_value = 7.0
            data = d.snapshot()
        self.assertEqual(data["captured"], 2)
        self.assertEqual(data["capture_fps"], 1)
        self.assertEqual(data["decision_fps"], 1)

    def test_preview_is_opt_in_throttled_and_cleared(self):
        s = Session(Settings())
        s.publish_preview(frame(1), result(1), T)
        self.assertIsNone(s.preview)
        s.preview_enabled = True
        pair = frame(2), result(2)
        s.publish_preview(*pair, T)
        s.publish_preview(frame(3), result(3), T + 124_000_000)
        self.assertIs(s.preview[0], pair[0])
        self.assertIs(s.preview[1], pair[1])
        s.publish_preview(frame(4), result(4), T + 125_000_000)
        self.assertEqual(s.preview[0].frame_id, 4)
        s.preview_enabled = False
        self.assertIsNone(s.preview)
        s.preview_enabled = True
        s.publish_preview(frame(5), result(5), T * 2)
        self.assertIsNotNone(s.preview)
        s.pause(True)
        self.assertIsNone(s.preview)
        s.pause(False)
        s.publish_preview(frame(6), result(6), T * 3)
        self.assertIsNone(s.preview)

    def test_transport_drop_reasons_and_preview(self):
        s = Session(Settings())
        s.preview_enabled = True
        s.cutoff = 1
        pipeline = Mock()
        pipeline.run.side_effect = lambda p, _: result(p.frame_id)
        transport = LocalPipelineTransport(pipeline, session=s, max_frame_age_ms=50)
        self.addCleanup(transport.close)
        transport.send_video(frame(1))
        transport.send_video(frame(2))
        # Deliver two successful frames, one cutoff, one old input, and one
        # over-budget inference. No consumer reads the first two results.
        incoming = [frame(2), frame(3), frame(4, 1), frame(5, T // 2), frame(6), None]
        with (
            patch.object(transport._frame_slot, "get", side_effect=incoming),
            patch("app.local_pipeline.now_ns", side_effect=[T] * 6 + [T + 80_000_000]),
        ):
            transport._infer_loop()
        self.assertIsNone(s.error)
        self.assertEqual(s.preview[0].frame_id, 2)
        data = s.diagnostics.snapshot()
        self.assertEqual(data["input_overwrites"], 1)
        self.assertEqual(data["result_overwrites"], 1)
        self.assertEqual(data["stale_before"], 1)
        self.assertEqual(data["stale_after"], 1)
        self.assertEqual(data["stale"], 2)
        self.assertEqual(data["invalidated"], 1)

    def test_engine_excludes_empty_grabs_and_repeated_results(self):
        capture = Mock(last_grab_ms=0, last_encode_ms=0)
        s = Session(Settings())
        transport = Mock(last_control_ts_ns=T)
        metrics = MetricsRegistry(CLIENT_METRICS)
        capture.capture.side_effect = [None, frame(1), frame(2)]
        with (
            patch.object(s, "wait_ready", side_effect=[True, True, True, False]),
            patch("app.main.FramePacer"),
        ):
            _capture_loop(s, transport, capture, metrics, 0, print)
        self.assertEqual(s.diagnostics.snapshot()["captured"], 2)
        transport.get_control.side_effect = [result(1), result(2, kind="lost"), result(1)]
        loop = ControlLoop(
            DryRunExecutor(), metrics, max_control_age_ms=120, watchdog_ms=100, log=lambda _: None
        )
        with (
            patch.object(s, "wait_ready", side_effect=[True, True, True, False]),
            patch("app.main.now_ns", return_value=T + 15_000_000),
        ):
            _control_exec_loop(loop, transport, s)
        self.assertIsNone(s.error)
        self.assertEqual(s.latest[0].frame_id, 2)
        data = s.diagnostics.snapshot()
        self.assertEqual(data["decisions"], 2)
        self.assertEqual(data["p95_ms"], 15)
        self.assertEqual(data["lost_ratio"], 0.5)
