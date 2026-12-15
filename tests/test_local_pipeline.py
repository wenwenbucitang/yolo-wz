"""In-process handoff and fail-closed startup with an explicit synthetic test fixture."""

from __future__ import annotations

import os
import tempfile
import time
import unittest

from server.protocol import VideoPacket, now_ns

SERVER_YAML_NULL_MODEL = """
service:
  protocol: udp
  max_frame_age_ms: 150.0
  metrics_interval_s: 0
model:
  model_path: null
  engine_path: null
tracker:
  type: bytetrack
pose:
  lost_after_frames: 30
"""


def _write_temp_yaml(content: str) -> str:
    fd, path = tempfile.mkstemp(suffix=".yaml", prefix="server_test_")
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(content)
    return path


def _video_packet(frame_id: int, capture_ns: int | None = None) -> VideoPacket:
    ts = capture_ns if capture_ns is not None else now_ns()
    return VideoPacket(
        frame_id=frame_id,
        timestamp_capture_ns=ts,
        timestamp_encode_ns=ts,
        timestamp_client_send_ns=ts,
        width=640,
        height=640,
        roi_x=0,
        roi_y=0,
        roi_w=640,
        roi_h=640,
        codec="jpeg",
        payload=b"",  # NullDetector never decodes the payload
    )


class LocalTransportTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from app.local_pipeline import LocalPipelineTransport
        from server.main import build_pipeline, effective_args_from_config

        cls.config_path = _write_temp_yaml(SERVER_YAML_NULL_MODEL)
        args = effective_args_from_config(cls.config_path)
        args.synthetic = True
        cls.transport = LocalPipelineTransport(
            build_pipeline(args),
            max_frame_age_ms=args.max_frame_age_ms,
            metrics_interval_s=args.metrics_interval_s,
        )
        cls.transport.start()

    @classmethod
    def tearDownClass(cls):
        cls.transport.close()
        os.unlink(cls.config_path)

    def _await_control(self, timeout_s: float = 2.0):
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            control = self.transport.get_control(timeout=0.05)
            if control is not None:
                return control
        self.fail("no control packet within timeout")

    def test_round_trip_contract(self):
        self.transport.send_video(_video_packet(1))
        control = self._await_control()
        self.assertEqual(control.frame_id, 1)
        self.assertIn(control.mode, ("track", "lost"))
        # Single machine clock ⇒ recv/send stamps are sane and ordered.
        self.assertGreater(control.timestamp_server_recv_ns, 0)
        self.assertGreaterEqual(control.timestamp_server_send_ns, control.timestamp_server_recv_ns)
        # Field contract ControlLoop/_why_stop/_record_rtt and the executor
        # depend on (duck-typed against server.protocol.ControlPacket).
        for field in (
            "valid",
            "dx",
            "dy",
            "confidence",
            "latency_estimate_ms",
            "head_x",
            "head_y",
            "keypoint_valid",
            "prediction_valid",
            "predicted_x",
            "predicted_y",
            "predicted_vx",
            "predicted_vy",
            "timestamp_capture_ns",
            "track_id",
        ):
            self.assertTrue(hasattr(control, field), field)
        self.assertGreater(self.transport.last_control_ts_ns, 0)

    def test_latest_wins_under_burst(self):
        # A burst deeper than the depth-1 slot: the LAST frame must come out;
        # intermediate ones may be skipped (that is the whole point).
        last_seen = -1
        for fid in range(10, 15):
            self.transport.send_video(_video_packet(fid))
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and last_seen < 14:
            control = self.transport.get_control(timeout=0.05)
            if control is not None:
                self.assertGreaterEqual(control.frame_id, last_seen)
                last_seen = control.frame_id
        self.assertEqual(last_seen, 14)

    def test_stale_frame_dropped(self):
        dropped_before = self.transport._dropped_stale
        self.transport.send_video(_video_packet(99, now_ns() - 10_000_000_000))
        control = self.transport.get_control(timeout=0.4)
        self.assertIsNone(control, "stale frame must not produce a control")
        self.assertEqual(self.transport._dropped_stale, dropped_before + 1)

    def test_config_knobs_honored(self):
        self.assertEqual(self.transport._max_frame_age_ms, 150.0)
        self.assertEqual(self.transport._metrics_interval_s, 0.0)


class FallbackTest(unittest.TestCase):
    def test_unloadable_model_raises_instead_of_nulldetector(self):
        from app.local_pipeline import LocalPipelineError, build_local_transport

        cfg = _write_temp_yaml(
            """
service: {protocol: udp, metrics_interval_s: 0}
model: {model_path: ./no_such_weights.pt}
"""
        )
        try:
            with self.assertRaises(LocalPipelineError):
                build_local_transport(cfg, log=lambda s: None)
        finally:
            os.unlink(cfg)

    def test_missing_config_or_weights_never_synthetic(self):
        from app.local_pipeline import LocalPipelineError, build_local_transport

        cfg = _write_temp_yaml(SERVER_YAML_NULL_MODEL)
        self.addCleanup(os.unlink, cfg)
        for path in (cfg, cfg + ".missing"):
            with self.assertRaises(LocalPipelineError):
                build_local_transport(path)

    def test_local_failure_does_not_open_remote_transport(self):
        from unittest.mock import patch

        from app.local_pipeline import LocalPipelineError
        from app.main import RunConfig, _create_transport

        with patch("app.main.UdpClient") as remote, self.assertRaises(LocalPipelineError):
            _create_transport(RunConfig(local_server_config="missing.yaml", protocol="udp"))
        remote.assert_not_called()

    def test_create_transport_prefers_local(self):
        from app import local_pipeline
        from app.main import RunConfig, _create_transport

        sentinel = object()
        orig = local_pipeline.build_local_transport
        local_pipeline.build_local_transport = lambda *a, **k: sentinel
        try:
            cfg = RunConfig(
                server="127.0.0.1",
                video_port=29872,
                control_port=0,
                protocol="udp",
                local_enabled=True,
            )
            transport, desc = _create_transport(cfg, log=lambda s: None)
        finally:
            local_pipeline.build_local_transport = orig
        self.assertIs(transport, sentinel)
        self.assertIn("local", desc)
