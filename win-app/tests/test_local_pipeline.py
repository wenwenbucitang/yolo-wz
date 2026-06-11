"""Tests for the in-process (local) inference backend.

Everything here runs WITHOUT torch/ultralytics: the server config under test
sets `model.model_path: null`, so `build_pipeline` constructs the NullDetector
path — which exercises the identical pipeline plumbing (tracker, Kalman, PID,
ControlPacket production) the real model path uses.

Covered:
  * import_server_main locates the sibling yolo-server checkout.
  * build_local_transport builds from a server YAML and honors
    service.max_frame_age_ms / metrics_interval_s.
  * frame → control round trip over the transport surface (send_video /
    get_control), with the ControlPacket field contract ControlLoop relies on.
  * latest-wins frame slot: a burst of frames converges on the newest one.
  * drop-stale: a frame older than max_frame_age_ms is never answered.
  * main._create_transport: local failure falls back to the remote transport
    (UdpClient) and logs the reason — the 保留远程模式 fallback contract.
"""
from __future__ import annotations

import os
import sys
import tempfile
import time
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.protocol import VideoPacket, now_ns  # noqa: E402

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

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


class ImportServerTest(unittest.TestCase):
    def test_finds_sibling_checkout(self):
        from app.local_pipeline import import_server_main

        server_main = import_server_main(None)
        self.assertTrue(hasattr(server_main, "build_pipeline"))
        self.assertTrue(hasattr(server_main, "build_pipeline_from_config"))
        # The imported package must be THIS repo's yolo-server, not a stray
        # site-packages 'server'.
        pkg = sys.modules["server"]
        self.assertIn(
            os.path.normcase(os.path.join(REPO_ROOT, "yolo-server")),
            os.path.normcase(os.path.abspath(pkg.__file__)),
        )

    def test_explicit_bad_dir_raises(self):
        from app.local_pipeline import LocalPipelineError, import_server_main

        with self.assertRaises(LocalPipelineError):
            import_server_main(os.path.join(REPO_ROOT, "definitely-not-here"))


class LocalTransportTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from app.local_pipeline import build_local_transport

        cls.config_path = _write_temp_yaml(SERVER_YAML_NULL_MODEL)
        cls.logs: list[str] = []
        cls.transport = build_local_transport(
            cls.config_path, None, log=cls.logs.append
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
        self.assertGreaterEqual(
            control.timestamp_server_send_ns, control.timestamp_server_recv_ns
        )
        # Field contract ControlLoop/_why_stop/_record_rtt and the executor
        # depend on (duck-typed against app.protocol.ControlPacket).
        for field in (
            "valid", "dx", "dy", "confidence", "latency_estimate_ms",
            "head_x", "head_y", "keypoint_valid", "prediction_valid",
            "predicted_x", "predicted_y", "predicted_vx", "predicted_vy",
            "timestamp_capture_ns", "track_id",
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
        from app.local_pipeline import _PendingFrame

        # Drain anything pending, then inject a frame that "arrived" 10s ago —
        # far beyond max_frame_age_ms=150 — directly into the slot.
        while self.transport.get_control(timeout=0.05) is not None:
            pass
        dropped_before = self.transport._dropped_stale
        self.transport._frame_slot.put(
            _PendingFrame(_video_packet(99), now_ns() - 10_000_000_000)
        )
        control = self.transport.get_control(timeout=0.4)
        self.assertIsNone(control, "stale frame must not produce a control")
        self.assertEqual(self.transport._dropped_stale, dropped_before + 1)

    def test_config_knobs_honored(self):
        self.assertEqual(self.transport._max_frame_age_ms, 150.0)
        self.assertEqual(self.transport._metrics_interval_s, 0.0)


class FallbackTest(unittest.TestCase):
    def test_unloadable_model_raises_instead_of_nulldetector(self):
        # Config asks for a real model that cannot be loaded here (missing
        # file / no ultralytics) ⇒ local startup must FAIL (→ remote
        # fallback), never degrade to the synthetic NullDetector mid-aim.
        from app.local_pipeline import LocalPipelineError, build_local_transport

        cfg = _write_temp_yaml(
            """
service: {protocol: udp, metrics_interval_s: 0}
model: {model_path: ./no_such_weights.pt}
"""
        )
        try:
            with self.assertRaises(LocalPipelineError):
                build_local_transport(cfg, None, log=lambda s: None)
        finally:
            os.unlink(cfg)

    def test_missing_config_raises_not_nulldetector(self):
        # No config and no discoverable default ⇒ refuse (never silently run
        # the synthetic NullDetector against a real cursor).
        from app import local_pipeline

        orig = local_pipeline.find_default_server_config
        local_pipeline.find_default_server_config = lambda: None
        try:
            with self.assertRaises(local_pipeline.LocalPipelineError):
                local_pipeline.build_local_transport(None, None, log=lambda s: None)
        finally:
            local_pipeline.find_default_server_config = orig

    def test_create_transport_falls_back_to_remote(self):
        from app import local_pipeline
        from app.main import RunConfig, _create_transport
        from app.transport import UdpClient

        def boom(*a, **k):
            raise local_pipeline.LocalPipelineError("no torch here")

        orig = local_pipeline.build_local_transport
        local_pipeline.build_local_transport = boom
        logs: list[str] = []
        try:
            cfg = RunConfig(
                server="127.0.0.1",
                video_port=29871,
                control_port=0,  # OS-assigned; nothing must be listening
                protocol="udp",
                local_enabled=True,
            )
            transport, desc = _create_transport(cfg, log=logs.append)
        finally:
            local_pipeline.build_local_transport = orig
        try:
            self.assertIsInstance(transport, UdpClient)
            self.assertIn("udp", desc)
            self.assertTrue(
                any("falling back to remote" in line for line in logs), logs
            )
        finally:
            transport.close()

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


if __name__ == "__main__":
    unittest.main(verbosity=2)
