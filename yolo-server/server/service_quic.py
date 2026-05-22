"""QUIC-side service wiring for the vision-control server.

`Service.serve_forever()` dispatches here when `service.protocol == "quic"`.

Topology
========

One QUIC server listens on `service.video_port`. Each accepted connection runs:

  recv path: DATAGRAM with TAG_VIDEO_CHUNK → VideoFrameReassembler → on
  completion, build ReceivedFrame, put into LatestSlot (drop-stale).

  inference path: blocks on the LatestSlot, applies the existing
  InferencePipeline (detector → tracker → estimator → controller). The
  control packet comes back via the same QUIC connection as a single
  TAG_CONTROL DATAGRAM. **No regression to bbox-center control**: the
  control packet still carries head_x / head_y / head_confidence /
  keypoint_valid / target_type='head', which is the exact contract
  documented in protocol.py.

  Handshake: client sends TAG_HELLO {client_id, capabilities}; server
  responds TAG_HELLO_OK {session_id, mtu, alpn} and *then* starts feeding
  frames into the inference path. No frames are processed before the
  handshake completes.

The QUIC server runs on its own asyncio loop on a dedicated thread; the
inference loop runs synchronously and posts back via
`loop.call_soon_threadsafe(...)`.
"""
from __future__ import annotations

import asyncio
import json
import logging
import threading
import time
import uuid
from dataclasses import dataclass
from typing import Any, Optional

from .common import LatestSlot
from .pipeline import InferencePipeline
from .protocol import VideoPacket, decode_video, encode_control, now_ns
from .quic_protocol import (
    ADVERTISED_MAX_DATAGRAM_FRAME_SIZE,
    ALPN,
    DEFAULT_MAX_DATAGRAM_SIZE,
    PROTOCOL_VERSION,
    TAG_BYE,
    TAG_CONTROL,
    TAG_HELLO,
    TAG_HELLO_OK,
    TAG_VIDEO_CHUNK,
    VideoFrameReassembler,
)

LOGGER = logging.getLogger(__name__)


@dataclass(slots=True)
class QuicServiceConfig:
    host: str
    port: int
    cert_file: str
    key_file: str
    alpn: str = ALPN
    max_datagram_size: int = DEFAULT_MAX_DATAGRAM_SIZE
    idle_timeout_s: float = 30.0
    max_frame_age_ms: float = 200.0
    metrics_log_interval_s: float = 2.0


def serve_quic(pipeline: InferencePipeline, cfg: QuicServiceConfig, stop_event: threading.Event) -> None:
    """Blocking entry point. Returns when stop_event is set or the QUIC server
    exits. Designed so `Service.serve_forever()` can call this and KeyboardInterrupt
    semantics propagate the same way as the UDP/TCP paths."""

    # aioquic is an optional dep; failing here is the loud-not-silent contract.
    try:
        from aioquic.asyncio import serve  # noqa: F401
        from aioquic.quic.configuration import QuicConfiguration  # noqa: F401
    except ImportError as exc:
        raise RuntimeError(
            "service.protocol=quic selected but aioquic is not installed on the "
            "server. Install it (`pip install aioquic`) or change the protocol "
            "to tcp/udp. Silent fallback is disabled."
        ) from exc

    runner = _QuicRunner(pipeline, cfg, stop_event)
    runner.run()


class _QuicRunner:
    def __init__(self, pipeline: InferencePipeline, cfg: QuicServiceConfig, stop_event: threading.Event) -> None:
        self.pipeline = pipeline
        self.cfg = cfg
        self.stop_event = stop_event
        self.dropped_stale = 0

    def run(self) -> None:
        loop = asyncio.new_event_loop()
        try:
            asyncio.set_event_loop(loop)
            metrics_task = loop.create_task(self._metrics_loop())
            loop.run_until_complete(self._async_main())
            metrics_task.cancel()
        finally:
            loop.close()

    async def _async_main(self) -> None:
        from aioquic.asyncio import serve
        from aioquic.asyncio.protocol import QuicConnectionProtocol
        from aioquic.quic.configuration import QuicConfiguration
        from aioquic.quic.events import DatagramFrameReceived

        runner = self

        class _ServerProtocol(QuicConnectionProtocol):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self._session = _ClientSession(runner=runner, protocol=self)

            def connection_made(self, transport):  # type: ignore[override]
                super().connection_made(transport)
                self._session.start()

            def connection_lost(self, exc):  # type: ignore[override]
                self._session.stop()
                super().connection_lost(exc)

            def quic_event_received(self, event):  # type: ignore[override]
                if isinstance(event, DatagramFrameReceived):
                    self._session.on_datagram(event.data)

        config = QuicConfiguration(
            is_client=False,
            alpn_protocols=[self.cfg.alpn],
            # Server's advertised cap = generous, see notes in
            # transport_quic.py. Outgoing CONTROL packets are typically
            # ~700 B JSON; outgoing video isn't a thing on this side.
            max_datagram_frame_size=ADVERTISED_MAX_DATAGRAM_FRAME_SIZE,
            idle_timeout=self.cfg.idle_timeout_s,
        )
        try:
            config.load_cert_chain(self.cfg.cert_file, self.cfg.key_file)
        except FileNotFoundError as exc:
            raise RuntimeError(
                f"QUIC cert/key not found ({exc}). Generate one with "
                f"`python3 tools/generate_quic_cert.py --out-dir configs/certs` "
                f"or set quic.cert / quic.key in configs/server.yaml."
            ) from exc

        server = await serve(
            self.cfg.host,
            self.cfg.port,
            configuration=config,
            create_protocol=_ServerProtocol,
        )
        LOGGER.info(
            "QUIC server listening on %s:%d (alpn=%s, mtu=%d)",
            self.cfg.host, self.cfg.port, self.cfg.alpn, self.cfg.max_datagram_size,
        )
        print(
            f"server listening on {self.cfg.host}:{self.cfg.port} "
            f"QUIC alpn={self.cfg.alpn} mtu={self.cfg.max_datagram_size}"
        )
        try:
            while not self.stop_event.is_set():
                await asyncio.sleep(0.1)
        finally:
            server.close()

    async def _metrics_loop(self) -> None:
        interval = self.cfg.metrics_log_interval_s
        if interval <= 0:
            return
        try:
            while not self.stop_event.is_set():
                await asyncio.sleep(interval)
                line = self.pipeline.metrics.format_line()
                if line:
                    print(f"[metrics] dropped_stale={self.dropped_stale} {line}")
        except asyncio.CancelledError:
            return


class _ClientSession:
    """Per-connection state: reassembler, latest-only slot, inference worker."""

    def __init__(self, runner: _QuicRunner, protocol: Any) -> None:
        self.runner = runner
        self.protocol = protocol
        self.reassembler = VideoFrameReassembler(max_pending=4)
        self.slot: LatestSlot[_PendingFrame] = LatestSlot()
        self.session_id = uuid.uuid4().hex[:12]
        self.handshake_ok = False
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def start(self) -> None:
        self._thread = threading.Thread(
            target=self._inference_loop,
            name=f"quic-infer-{self.session_id}",
            daemon=True,
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self.slot.close()

    def on_datagram(self, data: bytes) -> None:
        if not data:
            return
        tag = data[0]
        if tag == TAG_HELLO:
            self._on_hello(data[1:])
            return
        if tag == TAG_BYE:
            self.stop()
            return
        if not self.handshake_ok:
            # Reject everything until handshake completes — protects against
            # ports that get sprayed before the client says HELLO.
            return
        if tag == TAG_VIDEO_CHUNK:
            try:
                completed = self.reassembler.absorb(data)
            except ValueError as exc:
                LOGGER.warning("drop bad chunk: %s", exc)
                return
            if completed is None:
                return
            frame_id, encoded = completed
            try:
                packet = decode_video(encoded)
            except ValueError as exc:
                LOGGER.warning("drop malformed video frame %d: %s", frame_id, exc)
                return
            recv_ns = now_ns()
            self.slot.put(_PendingFrame(packet=packet, recv_ns=recv_ns))

    def _on_hello(self, body: bytes) -> None:
        try:
            header_len = int.from_bytes(body[:4], "big")
            hello = json.loads(body[4:4 + header_len].decode("utf-8"))
        except (ValueError, UnicodeDecodeError) as exc:
            LOGGER.warning("drop malformed HELLO: %s", exc)
            return
        if hello.get("v") != PROTOCOL_VERSION:
            LOGGER.warning(
                "HELLO protocol version mismatch: client=%s server=%d; refusing data",
                hello.get("v"), PROTOCOL_VERSION,
            )
            return
        reply = json.dumps(
            {
                "type": "hello_ok",
                "v": PROTOCOL_VERSION,
                "session_id": self.session_id,
                "mtu": self.runner.cfg.max_datagram_size,
                "alpn": self.runner.cfg.alpn,
            },
            separators=(",", ":"),
        ).encode("utf-8")
        payload = bytes([TAG_HELLO_OK]) + len(reply).to_bytes(4, "big") + reply
        self.protocol._quic.send_datagram_frame(payload)
        self.protocol.transmit()
        self.handshake_ok = True

    def _inference_loop(self) -> None:
        while not self._stop.is_set():
            pending = self.slot.get(timeout=0.25)
            if pending is None:
                continue
            age_ms = (now_ns() - pending.packet.timestamp_capture_ns) / 1_000_000.0
            if age_ms > self.runner.cfg.max_frame_age_ms:
                self.runner.dropped_stale += 1
                continue
            control = self.runner.pipeline.run(pending.packet, pending.recv_ns)
            payload = bytes([TAG_CONTROL]) + encode_control(control)
            # Schedule send on aioquic's loop thread.
            loop = self.protocol._loop  # type: ignore[attr-defined]
            if loop is None:
                continue
            loop.call_soon_threadsafe(_send_quic_payload, self.protocol, payload)


def _send_quic_payload(protocol: Any, payload: bytes) -> None:
    protocol._quic.send_datagram_frame(payload)
    protocol.transmit()


@dataclass(slots=True)
class _PendingFrame:
    packet: VideoPacket
    recv_ns: int
