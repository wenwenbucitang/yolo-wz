"""QUIC client transport. aioquic-backed, sync surface.

Why a separate module: aioquic is an optional dependency; importing it at
module load would break `python3 -m app.main --help` in environments that
ship only the TCP/UDP fallback. Importing happens inside QuicClient.__init__
so the rest of the client stays runnable without aioquic.

Shape: matches UdpClient / TcpClient in `transport.py`:
  - start() / close()
  - send_video(packet) — sync, fire-and-forget
  - pop_control() -> Optional[ControlPacket]
  - last_control_ts_ns

Threading model: aioquic's QUIC engine runs on a dedicated asyncio loop on
its own thread. The capture-loop thread schedules sends with
`loop.call_soon_threadsafe(...)`, and the QUIC event callback drops decoded
control packets into a `LatestSlot` that the capture loop reads from
`pop_control()`.

Failure mode: any QUIC startup error (handshake timeout, TLS failure,
missing cert) raises from `__init__` so the launcher fails fast instead of
silently downgrading to UDP. This honors the "old TCP/UDP cannot silently
misrun" rule from the task brief.
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import ssl
import threading
import time
import uuid
from typing import Any, Optional

from .common import LatestSlot
from .protocol import ControlPacket, VideoPacket, decode_control, encode_video, now_ns
from .quic_protocol import (
    ADVERTISED_MAX_DATAGRAM_FRAME_SIZE,
    ALPN,
    DEFAULT_MAX_DATAGRAM_SIZE,
    PROTOCOL_VERSION,
    TAG_BYE,
    TAG_CONTROL,
    TAG_HELLO,
    TAG_HELLO_OK,
    chunk_video_payload,
)


class QuicClient:
    """Sync-API QUIC client for the vision-control loop.

    Parameters mirror the other transports so `main.py` can swap by config.
    `verify_mode` defaults to `CERT_REQUIRED`; set `insecure=True` to accept
    the self-signed dev cert (only acceptable for `127.0.0.1` testing).
    """

    def __init__(
        self,
        server_host: str,
        video_port: int,
        control_port: int,
        *,
        server_name: Optional[str] = None,
        ca_file: Optional[str] = None,
        insecure: bool = False,
        max_datagram_size: int = DEFAULT_MAX_DATAGRAM_SIZE,
        handshake_timeout_s: float = 5.0,
        alpn: str = ALPN,
    ) -> None:
        del control_port  # QUIC multiplexes video + control on the same connection.
        try:
            from aioquic.asyncio import connect  # noqa: F401  (presence check only)
            from aioquic.quic.configuration import QuicConfiguration  # noqa: F401
        except ImportError as exc:
            raise RuntimeError(
                "QUIC transport selected but aioquic is not installed. "
                "Run `pip install aioquic` (and ensure `cryptography` is present), "
                "or switch protocol back to tcp/udp explicitly. Falling back to "
                "TCP/UDP automatically is disabled by design."
            ) from exc

        self.server_host = server_host
        self.video_port = int(video_port)
        self.server_name = server_name or server_host
        self.ca_file = ca_file
        self.insecure = bool(insecure)
        self.max_datagram_size = int(max_datagram_size)
        self.handshake_timeout_s = float(handshake_timeout_s)
        self.alpn = alpn
        self.client_id = uuid.uuid4().hex[:12]

        self._control_slot: LatestSlot[ControlPacket] = LatestSlot()
        self._last_control_ts_ns = 0
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._thread: Optional[threading.Thread] = None
        self._ready = threading.Event()
        self._stop = threading.Event()
        self._start_error: Optional[BaseException] = None
        self._protocol_ref: Any = None
        self._session_id: Optional[str] = None

    def start(self) -> None:
        self._thread = threading.Thread(
            target=self._run_loop, name="quic-client", daemon=True
        )
        self._thread.start()
        if not self._ready.wait(timeout=self.handshake_timeout_s + 2.0):
            self.close()
            raise RuntimeError(
                f"QUIC handshake did not complete within {self.handshake_timeout_s:.1f}s"
            )
        if self._start_error is not None:
            err = self._start_error
            self.close()
            raise err

    def close(self) -> None:
        self._stop.set()
        loop = self._loop
        if loop is not None and loop.is_running():
            loop.call_soon_threadsafe(loop.stop)
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        self._control_slot.close()

    def send_video(self, packet: VideoPacket) -> None:
        proto = self._protocol_ref
        loop = self._loop
        if proto is None or loop is None:
            raise OSError("QUIC client not started")
        encoded = encode_video(packet, max_packet_bytes=None)
        chunks = chunk_video_payload(packet.frame_id, encoded, self.max_datagram_size)
        loop.call_soon_threadsafe(_send_datagrams, proto, chunks)

    def pop_control(self) -> Optional[ControlPacket]:
        return self._control_slot.get(timeout=0.0)

    def get_control(self, timeout: float) -> Optional[ControlPacket]:
        """Block up to `timeout` seconds for the next control packet (latest
        wins), waking the instant one arrives. Returns None on timeout. Used by
        the decoupled control/execute thread so cursor updates react on packet
        arrival instead of waiting for the next capture iteration."""
        return self._control_slot.get(timeout=timeout)

    @property
    def last_control_ts_ns(self) -> int:
        return self._last_control_ts_ns

    # ----- internals ------------------------------------------------

    def _run_loop(self) -> None:
        try:
            loop = asyncio.new_event_loop()
            self._loop = loop
            asyncio.set_event_loop(loop)
            loop.run_until_complete(self._async_main())
        except BaseException as exc:  # noqa: BLE001 — surface to start()
            self._start_error = exc
            self._ready.set()

    async def _async_main(self) -> None:
        from aioquic.asyncio import connect
        from aioquic.asyncio.protocol import QuicConnectionProtocol
        from aioquic.quic.configuration import QuicConfiguration
        from aioquic.quic.events import DatagramFrameReceived

        outer = self

        class _ClientProtocol(QuicConnectionProtocol):
            def quic_event_received(self, event):  # type: ignore[override]
                if isinstance(event, DatagramFrameReceived):
                    outer._on_datagram(event.data)

        config = QuicConfiguration(
            is_client=True,
            alpn_protocols=[self.alpn],
            # Advertise generously so the server can reply with any realistic
            # control packet size. We still chunk our outbound video at
            # `self.max_datagram_size` (~1100 bytes) to fit under QUIC's
            # default 1280-byte MTU; raising the advertised cap here doesn't
            # increase what we send.
            max_datagram_frame_size=ADVERTISED_MAX_DATAGRAM_FRAME_SIZE,
            server_name=self.server_name,
        )
        if self.insecure:
            config.verify_mode = ssl.CERT_NONE
        if self.ca_file:
            config.load_verify_locations(self.ca_file)
        loop = self._loop
        assert loop is not None
        try:
            # Attach the handshake event BEFORE sending HELLO so a fast
            # localhost HELLO_OK can't beat us to the goalpost.
            hello_ok_event = asyncio.Event()
            outer._hello_ok_event = hello_ok_event  # type: ignore[attr-defined]
            async with connect(
                self.server_host,
                self.video_port,
                configuration=config,
                create_protocol=_ClientProtocol,
            ) as protocol:
                self._protocol_ref = protocol
                hello = json.dumps(
                    {
                        "type": "hello",
                        "v": PROTOCOL_VERSION,
                        "client_id": self.client_id,
                        "capabilities": {"max_datagram_size": self.max_datagram_size},
                    },
                    separators=(",", ":"),
                ).encode("utf-8")
                _send_tagged_json(protocol, TAG_HELLO, hello)
                try:
                    await asyncio.wait_for(hello_ok_event.wait(), timeout=self.handshake_timeout_s)
                except asyncio.TimeoutError as exc:
                    self._start_error = RuntimeError(
                        f"QUIC server did not send HELLO_OK within "
                        f"{self.handshake_timeout_s:.1f}s"
                    )
                    self._ready.set()
                    raise
                self._ready.set()

                # Idle here until stop signal arrives.
                while not self._stop.is_set():
                    await asyncio.sleep(0.05)

                # Best-effort BYE so the server can recycle session state.
                try:
                    protocol._quic.send_datagram_frame(bytes([TAG_BYE]))
                    protocol.transmit()
                except Exception:  # noqa: BLE001
                    pass
        except Exception as exc:  # noqa: BLE001
            if self._start_error is None:
                self._start_error = exc
            self._ready.set()

    def _on_datagram(self, data: bytes) -> None:
        if not data:
            return
        tag = data[0]
        if tag == TAG_CONTROL:
            payload = data[1:]
            try:
                control = decode_control(payload)
            except ValueError as exc:
                logging.getLogger(__name__).warning("drop invalid quic control: %s", exc)
                return
            self._last_control_ts_ns = now_ns()
            self._control_slot.put(control)
        elif tag == TAG_HELLO_OK:
            try:
                payload = data[1:]
                header_len = int.from_bytes(payload[:4], "big")
                body = json.loads(payload[4:4 + header_len].decode("utf-8"))
                self._session_id = str(body.get("session_id", ""))
            except (ValueError, KeyError):
                # Tolerate a missing session_id — handshake is still "ok" if the
                # tag arrives. The server may have downgraded MTU; we keep ours.
                pass
            hello_ok_event = getattr(self, "_hello_ok_event", None)
            if hello_ok_event is not None and self._loop is not None:
                self._loop.call_soon_threadsafe(hello_ok_event.set)
        elif tag == TAG_BYE:
            self._stop.set()
        # Unknown tag → silently ignore so a future-version server can extend.


def _send_tagged_json(protocol: Any, tag: int, payload: bytes) -> None:
    header_len = len(payload).to_bytes(4, "big")
    protocol._quic.send_datagram_frame(bytes([tag]) + header_len + payload)
    protocol.transmit()


def _send_datagrams(protocol: Any, chunks: list[bytes]) -> None:
    for chunk in chunks:
        protocol._quic.send_datagram_frame(chunk)
    protocol.transmit()
