"""QUIC uses a private event loop and one pending frame for each outgoing burst."""

from __future__ import annotations

import asyncio
import json
import ssl
import threading
import uuid
from typing import Any

from server.protocol import VideoPacket, encode_video
from server.quic_protocol import (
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

from .transport import RemoteControls


class QuicClient(RemoteControls):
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
        server_name: str | None = None,
        ca_file: str | None = None,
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

        super().__init__()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._ready = threading.Event()
        self._stop = threading.Event()
        self._start_error: BaseException | None = None
        self._protocol_ref: Any = None
        self._session_id: str | None = None
        self._pending = None
        self._send_lock = threading.Lock()
        self._task = None
        self._finished = asyncio.Event()
        self._hello_ok = asyncio.Event()

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run_loop, name="quic-client", daemon=True)
        self._thread.start()
        if not self._ready.wait(timeout=self.handshake_timeout_s + 2.0):
            self.close()
            raise RuntimeError(f"QUIC handshake did not complete within {self.handshake_timeout_s:.1f}s")
        if self._start_error is not None:
            err = self._start_error
            self.close()
            raise err

    def close(self) -> None:
        self._stop.set()
        loop = self._loop
        if loop is not None and loop.is_running() and self._task:
            try:
                loop.call_soon_threadsafe(self._finished.set if self._session_id else self._task.cancel)
            except RuntimeError:
                pass
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        self._control_slot.close()

    def send_video(self, packet: VideoPacket) -> None:
        proto = self._protocol_ref
        loop = self._loop
        if proto is None or loop is None or self._stop.is_set() or loop.is_closed():
            raise OSError("QUIC client not started")
        with self._send_lock:
            schedule = self._pending is None
            self._pending = packet
        if schedule:
            loop.call_soon_threadsafe(self._flush, proto)

    def _flush(self, proto):
        with self._send_lock:
            packet, self._pending = self._pending, None
        if packet is not None and not self._stop.is_set():
            encoded = encode_video(packet, max_packet_bytes=None)
            _send_datagrams(proto, chunk_video_payload(packet.frame_id, encoded, self.max_datagram_size))

    def _run_loop(self) -> None:
        try:
            asyncio.run(self._async_main())
        except BaseException as exc:
            self._start_error = exc
        finally:
            self._protocol_ref = None
            self._ready.set()

    async def _async_main(self):
        self._loop = asyncio.get_running_loop()
        self._task = asyncio.current_task()
        from aioquic.asyncio import connect
        from aioquic.asyncio.protocol import QuicConnectionProtocol
        from aioquic.quic.configuration import QuicConfiguration
        from aioquic.quic.events import ConnectionTerminated, DatagramFrameReceived

        outer = self

        class _ClientProtocol(QuicConnectionProtocol):
            def quic_event_received(self, event):  # type: ignore[override]
                if isinstance(event, ConnectionTerminated):
                    outer._finished.set()
                    outer._stop.set()
                elif isinstance(event, DatagramFrameReceived):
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
        try:
            # Attach the handshake event BEFORE sending HELLO so a fast
            # localhost HELLO_OK can't beat us to the goalpost.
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
                    await asyncio.wait_for(self._hello_ok.wait(), timeout=self.handshake_timeout_s)
                except TimeoutError:
                    self._start_error = RuntimeError(
                        f"QUIC server did not send HELLO_OK within {self.handshake_timeout_s:.1f}s"
                    )
                    self._ready.set()
                    raise
                self._ready.set()

                await self._finished.wait()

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
            self._receive_control(data[1:])
        elif tag == TAG_HELLO_OK:
            try:
                payload = data[1:]
                header_len = int.from_bytes(payload[:4], "big")
                body = json.loads(payload[4 : 4 + header_len].decode("utf-8"))
                if (
                    not isinstance(body, dict)
                    or body.get("v") != PROTOCOL_VERSION
                    or not body.get("session_id")
                ):
                    return
                self._session_id = str(body["session_id"])
            except (ValueError, KeyError):
                return
            self._hello_ok.set()
        elif tag == TAG_BYE:
            self._stop.set()
            self._finished.set()
        # Unknown tag → silently ignore so a future-version server can extend.


def _send_tagged_json(protocol: Any, tag: int, payload: bytes) -> None:
    header_len = len(payload).to_bytes(4, "big")
    protocol._quic.send_datagram_frame(bytes([tag]) + header_len + payload)
    protocol.transmit()


def _send_datagrams(protocol: Any, chunks: list[bytes]) -> None:
    for chunk in chunks:
        protocol._quic.send_datagram_frame(chunk)
    protocol.transmit()
