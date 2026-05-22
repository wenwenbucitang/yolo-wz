from __future__ import annotations

import socket
import struct
import threading
import time
from dataclasses import dataclass
from typing import Optional

from .common import LatestSlot
from .pipeline import InferencePipeline
from .protocol import VideoPacket, decode_video, encode_control, now_ns


MAX_TCP_FRAME_BYTES = 16 * 1024 * 1024


@dataclass(slots=True)
class ReceivedFrame:
    packet: VideoPacket
    client_addr: tuple[str, int]
    recv_ns: int


@dataclass(slots=True)
class ServiceConfig:
    host: str
    video_port: int
    control_port: int
    protocol: str = "udp"
    max_frame_age_ms: float = 200.0
    metrics_log_interval_s: float = 2.0
    # QUIC-only fields. Ignored unless protocol == "quic"; required when it is.
    # Cert/key are absolute or repo-relative paths to PEM-encoded files.
    quic_cert_file: Optional[str] = None
    quic_key_file: Optional[str] = None
    quic_alpn: Optional[str] = None
    quic_max_datagram_size: int = 1100
    quic_idle_timeout_s: float = 30.0


class Service:
    """Receive → LatestSlot (depth 1, drop-stale) → inference → control send.

    Doc §4 server pipeline. Three threads, no shared state besides the slot
    and last-client tracking.
    """

    def __init__(self, pipeline: InferencePipeline, config: ServiceConfig) -> None:
        self.pipeline = pipeline
        self.config = config
        self._slot: LatestSlot[ReceivedFrame] = LatestSlot()
        self._recv_sock: Optional[socket.socket] = None
        self._send_sock: Optional[socket.socket] = None
        self._stop = threading.Event()
        self._threads: list[threading.Thread] = []
        self._last_client: Optional[tuple[str, int]] = None
        self._dropped_stale = 0

    def serve_forever(self) -> None:
        if self.config.protocol == "tcp":
            self._serve_tcp_forever()
            return
        if self.config.protocol == "quic":
            self._serve_quic_forever()
            return

        self._recv_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._recv_sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4 * 1024 * 1024)
        self._recv_sock.settimeout(0.25)
        self._recv_sock.bind((self.config.host, self.config.video_port))
        self._send_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

        self._spawn(self._receive_loop, "recv")
        self._spawn(self._inference_loop, "infer")
        self._spawn(self._metrics_loop, "metrics")

        print(
            f"server listening on {self.config.host}:{self.config.video_port}"
            f" UDP (control→:{self.config.control_port})"
        )
        try:
            while not self._stop.is_set():
                time.sleep(0.5)
        except KeyboardInterrupt:
            print("stopping server")
        finally:
            self.stop()

    def stop(self) -> None:
        self._stop.set()
        self._slot.close()
        if self._recv_sock is not None:
            try:
                self._recv_sock.close()
            except OSError:
                pass
        if self._send_sock is not None:
            try:
                self._send_sock.close()
            except OSError:
                pass
        for thread in self._threads:
            thread.join(timeout=1.0)

    def _spawn(self, target, name: str) -> None:
        thread = threading.Thread(target=target, name=name, daemon=True)
        thread.start()
        self._threads.append(thread)

    def _receive_loop(self) -> None:
        assert self._recv_sock is not None
        while not self._stop.is_set():
            try:
                data, client_addr = self._recv_sock.recvfrom(65_535)
            except socket.timeout:
                continue
            except OSError:
                return
            recv_ns = now_ns()
            try:
                packet = decode_video(data)
            except ValueError as exc:
                print(f"drop bad packet from {client_addr}: {exc}")
                continue
            self._last_client = (client_addr[0], self.config.control_port)
            self._slot.put(ReceivedFrame(packet, client_addr, recv_ns))

    def _serve_quic_forever(self) -> None:
        from .quic_protocol import ALPN, DEFAULT_MAX_DATAGRAM_SIZE
        from .service_quic import QuicServiceConfig, serve_quic

        if not self.config.quic_cert_file or not self.config.quic_key_file:
            raise RuntimeError(
                "service.protocol=quic requires quic.cert_file and quic.key_file in "
                "the server config (or the equivalent --quic-cert / --quic-key CLI "
                "flags). Generate dev certs with `python3 tools/generate_quic_cert.py`."
            )
        cfg = QuicServiceConfig(
            host=self.config.host,
            port=self.config.video_port,
            cert_file=self.config.quic_cert_file,
            key_file=self.config.quic_key_file,
            alpn=self.config.quic_alpn or ALPN,
            max_datagram_size=self.config.quic_max_datagram_size or DEFAULT_MAX_DATAGRAM_SIZE,
            idle_timeout_s=self.config.quic_idle_timeout_s,
            max_frame_age_ms=self.config.max_frame_age_ms,
            metrics_log_interval_s=self.config.metrics_log_interval_s,
        )
        try:
            serve_quic(self.pipeline, cfg, self._stop)
        except KeyboardInterrupt:
            print("stopping QUIC server")
        finally:
            self.stop()

    def _serve_tcp_forever(self) -> None:
        self._recv_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._recv_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._recv_sock.settimeout(0.25)
        self._recv_sock.bind((self.config.host, self.config.video_port))
        self._recv_sock.listen(1)
        self._spawn(self._metrics_loop, "metrics")

        print(f"server listening on {self.config.host}:{self.config.video_port} TCP")
        try:
            while not self._stop.is_set():
                try:
                    conn, client_addr = self._recv_sock.accept()
                except socket.timeout:
                    continue
                except OSError:
                    return
                with conn:
                    conn.settimeout(0.25)
                    conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                    print(f"tcp client connected from {client_addr}")
                    self._handle_tcp_client(conn, client_addr)
                    print(f"tcp client disconnected from {client_addr}")
        except KeyboardInterrupt:
            print("stopping server")
        finally:
            self.stop()

    def _handle_tcp_client(self, conn: socket.socket, client_addr: tuple[str, int]) -> None:
        slot: LatestSlot[ReceivedFrame] = LatestSlot()
        client_done = threading.Event()

        def receive_latest() -> None:
            while not self._stop.is_set() and not client_done.is_set():
                try:
                    data = self._recv_framed(conn)
                except OSError as exc:
                    print(f"tcp receive failed from {client_addr}: {exc}")
                    client_done.set()
                    slot.close()
                    return
                if data is None:
                    continue

                recv_ns = now_ns()
                try:
                    packet = decode_video(data)
                except ValueError as exc:
                    print(f"drop bad TCP packet from {client_addr}: {exc}")
                    continue
                slot.put(ReceivedFrame(packet, client_addr, recv_ns))

        recv_thread = threading.Thread(
            target=receive_latest,
            name=f"tcp-recv-{client_addr[0]}:{client_addr[1]}",
            daemon=True,
        )
        recv_thread.start()

        try:
            while not self._stop.is_set() and not client_done.is_set():
                frame = slot.get(timeout=0.25)
                if frame is None:
                    continue

                # Staleness is measured against the server's own clock at receive
                # time, NOT against the client's wall-clock capture timestamp.
                # Mixing the two breaks the moment the two machines aren't NTP-
                # synced (very common when the server runs in a Docker container
                # that can't write to the host clock). The receive→inference gap
                # is also the *semantically* correct thing to drop on: it tells
                # us the inference loop fell behind, which is exactly when we
                # want to skip an older frame in favor of a newer one.
                age_ms = (now_ns() - frame.recv_ns) / 1_000_000.0
                if age_ms > self.config.max_frame_age_ms:
                    self._dropped_stale += 1
                    continue

                control = self.pipeline.run(frame.packet, frame.recv_ns)
                try:
                    self._send_framed(conn, encode_control(control))
                except OSError as exc:
                    print(f"send TCP control failed: {exc}")
                    return
        finally:
            client_done.set()
            slot.close()
            recv_thread.join(timeout=1.0)

    def _recv_framed(self, conn: socket.socket) -> Optional[bytes]:
        size_bytes = self._recv_exact(conn, 4)
        if size_bytes is None:
            return None
        size = struct.unpack("!I", size_bytes)[0]
        if size <= 0 or size > MAX_TCP_FRAME_BYTES:
            raise OSError(f"invalid TCP frame size: {size}")
        return self._recv_exact(conn, size)

    def _recv_exact(self, conn: socket.socket, size: int) -> Optional[bytes]:
        chunks = bytearray()
        while len(chunks) < size and not self._stop.is_set():
            try:
                chunk = conn.recv(size - len(chunks))
            except socket.timeout:
                continue
            if not chunk:
                raise OSError("TCP connection closed")
            chunks.extend(chunk)
        if len(chunks) != size:
            return None
        return bytes(chunks)

    def _send_framed(self, conn: socket.socket, data: bytes) -> None:
        if len(data) > MAX_TCP_FRAME_BYTES:
            raise ValueError(f"TCP frame too large: {len(data)} bytes")
        conn.sendall(struct.pack("!I", len(data)) + data)

    def _inference_loop(self) -> None:
        assert self._send_sock is not None
        while not self._stop.is_set():
            frame = self._slot.get(timeout=0.25)
            if frame is None:
                continue

            # Skew-immune staleness: measure how long the frame sat on the
            # server, not "wall-clock now minus client capture time". See the
            # matching note in `_serve_tcp_forever` for the rationale.
            age_ms = (now_ns() - frame.recv_ns) / 1_000_000.0
            if age_ms > self.config.max_frame_age_ms:
                self._dropped_stale += 1
                continue

            control = self.pipeline.run(frame.packet, frame.recv_ns)
            target = self._last_client
            if target is None:
                continue
            try:
                self._send_sock.sendto(encode_control(control), target)
            except OSError as exc:
                print(f"send control failed: {exc}")

    def _metrics_loop(self) -> None:
        interval = self.config.metrics_log_interval_s
        if interval <= 0:
            return
        while not self._stop.wait(interval):
            line = self.pipeline.metrics.format_line()
            if line:
                print(f"[metrics] dropped_stale={self._dropped_stale} {line}")
