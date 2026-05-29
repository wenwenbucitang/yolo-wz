from __future__ import annotations

import socket
import struct
import threading
import time
from typing import Optional

from .common import LatestSlot
from .protocol import ControlPacket, VideoPacket, decode_control, encode_video, now_ns


MAX_TCP_FRAME_BYTES = 16 * 1024 * 1024


class UdpClient:
    """UDP send + control receive. Latest control packet wins."""

    def __init__(self, server_host: str, video_port: int, control_port: int) -> None:
        self.server_addr = (server_host, video_port)
        self.video_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.video_sock.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 1 * 1024 * 1024)
        self.control_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.control_sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 1 * 1024 * 1024)
        self.control_sock.bind(("0.0.0.0", control_port))
        self.control_sock.settimeout(0.25)
        self._control_slot: LatestSlot[ControlPacket] = LatestSlot()
        self._last_control_ts_ns = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._receive_loop, daemon=True, name="control-recv")

    def start(self) -> None:
        self._thread.start()

    def close(self) -> None:
        self._stop.set()
        self._control_slot.close()
        try:
            self.video_sock.close()
        except OSError:
            pass
        try:
            self.control_sock.close()
        except OSError:
            pass

    def send_video(self, packet: VideoPacket) -> None:
        self.video_sock.sendto(encode_video(packet), self.server_addr)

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

    def _receive_loop(self) -> None:
        while not self._stop.is_set():
            try:
                data, _ = self.control_sock.recvfrom(4096)
            except (OSError, socket.timeout):
                continue
            try:
                control = decode_control(data)
            except ValueError as exc:
                print(f"drop invalid control packet: {exc}")
                continue
            self._last_control_ts_ns = now_ns()
            self._control_slot.put(control)


class TcpClient:
    """TCP send + control receive over one AutoDL-friendly connection."""

    def __init__(self, server_host: str, video_port: int, control_port: int) -> None:
        del control_port  # TCP receives control packets on the same connection.
        self.server_addr = (server_host, video_port)
        self.sock: Optional[socket.socket] = None
        self._sock_lock = threading.RLock()
        self._control_slot: LatestSlot[ControlPacket] = LatestSlot()
        self._last_control_ts_ns = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._receive_loop, daemon=True, name="control-recv")
        self._connect_locked()

    def start(self) -> None:
        self._thread.start()

    def close(self) -> None:
        self._stop.set()
        self._control_slot.close()
        with self._sock_lock:
            self._close_socket_locked()

    def send_video(self, packet: VideoPacket) -> None:
        data = encode_video(packet, max_packet_bytes=None)
        if len(data) > MAX_TCP_FRAME_BYTES:
            raise ValueError(f"TCP frame too large: {len(data)} bytes")
        framed = struct.pack("!I", len(data)) + data
        with self._sock_lock:
            assert self.sock is not None
            try:
                self.sock.sendall(framed)
            except OSError:
                self._reconnect_locked()
                raise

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

    def _receive_loop(self) -> None:
        while not self._stop.is_set():
            with self._sock_lock:
                sock = self.sock
            if sock is None:
                time.sleep(0.05)
                continue
            try:
                data = self._recv_framed(sock)
            except OSError:
                with self._sock_lock:
                    if sock is self.sock and not self._stop.is_set():
                        self._reconnect_locked()
                continue
            if data is None:
                continue
            try:
                control = decode_control(data)
            except ValueError as exc:
                print(f"drop invalid control packet: {exc}")
                continue
            self._last_control_ts_ns = now_ns()
            self._control_slot.put(control)

    def _recv_framed(self, sock: socket.socket) -> Optional[bytes]:
        size_bytes = self._recv_exact(sock, 4)
        if size_bytes is None:
            return None
        size = struct.unpack("!I", size_bytes)[0]
        if size <= 0 or size > MAX_TCP_FRAME_BYTES:
            raise OSError(f"invalid TCP frame size: {size}")
        return self._recv_exact(sock, size)

    def _recv_exact(self, sock: socket.socket, size: int) -> Optional[bytes]:
        chunks = bytearray()
        while len(chunks) < size and not self._stop.is_set():
            try:
                chunk = sock.recv(size - len(chunks))
            except socket.timeout:
                continue
            if not chunk:
                raise OSError("TCP connection closed")
            chunks.extend(chunk)
        if len(chunks) != size:
            return None
        return bytes(chunks)

    def _connect_locked(self) -> None:
        sock = socket.create_connection(self.server_addr, timeout=10.0)
        sock.settimeout(1.0)
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.sock = sock

    def _reconnect_locked(self) -> None:
        self._close_socket_locked()
        if self._stop.is_set():
            return
        self._connect_locked()

    def _close_socket_locked(self) -> None:
        if self.sock is None:
            return
        try:
            self.sock.close()
        except OSError:
            pass
        self.sock = None
