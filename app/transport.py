from __future__ import annotations

import socket
import threading

from server.common import LatestSlot
from server.protocol import (
    ControlPacket,
    VideoPacket,
    decode_control,
    encode_video,
    now_ns,
    receive_tcp,
    send_tcp,
)


class RemoteControls:
    """All remote protocols publish validated replies through one latest-only slot."""

    def __init__(self):
        self._control_slot: LatestSlot[ControlPacket] = LatestSlot()
        self.last_control_ts_ns = 0

    def _receive_control(self, data):
        try:
            control = decode_control(data)
        except ValueError as exc:
            print(f"drop invalid control packet: {exc}")
            return
        self.last_control_ts_ns = now_ns()
        self._control_slot.put(control)

    def get_control(self, timeout: float) -> ControlPacket | None:
        return self._control_slot.get(timeout)


class UdpClient(RemoteControls):
    """UDP send + control receive. Latest control packet wins."""

    def __init__(self, server_host: str, video_port: int, control_port: int) -> None:
        self.server_addr = (server_host, video_port)
        self.video_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.video_sock.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 1 * 1024 * 1024)
        self.control_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.control_sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 1 * 1024 * 1024)
        try:
            self.control_sock.bind(("0.0.0.0", control_port))
        except OSError:
            self.video_sock.close()
            self.control_sock.close()
            raise
        self.control_sock.settimeout(0.25)
        super().__init__()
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

        if self._thread.ident is not None:
            self._thread.join(timeout=1.5)

    def send_video(self, packet: VideoPacket) -> None:
        self.video_sock.sendto(encode_video(packet), self.server_addr)

    def _receive_loop(self) -> None:
        while not self._stop.is_set():
            try:
                data, _ = self.control_sock.recvfrom(4096)
            except (TimeoutError, OSError):
                continue
            self._receive_control(data)


class TcpClient(RemoteControls):
    """Both directions use one connection. Reconnect on the next outgoing frame."""

    def __init__(self, server_host: str, video_port: int, control_port: int) -> None:
        del control_port  # TCP receives control packets on the same connection.
        self.server_addr = (server_host, video_port)
        self.sock: socket.socket | None = None
        self._sock_lock = threading.Condition()
        super().__init__()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._receive_loop, daemon=True, name="control-recv")
        with self._sock_lock:
            self._connect_locked()

    def start(self) -> None:
        self._thread.start()

    def close(self) -> None:
        self._stop.set()
        self._control_slot.close()
        with self._sock_lock:
            self._close_socket_locked()
            self._sock_lock.notify_all()

        if self._thread.ident is not None:
            self._thread.join(timeout=1.5)

    def send_video(self, packet: VideoPacket) -> None:
        data = encode_video(packet, max_packet_bytes=None)
        with self._sock_lock:
            if self.sock is None:
                self._connect_locked()
            assert self.sock is not None
            try:
                send_tcp(self.sock, data)
            except OSError:
                self._close_socket_locked()
                raise

    def _receive_loop(self) -> None:
        while not self._stop.is_set():
            with self._sock_lock:
                self._sock_lock.wait_for(lambda: self.sock is not None or self._stop.is_set())
                if self._stop.is_set():
                    return
                sock = self.sock
            try:
                data = receive_tcp(sock, self._stop)
            except OSError:
                with self._sock_lock:
                    if sock is self.sock and not self._stop.is_set():
                        self._close_socket_locked()
                continue
            if data is None:
                continue
            self._receive_control(data)

    def _connect_locked(self) -> None:
        sock = socket.create_connection(self.server_addr, timeout=2.0)
        sock.settimeout(1.0)
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.sock = sock
        self._sock_lock.notify()

    def _close_socket_locked(self) -> None:
        if self.sock is None:
            return
        try:
            try:
                self.sock.shutdown(socket.SHUT_RDWR)
            finally:
                self.sock.close()
        except OSError:
            pass
        self.sock = None
