"""Run a synthetic local client/server round trip without desktop access."""

import argparse
import socket
import subprocess
import sys
import threading
from contextlib import closing
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.transport import TcpClient, UdpClient
from app.transport_quic import QuicClient
from server.protocol import VideoPacket, now_ns

ROOT = Path(__file__).resolve().parents[1]
CLIENTS = {"udp": UdpClient, "tcp": TcpClient, "quic": QuicClient}
HOST = "127.0.0.1"


def check(protocol, args):
    quic = protocol == "quic"
    if quic and not (args.cert.is_file() and args.key.is_file()):
        raise FileNotFoundError("Run python tools/generate_quic_cert.py first")
    kind = socket.SOCK_STREAM if protocol == "tcp" else socket.SOCK_DGRAM
    with socket.socket(type=kind) as video, socket.socket(type=socket.SOCK_DGRAM) as control:
        video.bind((HOST, args.video_port))
        control.bind((HOST, args.control_port))
        port, reply_port = video.getsockname()[1], control.getsockname()[1]
    cmd = [
        sys.executable,
        "-u",
        "-m",
        "server.main",
        "--synthetic",
        "--protocol",
        protocol,
        "--host",
        HOST,
        "--video-port",
        str(port),
        "--control-port",
        str(reply_port),
        "--metrics-interval-s",
        "0",
    ]
    if quic:
        cmd.extend(["--quic-cert", str(args.cert.resolve()), "--quic-key", str(args.key.resolve())])
    with subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT) as server:
        ready = threading.Event()

        def read_log():
            for line in server.stdout:
                if b"server listening on " in line:
                    ready.set()
                if args.verbose or not ready.is_set():
                    print(line.decode(errors="replace").rstrip())

        reader = threading.Thread(target=read_log, daemon=True)
        reader.start()
        try:
            if not ready.wait(args.timeout_s):
                raise TimeoutError(f"{protocol} server failed to start")
            options = {"ca_file": str(args.cert.resolve())} if quic else {}
            with closing(CLIENTS[protocol](HOST, port, reply_port, **options)) as client:
                client.start()
                # A multi-datagram payload exercises QUIC fragmentation and reassembly.
                body = b"\xff\xd8\xff" + b"A" * 3000 + b"\xff\xd9"
                for fid in range(1, args.frames + 1):
                    ts = now_ns()
                    client.send_video(
                        VideoPacket(fid, ts, ts, ts, 640, 480, 0, 0, 640, 480, "jpeg", body)
                    )
                    reply = client.get_control(args.timeout_s)
                    if not (
                        reply
                        and reply.frame_id == fid
                        and reply.valid
                        and reply.mode == "track"
                        and reply.target_type == "head"
                        and reply.track_id > 0
                        and reply.keypoint_valid
                        and reply.head_confidence > 0
                        and (reply.head_x or reply.head_y)
                    ):
                        raise AssertionError(f"{protocol} frame {fid}: {reply}")
            print(f"{protocol} loopback ok · {args.frames} replies")
        finally:
            server.terminate()
            try:
                server.wait(timeout=3)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait()
            reader.join(2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", choices=[*CLIENTS, "all"], default="udp")
    parser.add_argument("--video-port", "--port", type=int, default=0)
    parser.add_argument("--control-port", type=int, default=0)
    parser.add_argument("--frames", type=int, default=5)
    parser.add_argument("--timeout-s", type=float, default=10)
    parser.add_argument("--cert", type=Path, default=ROOT / "configs/certs/server.pem")
    parser.add_argument("--key", type=Path, default=ROOT / "configs/certs/server.key")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()
    if args.frames < 1 or args.timeout_s <= 0:
        parser.error("frames and timeout must be positive")
    for protocol in CLIENTS if args.protocol == "all" else [args.protocol]:
        check(protocol, args)


if __name__ == "__main__":
    main()
