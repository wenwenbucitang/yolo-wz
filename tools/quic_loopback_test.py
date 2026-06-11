"""QUIC loopback test: server + client over 127.0.0.1, end-to-end.

Covers:
  - handshake completes (HELLO → HELLO_OK)
  - video frame DATAGRAM chunking + server-side reassembly
  - control DATAGRAM round-trip
  - the head-keypoint contract is preserved across the new transport:
    every reply carries target_type='head', keypoint_valid=True,
    nonzero head_x/head_y, and a positive track_id. **No regression to
    bbox-center control** must be tolerated.

This test deliberately exercises a multi-chunk frame (3KB synthetic JPEG body
under default 1200-byte MTU) so the reassembler is on the critical path.
"""
from __future__ import annotations

import argparse
import os
import socket
import subprocess
import sys
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Local QUIC loopback test")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=0, help="0 = pick a free port automatically")
    parser.add_argument("--frames", type=int, default=4)
    parser.add_argument("--timeout-s", type=float, default=10.0)
    parser.add_argument("--cert", default=str(ROOT / "configs/certs/server.pem"))
    parser.add_argument("--key", default=str(ROOT / "configs/certs/server.key"))
    parser.add_argument("--keep-server-log", action="store_true")
    return parser.parse_args()


def _free_udp_port(host: str) -> int:
    """Bind a transient UDP socket, read back the OS-assigned port, return it."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        sock.bind((host, 0))
        return sock.getsockname()[1]
    finally:
        sock.close()


def main() -> int:
    args = parse_args()
    port = args.port or _free_udp_port(args.host)
    server_dir = ROOT / "yolo-server"
    client_dir = ROOT / "win-app"
    log_path = Path("/tmp/yolo_quic_loopback_server.log")

    if not Path(args.cert).is_file() or not Path(args.key).is_file():
        print(
            f"missing QUIC cert/key at {args.cert} / {args.key}. "
            f"Run `python3 tools/generate_quic_cert.py`.",
            file=sys.stderr,
        )
        return 1

    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"

    with log_path.open("wb") as log:
        server = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "server.main",
                "--protocol", "quic",
                "--host", args.host,
                "--video-port", str(port),
                "--quic-cert", args.cert,
                "--quic-key", args.key,
                "--metrics-interval-s", "0",
            ],
            cwd=str(server_dir),
            stdout=log,
            stderr=subprocess.STDOUT,
            env=env,
        )

    received: list[tuple] = []
    try:
        # Server cold-start time. QUIC adds TLS handshake overhead; give it room.
        time.sleep(2.0)
        sys.path.insert(0, str(client_dir))
        from app.protocol import VideoPacket, now_ns
        from app.transport_quic import QuicClient

        client = QuicClient(
            args.host,
            port,
            port,
            server_name=args.host,
            insecure=True,
            handshake_timeout_s=5.0,
        )
        client.start()

        deadline = time.time() + args.timeout_s
        # Use a >MTU synthetic payload so we actually exercise chunking.
        synthetic_payload = b"\xff\xd8\xff" + (b"A" * 3000) + b"\xff\xd9"

        for frame_id in range(args.frames):
            ts = now_ns()
            packet = VideoPacket(
                frame_id=frame_id + 1,
                timestamp_capture_ns=ts,
                timestamp_encode_ns=ts,
                timestamp_client_send_ns=now_ns(),
                width=640, height=480,
                roi_x=0, roi_y=0, roi_w=640, roi_h=480,
                codec="jpeg", payload=synthetic_payload,
            )
            client.send_video(packet)

            while time.time() < deadline:
                control = client.pop_control()
                if control is not None:
                    received.append(
                        (
                            control.frame_id,
                            control.mode,
                            control.valid,
                            control.target_type,
                            control.track_id,
                            control.keypoint_valid,
                            control.head_confidence,
                            control.head_x,
                            control.head_y,
                        )
                    )
                    break
                time.sleep(0.02)
            else:
                break

        client.close()

        if len(received) != args.frames:
            print(f"expected {args.frames} controls, got {len(received)}: {received}", file=sys.stderr)
            return 1

        for r in received:
            fid, mode, valid, ttype, track_id, keypoint_valid, head_conf, hx, hy = r
            if ttype != "head":
                print(f"target_type regressed (frame {fid}): got {ttype!r}", file=sys.stderr)
                return 1
            if mode != "track" or not valid:
                print(f"expected mode=track/valid=True (frame {fid}): {r}", file=sys.stderr)
                return 1
            if not keypoint_valid:
                print(f"keypoint_valid must be true (frame {fid})", file=sys.stderr)
                return 1
            if head_conf <= 0.0:
                print(f"head_confidence must be > 0 (frame {fid}): {head_conf}", file=sys.stderr)
                return 1
            if track_id <= 0:
                print(f"track_id must be positive (frame {fid}): {track_id}", file=sys.stderr)
                return 1
            if hx == 0.0 and hy == 0.0:
                print(f"head_x/head_y must be nonzero (frame {fid})", file=sys.stderr)
                return 1

        print(f"quic loopback ok: {len(received)} controls round-tripped over QUIC DATAGRAM")
        return 0
    finally:
        server.terminate()
        try:
            server.wait(timeout=3)
        except subprocess.TimeoutExpired:
            server.kill()
        if not args.keep_server_log:
            try:
                log_path.unlink()
            except FileNotFoundError:
                pass


if __name__ == "__main__":
    raise SystemExit(main())
