from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Local UDP loopback test")
    parser.add_argument("--root", default=str(Path(__file__).resolve().parents[1]))
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--video-port", type=int, default=25200)
    parser.add_argument("--control-port", type=int, default=25201)
    parser.add_argument("--frames", type=int, default=5)
    parser.add_argument("--timeout-s", type=float, default=5.0)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    root = Path(args.root).resolve()
    server_dir = root / "yolo-server"
    client_dir = root / "win-app"
    log_path = Path("/tmp/yolo_loopback_server.log")

    with log_path.open("wb") as log:
        server = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "server.main",
                # Pin the protocol explicitly: the global default is now QUIC,
                # but this test's whole point is to exercise the UDP path.
                "--protocol",
                "udp",
                "--metrics-interval-s",
                "0",
                "--host",
                args.host,
                "--video-port",
                str(args.video_port),
                "--control-port",
                str(args.control_port),
            ],
            cwd=str(server_dir),
            stdout=log,
            stderr=subprocess.STDOUT,
        )

    try:
        time.sleep(0.8)
        sys.path.insert(0, str(client_dir))
        from app.protocol import VideoPacket, now_ns
        from app.transport import UdpClient

        client = UdpClient(args.host, args.video_port, args.control_port)
        client.start()
        received = []
        deadline = time.time() + args.timeout_s

        for frame_id in range(args.frames):
            ts = now_ns()
            packet = VideoPacket(
                frame_id=frame_id,
                timestamp_capture_ns=ts,
                timestamp_encode_ns=ts,
                timestamp_client_send_ns=now_ns(),
                width=640,
                height=480,
                roi_x=0,
                roi_y=0,
                roi_w=640,
                roi_h=480,
                codec="jpeg",
                payload=b"synthetic",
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
        print(received)
        if len(received) != args.frames:
            print(f"expected {args.frames} controls, got {len(received)}", file=sys.stderr)
            return 1
        if not all(mode == "track" and valid for _, mode, valid, *_ in received):
            print("expected all controls to be valid track packets", file=sys.stderr)
            return 1
        if not all(t == "head" for _, _, _, t, *_ in received):
            print("expected all controls to have target_type=head", file=sys.stderr)
            return 1
        for r in received:
            _, _, _, ttype, track_id, keypoint_valid, head_conf, hx, hy = r
            if not keypoint_valid:
                print(f"keypoint_valid must be true (frame {r[0]})", file=sys.stderr)
                return 1
            if head_conf <= 0.0:
                print(f"head_confidence must be > 0 (frame {r[0]}, got {head_conf})", file=sys.stderr)
                return 1
            if track_id <= 0:
                print(f"track_id must be a positive int (frame {r[0]}, got {track_id})", file=sys.stderr)
                return 1
            if hx == 0.0 and hy == 0.0:
                print(f"head_x/head_y must be nonzero (frame {r[0]})", file=sys.stderr)
                return 1
        return 0
    finally:
        server.terminate()
        try:
            server.wait(timeout=2)
        except subprocess.TimeoutExpired:
            server.kill()


if __name__ == "__main__":
    raise SystemExit(main())
