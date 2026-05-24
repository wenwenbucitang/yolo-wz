from __future__ import annotations

import argparse
import os
import time
from typing import Optional, Sequence

from .common import MetricsRegistry, cfg_get, cfg_resolve, load_yaml_config


def _resolve_path(value: Optional[str], config_path: Optional[str]) -> Optional[str]:
    """Resolve a config-derived path against the YAML file's parent directory.
    Mirrors `yolo-server/server/main.py:_resolve_path`. Absolute paths and CLI
    overrides are honored as-is; relative YAML values get re-rooted under the
    YAML file's directory so `--config ../configs/client_mac.yaml` works no
    matter where you run it from. Without a config file, cwd is used.
    """
    if not value:
        return value
    if os.path.isabs(value):
        return value
    if not config_path:
        return value
    return os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(config_path)), value))
from .executor import AimContext, DryRunExecutor, ExecutorLimits, QuartzExecutor
from .protocol import ControlPacket, now_ns
from .transport import TcpClient, UdpClient


def _build_transport(args):
    """Pick the right transport class. QUIC is loaded lazily so that aioquic
    is not required by import of `app.main` (config-smoke tests run without it).
    Falling back to TCP/UDP on a QUIC config error is intentionally disabled
    so a misconfigured QUIC client fails loudly rather than spraying UDP at
    the wrong port.
    """
    if args.protocol == "quic":
        from .transport_quic import QuicClient

        return QuicClient(
            args.server,
            args.video_port,
            args.control_port,
            server_name=args.quic_server_name or args.server,
            ca_file=args.quic_ca_file,
            insecure=bool(args.quic_insecure),
            max_datagram_size=args.quic_max_datagram_size,
        )
    transport_cls = TcpClient if args.protocol == "tcp" else UdpClient
    return transport_cls(args.server, args.video_port, args.control_port)


CLIENT_METRICS = (
    "capture_to_send",
    "grab",
    "encode",
    "rtt",
    "control_age",
    "end_to_end",
)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Mac vision-control client")
    parser.add_argument("--config", help="YAML config path; CLI values override it")
    parser.add_argument("--protocol", choices=("udp", "tcp", "quic"))
    parser.add_argument("--quic-server-name", help="SNI / cert CN for QUIC TLS (default: --server)")
    parser.add_argument("--quic-ca-file", help="PEM CA bundle to verify QUIC server cert")
    parser.add_argument(
        "--quic-insecure", action="store_true", default=None,
        help="accept the QUIC server's self-signed cert without verification (loopback only)",
    )
    parser.add_argument("--quic-max-datagram-size", type=int, help="QUIC DATAGRAM size limit (default: 1200)")
    parser.add_argument("--server")
    parser.add_argument("--video-port", type=int)
    parser.add_argument("--control-port", type=int)
    parser.add_argument("--fps", type=float)
    parser.add_argument("--jpeg-quality", type=int)
    parser.add_argument("--roi", nargs=4, type=int, metavar=("X", "Y", "W", "H"))
    parser.add_argument("--execute", action="store_true", default=None, help="move the mouse with Quartz")
    parser.add_argument("--no-execute", action="store_true", help="force dry-run even if config enables Quartz")
    parser.add_argument("--max-dx", type=float)
    parser.add_argument("--max-dy", type=float)
    parser.add_argument("--max-rate", type=float, help="px/s rate limit")
    parser.add_argument("--max-accel", type=float, help="px/s^2 acceleration limit")
    parser.add_argument("--follow-time-ms", type=float, help="cursor follow time constant")
    parser.add_argument("--watchdog-ms", type=float)
    parser.add_argument("--max-control-age-ms", type=float)
    parser.add_argument("--metrics-interval-s", type=float)
    return parser.parse_args(argv)


def build_effective_args(raw: argparse.Namespace) -> argparse.Namespace:
    config = load_yaml_config(raw.config)
    protocol = cfg_resolve(raw.protocol, config, "network.protocol", "quic")
    if protocol not in ("udp", "tcp", "quic"):
        print(f"[config] network.protocol={protocol!r} is not implemented; using QUIC")
        protocol = "quic"
    codec = cfg_get(config, "encode.codec", "jpeg")
    if codec not in (None, "jpeg"):
        print(f"[config] encode.codec={codec!r} is not implemented; using JPEG")
    executor_type = cfg_get(config, "executor.type", "dry_run")
    if executor_type not in (None, "dry_run", "quartz"):
        print(f"[config] executor.type={executor_type!r} is not implemented; using dry-run")
    execute_from_config = executor_type == "quartz"

    return argparse.Namespace(
        config=raw.config,
        protocol=protocol,
        server=cfg_resolve(raw.server, config, "network.server_ip", "127.0.0.1"),
        video_port=int(cfg_resolve(raw.video_port, config, "network.video_port", 5000)),
        control_port=int(cfg_resolve(raw.control_port, config, "network.control_port", 5001)),
        fps=float(cfg_resolve(raw.fps, config, "capture.fps", 30.0)),
        jpeg_quality=int(cfg_resolve(raw.jpeg_quality, config, "encode.jpeg_quality", 72)),
        roi=cfg_resolve(raw.roi, config, "capture.roi", None),
        execute=bool(False if raw.no_execute else raw.execute if raw.execute is not None else execute_from_config),
        max_dx=float(cfg_resolve(raw.max_dx, config, "executor.max_dx", 64.0)),
        max_dy=float(cfg_resolve(raw.max_dy, config, "executor.max_dy", 64.0)),
        max_rate=float(cfg_resolve(raw.max_rate, config, "executor.max_rate_px_per_s", 9000.0)),
        max_accel=float(
            cfg_resolve(raw.max_accel, config, "executor.max_accel_px_per_s2", 120000.0)
        ),
        follow_time_s=float(
            cfg_resolve(raw.follow_time_ms, config, "executor.follow_time_ms", 35.0)
        ) / 1000.0,
        deadzone_px=float(cfg_get(config, "executor.deadzone_px", 1.0)),
        watchdog_ms=float(cfg_resolve(raw.watchdog_ms, config, "executor.watchdog_ms", 100.0)),
        max_control_age_ms=float(
            cfg_resolve(raw.max_control_age_ms, config, "executor.max_control_age_ms", 120.0)
        ),
        metrics_interval_s=float(
            cfg_resolve(raw.metrics_interval_s, config, "metrics.interval_s", 2.0)
        ),
        quic_server_name=cfg_resolve(raw.quic_server_name, config, "quic.server_name", None),
        quic_ca_file=_resolve_path(
            cfg_resolve(raw.quic_ca_file, config, "quic.ca_file", None), raw.config
        ),
        quic_insecure=bool(
            cfg_resolve(raw.quic_insecure, config, "quic.insecure", False)
        ),
        quic_max_datagram_size=int(
            cfg_resolve(raw.quic_max_datagram_size, config, "quic.max_datagram_size", 1100)
        ),
    )


def main() -> None:
    from .capture import MacCapture, Roi

    args = build_effective_args(parse_args())
    roi = Roi(*args.roi) if args.roi else None
    capture = MacCapture(roi=roi, jpeg_quality=args.jpeg_quality)
    transport = _build_transport(args)
    limits = ExecutorLimits(
        max_dx=args.max_dx,
        max_dy=args.max_dy,
        max_rate_px_per_s=args.max_rate,
        max_accel_px_per_s2=args.max_accel,
        follow_time_s=args.follow_time_s,
        deadzone_px=args.deadzone_px,
    )
    executor = QuartzExecutor(limits) if args.execute else DryRunExecutor()
    metrics = MetricsRegistry(CLIENT_METRICS)
    frame_period = 1.0 / max(args.fps, 1.0)
    last_applied_frame = -1
    output_active = False
    next_metrics_log_s = time.perf_counter() + args.metrics_interval_s

    transport.start()
    print(
        f"mac client → {args.server}:{args.video_port} "
        f"({args.protocol}, {'execute' if args.execute else 'dry-run'})"
    )
    try:
        while True:
            loop_start = time.perf_counter()
            packet = capture.capture()
            # head_x/head_y in the control reply live in the captured ROI's
            # native-pixel space (origin at ROI top-left). The executor needs
            # this offset + display scale to resolve them to absolute screen
            # points before steering the cursor.
            executor.set_aim_context(
                AimContext(roi_x=float(packet.roi_x), roi_y=float(packet.roi_y), scale=capture.scale)
            )
            send_ns = now_ns()
            packet.timestamp_client_send_ns = send_ns
            try:
                transport.send_video(packet)
            except (ValueError, OSError) as exc:
                print(f"drop frame {packet.frame_id}: {exc}")
            metrics.record_ns("capture_to_send", packet.timestamp_capture_ns, send_ns)
            metrics.record_ms("grab", capture.last_grab_ms)
            metrics.record_ms("encode", capture.last_encode_ms)

            control = transport.pop_control()
            now = now_ns()
            applied = False
            stop_reason: Optional[str] = None

            if control is not None:
                _record_rtt(metrics, control, now)
                if control.frame_id <= last_applied_frame:
                    # Replayed / reordered packet — ignore; do not disturb output.
                    pass
                else:
                    last_applied_frame = control.frame_id
                    stop_reason = _why_stop(control, now, args.max_control_age_ms)
                    if stop_reason is None:
                        executor.apply(control)
                        applied = True
            else:
                last_ts = transport.last_control_ts_ns
                if last_ts != 0:
                    silence_ms = (now - last_ts) / 1_000_000.0
                    if silence_ms > args.watchdog_ms:
                        stop_reason = f"watchdog silence={silence_ms:.0f}ms"

            if applied:
                output_active = True
            elif stop_reason is not None:
                executor.stop()
                if output_active:
                    print(f"[stop] {stop_reason}")
                    output_active = False

            if args.metrics_interval_s > 0 and time.perf_counter() >= next_metrics_log_s:
                print(f"[client metrics] {metrics.format_line()}")
                next_metrics_log_s = time.perf_counter() + args.metrics_interval_s

            elapsed = time.perf_counter() - loop_start
            time.sleep(max(0.0, frame_period - elapsed))
    except KeyboardInterrupt:
        print("stopping mac client")
    finally:
        transport.close()


def _why_stop(control: ControlPacket, now_ns_value: int, max_age_ms: float) -> Optional[str]:
    """Returns a reason string when the executor should stop, else None."""
    if not control.valid:
        return f"valid=false frame={control.frame_id}"
    if control.mode == "stop":
        return f"mode=stop frame={control.frame_id}"
    if control.mode == "lost":
        return f"mode=lost frame={control.frame_id}"
    if control.mode != "track":
        return f"mode={control.mode} frame={control.frame_id}"
    if control.timestamp_server_send_ns:
        age_ms = (now_ns_value - control.timestamp_server_send_ns) / 1_000_000.0
        if age_ms > max_age_ms:
            return f"stale age={age_ms:.1f}ms frame={control.frame_id}"
    return None


def _record_rtt(metrics: MetricsRegistry, control: ControlPacket, now_ns_value: int) -> None:
    if control.timestamp_capture_ns:
        metrics.record_ns("end_to_end", control.timestamp_capture_ns, now_ns_value)
    if control.timestamp_server_send_ns:
        metrics.record_ns("control_age", control.timestamp_server_send_ns, now_ns_value)
    if control.timestamp_server_recv_ns and control.timestamp_capture_ns:
        metrics.record_ns("rtt", control.timestamp_capture_ns, now_ns_value)


if __name__ == "__main__":
    main()
