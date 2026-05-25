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
from .executor import AimContext, CxxExecutor, DryRunExecutor, ExecutorLimits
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
    # rtt is now(client) - capture(client): same clock, real end-to-end
    # (capture → server → response back).
    "rtt",
    # server_processing_ms = server_send - server_recv from ControlPacket.
    # Both timestamps are the server's wall clock, so the subtraction is
    # clock-skew-free; it mirrors the server's own `server_total` metric.
    "server_processing_ms",
    # network_rtt_ms = rtt - server_processing_ms = pure two-way network
    # cost (capture→server send + server→client send), independent of
    # how out-of-sync the two wall clocks are. This is the number to
    # watch for "is the WAN slow right now".
    "network_rtt_ms",
    # Deliberately removed:
    #   - "control_age": was now(client) - server_send(server), cross-clock
    #     and dominated by NTP skew on a public-internet deployment.
    #   - "end_to_end":  duplicated `rtt` exactly (same formula).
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
    parser.add_argument("--execute", action="store_true", default=None, help="move the mouse with the C++ executor")
    parser.add_argument("--no-execute", action="store_true", help="force dry-run even if config enables the C++ executor")
    parser.add_argument("--max-dx", type=float)
    parser.add_argument("--max-dy", type=float)
    parser.add_argument("--max-rate", type=float, help="px/s rate limit")
    parser.add_argument(
        "--movement-path",
        choices=("direct", "linear", "exponential", "adaptive"),
        help="native executor movement shaping mode",
    )
    parser.add_argument(
        "--movement-strength",
        type=float,
        help="movement multiplier for non-direct paths; 1.0 preserves raw dx/dy",
    )
    parser.add_argument("--exponential-power", type=float)
    parser.add_argument("--adaptive-threshold-px", type=float)
    parser.add_argument("--ema-smoothing", action="store_true", default=None)
    parser.add_argument("--no-ema-smoothing", action="store_true")
    parser.add_argument("--ema-alpha", type=float)
    parser.add_argument(
        "--max-predict-age-ms",
        type=float,
        help="kept for config compatibility; prediction gating remains server-side",
    )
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
    if executor_type not in (None, "dry_run", "cxx", "cpp", "quartz"):
        print(f"[config] executor.type={executor_type!r} is not implemented; using dry-run")
    execute_from_config = executor_type in ("cxx", "cpp", "quartz")
    movement_path = str(
        cfg_resolve(raw.movement_path, config, "executor.movement_path", "direct")
    ).lower()
    if movement_path not in ("direct", "linear", "exponential", "adaptive"):
        print(f"[config] executor.movement_path={movement_path!r} is not implemented; using direct")
        movement_path = "direct"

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
        max_dx=float(cfg_resolve(raw.max_dx, config, "executor.max_dx", 256.0)),
        max_dy=float(cfg_resolve(raw.max_dy, config, "executor.max_dy", 256.0)),
        max_rate=float(cfg_resolve(raw.max_rate, config, "executor.max_rate_px_per_s", 18000.0)),
        deadzone_px=float(cfg_get(config, "executor.deadzone_px", 1.0)),
        movement_path=movement_path,
        movement_strength=float(
            cfg_resolve(raw.movement_strength, config, "executor.movement_strength", 1.0)
        ),
        exponential_power=float(
            cfg_resolve(raw.exponential_power, config, "executor.exponential_power", 2.0)
        ),
        adaptive_threshold_px=float(
            cfg_resolve(raw.adaptive_threshold_px, config, "executor.adaptive_threshold_px", 100.0)
        ),
        ema_smoothing=bool(
            False if raw.no_ema_smoothing else cfg_resolve(
                raw.ema_smoothing, config, "executor.ema_smoothing", False
            )
        ),
        ema_alpha=float(cfg_resolve(raw.ema_alpha, config, "executor.ema_alpha", 0.5)),
        max_predict_age_ms=float(
            cfg_resolve(raw.max_predict_age_ms, config, "executor.max_predict_age_ms", 40.0)
        ),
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
        deadzone_px=args.deadzone_px,
        max_predict_age_ms=args.max_predict_age_ms,
        movement_path=args.movement_path,
        movement_strength=args.movement_strength,
        exponential_power=args.exponential_power,
        adaptive_threshold_px=args.adaptive_threshold_px,
        ema_smoothing=args.ema_smoothing,
        ema_alpha=args.ema_alpha,
    )
    executor = CxxExecutor(limits) if args.execute else DryRunExecutor()
    metrics = MetricsRegistry(CLIENT_METRICS)
    frame_period = 1.0 / max(args.fps, 1.0)
    last_applied_frame = -1
    output_active = False
    next_metrics_log_s = time.perf_counter() + args.metrics_interval_s

    transport.start()
    print(
        f"mac client → {args.server}:{args.video_port} "
        f"({args.protocol}, {'execute-c++' if args.execute else 'dry-run'})"
    )
    try:
        while True:
            loop_start = time.perf_counter()
            packet = capture.capture()
            # Server dx/dy is expressed in the captured frame's native pixels.
            # The C++ executor needs the display scale to convert it to Quartz
            # points before posting the mouse event.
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
        close_executor = getattr(executor, "close", None)
        if close_executor is not None:
            close_executor()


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
    # Staleness must stay on the client wall clock. The previous formula
    # `now - timestamp_server_send_ns` mixed client and server clocks; on a
    # cross-public-internet link with two unsynchronised wall clocks (which
    # is the default state) it would silently classify every packet as
    # "stale" the moment the skew exceeded max_age_ms and freeze the cursor.
    # `now - capture_ns` is the age of the underlying frame from the client's
    # own point of view — it answers "how late is the cursor about to be
    # corrected for what the camera saw?", which is the question max_age_ms
    # is actually trying to bound.
    if control.timestamp_capture_ns:
        age_ms = (now_ns_value - control.timestamp_capture_ns) / 1_000_000.0
        if age_ms > max_age_ms:
            return f"stale age={age_ms:.1f}ms frame={control.frame_id}"
    return None


def _record_rtt(metrics: MetricsRegistry, control: ControlPacket, now_ns_value: int) -> None:
    """Publish round-trip metrics WITHOUT any cross-machine subtraction.

    Three numbers come out of this:
      * `rtt`                 = now(client) − capture_ns(client). Same clock,
                                so it's the true end-to-end the user feels.
      * `server_processing_ms`= server_send − server_recv, read straight from
                                the control packet. Both timestamps are the
                                server's wall clock, so it's clock-skew-free.
      * `network_rtt_ms`      = rtt − server_processing. What's left after
                                subtracting server-side work is pure WAN
                                round-trip — the number that actually moves
                                when the network gets slower or faster.
    """
    if not control.timestamp_capture_ns:
        return
    rtt_ns = now_ns_value - control.timestamp_capture_ns
    if rtt_ns <= 0:
        return
    metrics.record_ns("rtt", 0, rtt_ns)

    srv_proc_ns = control.timestamp_server_send_ns - control.timestamp_server_recv_ns
    if srv_proc_ns < 0 or control.timestamp_server_send_ns == 0 or control.timestamp_server_recv_ns == 0:
        return
    metrics.record_ns("server_processing_ms", 0, srv_proc_ns)

    net_rtt_ns = rtt_ns - srv_proc_ns
    if net_rtt_ns > 0:
        metrics.record_ns("network_rtt_ms", 0, net_rtt_ns)


if __name__ == "__main__":
    main()
