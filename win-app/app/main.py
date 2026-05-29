from __future__ import annotations

import argparse
import os
import threading
import time
from dataclasses import dataclass
from typing import Callable, Optional, Sequence

from .common import MetricsRegistry, cfg_get, cfg_resolve, load_yaml_config
from .executor import AimContext, DryRunExecutor, ExecutorLimits, WindowsSendInputExecutor
from .hotkey import is_pressed, parse_hotkey
from .protocol import ControlPacket, now_ns
from .transport import TcpClient, UdpClient


def _resolve_path(value: Optional[str], config_path: Optional[str]) -> Optional[str]:
    """Resolve a config-derived path against the YAML file's parent directory.
    Mirrors `yolo-server/server/main.py:_resolve_path`.
    """
    if not value:
        return value
    if os.path.isabs(value):
        return value
    if not config_path:
        return value
    return os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(config_path)), value))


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


@dataclass(slots=True)
class RunConfig:
    """All knobs needed to start one client session.

    The CLI builds this from argparse + YAML; the GUI builds it directly
    from form fields. Keeping it as a plain dataclass lets `run()` stay
    UI-agnostic.
    """

    server: str
    video_port: int
    control_port: int
    protocol: str = "tcp"
    fps: float = 30.0
    jpeg_quality: int = 72
    roi: Optional[tuple[int, int, int, int]] = None
    # Capture backend selector. "dxgi" = bettercam -> mss -> PIL (current
    # default). "native_dxgi" = self-controlled IDXGIOutputDuplication
    # (app.dxgi_native) with the same chain as fallback. Anything else is
    # treated as "dxgi".
    capture_method: str = "dxgi"
    # Which DXGI output (monitor) the native backend duplicates; 0 = primary.
    capture_output_index: int = 0
    execute: bool = False
    max_dx: float = 256.0
    max_dy: float = 256.0
    max_rate: float = 18000.0
    deadzone_px: float = 1.0
    max_predict_age_ms: float = 40.0
    watchdog_ms: float = 100.0
    max_control_age_ms: float = 120.0
    metrics_interval_s: float = 2.0
    hotkey: Optional[str] = "right_mouse"
    # QUIC fields — honored only when protocol == "quic".
    quic_server_name: Optional[str] = None
    quic_ca_file: Optional[str] = None
    quic_insecure: bool = False
    quic_max_datagram_size: int = 1100


LogFn = Callable[[str], None]


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Windows vision-control client")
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
    parser.add_argument(
        "--capture-method",
        choices=("dxgi", "native_dxgi"),
        help="capture backend: dxgi (bettercam->mss->PIL) or native_dxgi (own DXGI duplication)",
    )
    parser.add_argument(
        "--capture-output-index", type=int,
        help="DXGI output (monitor) index for native_dxgi; 0 = primary",
    )
    parser.add_argument("--execute", action="store_true", default=None, help="move the mouse with SendInput")
    parser.add_argument("--max-dx", type=float)
    parser.add_argument("--max-dy", type=float)
    parser.add_argument("--max-rate", type=float, help="px/s rate limit")
    parser.add_argument(
        "--max-predict-age-ms",
        type=float,
        help="max age of last keypoint before predicted_x/y is abandoned and cursor halts",
    )
    parser.add_argument("--watchdog-ms", type=float)
    parser.add_argument("--max-control-age-ms", type=float)
    parser.add_argument("--metrics-interval-s", type=float)
    parser.add_argument(
        "--hotkey",
        help=(
            "hold-to-aim key (name like 'right_mouse'/'shift'/'f6', decimal/"
            "0x.. VK code, or 'none' for always-on). Default: right_mouse."
        ),
    )
    return parser.parse_args(argv)


def build_run_config(raw: argparse.Namespace) -> RunConfig:
    config = load_yaml_config(raw.config)
    protocol = cfg_resolve(raw.protocol, config, "network.protocol", "quic")
    if protocol not in ("udp", "tcp", "quic"):
        print(f"[config] network.protocol={protocol!r} is not implemented; using QUIC")
        protocol = "quic"
    codec = cfg_get(config, "encode.codec", "jpeg")
    if codec not in (None, "jpeg"):
        print(f"[config] encode.codec={codec!r} is not implemented; using JPEG")
    executor_type = cfg_get(config, "executor.type", "dry_run")
    if executor_type not in (None, "dry_run", "sendinput"):
        print(f"[config] executor.type={executor_type!r} is not implemented; using dry-run")
    execute_from_config = executor_type == "sendinput"

    roi_raw = cfg_resolve(raw.roi, config, "capture.roi", None)
    roi: Optional[tuple[int, int, int, int]]
    if roi_raw is None:
        roi = None
    else:
        roi = (int(roi_raw[0]), int(roi_raw[1]), int(roi_raw[2]), int(roi_raw[3]))

    capture_method = cfg_resolve(raw.capture_method, config, "capture.method", "dxgi")
    if capture_method not in ("dxgi", "native_dxgi"):
        print(f"[config] capture.method={capture_method!r} is not implemented; using dxgi")
        capture_method = "dxgi"

    return RunConfig(
        server=cfg_resolve(raw.server, config, "network.server_ip", "127.0.0.1"),
        video_port=int(cfg_resolve(raw.video_port, config, "network.video_port", 5000)),
        control_port=int(cfg_resolve(raw.control_port, config, "network.control_port", 5001)),
        protocol=protocol,
        fps=float(cfg_resolve(raw.fps, config, "capture.fps", 30.0)),
        jpeg_quality=int(cfg_resolve(raw.jpeg_quality, config, "encode.jpeg_quality", 72)),
        roi=roi,
        capture_method=capture_method,
        capture_output_index=int(
            cfg_resolve(raw.capture_output_index, config, "capture.output_index", 0)
        ),
        execute=bool(raw.execute if raw.execute is not None else execute_from_config),
        max_dx=float(cfg_resolve(raw.max_dx, config, "executor.max_dx", 256.0)),
        max_dy=float(cfg_resolve(raw.max_dy, config, "executor.max_dy", 256.0)),
        max_rate=float(cfg_resolve(raw.max_rate, config, "executor.max_rate_px_per_s", 18000.0)),
        deadzone_px=float(cfg_get(config, "executor.deadzone_px", 1.0)),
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
        hotkey=cfg_resolve(raw.hotkey, config, "executor.hotkey", "right_mouse"),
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


def run(
    cfg: RunConfig,
    stop_event: Optional[threading.Event] = None,
    log: LogFn = print,
) -> None:
    """The capture → send → control → execute loop. Returns when stop_event
    is set, on KeyboardInterrupt, or on fatal error.

    All status messages go through `log` so the GUI can tail them; the CLI
    just passes `print`. `stop_event` is checked once per loop iteration.
    """
    from .capture import Roi, WindowsCapture

    if stop_event is None:
        stop_event = threading.Event()

    roi = Roi(*cfg.roi) if cfg.roi else None
    capture = WindowsCapture(
        roi=roi,
        jpeg_quality=cfg.jpeg_quality,
        use_native=cfg.capture_method == "native_dxgi",
        native_output_index=cfg.capture_output_index,
    )
    if cfg.protocol == "quic":
        from .transport_quic import QuicClient

        transport = QuicClient(
            cfg.server,
            cfg.video_port,
            cfg.control_port,
            server_name=cfg.quic_server_name or cfg.server,
            ca_file=cfg.quic_ca_file,
            insecure=cfg.quic_insecure,
            max_datagram_size=cfg.quic_max_datagram_size,
        )
    else:
        transport_cls = TcpClient if cfg.protocol == "tcp" else UdpClient
        transport = transport_cls(cfg.server, cfg.video_port, cfg.control_port)
    limits = ExecutorLimits(
        max_dx=cfg.max_dx,
        max_dy=cfg.max_dy,
        max_rate_px_per_s=cfg.max_rate,
        deadzone_px=cfg.deadzone_px,
        max_predict_age_ms=cfg.max_predict_age_ms,
    )
    executor = WindowsSendInputExecutor(limits) if cfg.execute else DryRunExecutor()
    metrics = MetricsRegistry(CLIENT_METRICS)
    frame_period = 1.0 / max(cfg.fps, 1.0)
    last_applied_frame = -1
    output_active = False
    next_metrics_log_s = time.perf_counter() + cfg.metrics_interval_s

    try:
        hotkey_vk = parse_hotkey(cfg.hotkey)
    except ValueError as exc:
        log(f"[hotkey] {exc}")
        return
    hotkey_held_prev = False

    transport.start()
    hotkey_desc = "always-on" if hotkey_vk is None else f"hold {cfg.hotkey} (vk=0x{hotkey_vk:02X})"
    log(
        f"windows client → {cfg.server}:{cfg.video_port} "
        f"({cfg.protocol}, {'execute' if cfg.execute else 'dry-run'}, {hotkey_desc})"
    )
    try:
        while not stop_event.is_set():
            loop_start = time.perf_counter()
            packet = capture.capture()
            # head_x/head_y in the control reply live in the captured ROI's
            # pixel space (origin at ROI top-left). The executor needs this
            # offset + display scale to resolve them to absolute screen pixels
            # before steering the cursor.
            executor.set_aim_context(
                AimContext(roi_x=float(packet.roi_x), roi_y=float(packet.roi_y), scale=capture.scale)
            )
            send_ns = now_ns()
            packet.timestamp_client_send_ns = send_ns
            try:
                transport.send_video(packet)
            except (ValueError, OSError) as exc:
                log(f"drop frame {packet.frame_id}: {exc}")
            metrics.record_ns("capture_to_send", packet.timestamp_capture_ns, send_ns)
            metrics.record_ms("grab", capture.last_grab_ms)
            metrics.record_ms("encode", capture.last_encode_ms)

            hotkey_held = hotkey_vk is None or is_pressed(hotkey_vk)
            if hotkey_held != hotkey_held_prev:
                if hotkey_vk is not None:
                    log(f"[hotkey] {'engaged' if hotkey_held else 'released'}")
                if not hotkey_held:
                    # Drop rate-limit history so the next engagement starts fresh.
                    executor.stop()
                    output_active = False
                hotkey_held_prev = hotkey_held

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
                    stop_reason = _why_stop(control, now, cfg.max_control_age_ms)
                    if stop_reason is None and hotkey_held:
                        executor.apply(control)
                        applied = True
            else:
                last_ts = transport.last_control_ts_ns
                if last_ts != 0:
                    silence_ms = (now - last_ts) / 1_000_000.0
                    if silence_ms > cfg.watchdog_ms:
                        stop_reason = f"watchdog silence={silence_ms:.0f}ms"

            if applied:
                output_active = True
            elif stop_reason is not None:
                executor.stop()
                if output_active:
                    log(f"[stop] {stop_reason}")
                    output_active = False

            if cfg.metrics_interval_s > 0 and time.perf_counter() >= next_metrics_log_s:
                log(f"[client metrics] {metrics.format_line()}")
                next_metrics_log_s = time.perf_counter() + cfg.metrics_interval_s

            elapsed = time.perf_counter() - loop_start
            time.sleep(max(0.0, frame_period - elapsed))
    except KeyboardInterrupt:
        log("stopping windows client")
    finally:
        transport.close()
        log("[runner] transport closed")


def main() -> None:
    cfg = build_run_config(parse_args())
    run(cfg)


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
