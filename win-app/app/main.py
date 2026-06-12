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
from .pacing import FramePacer, timer_resolution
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
    # ── Local in-process inference (本地直跑) ───────────────────────────
    # When True, the client builds yolo-server's detector/tracker/Kalman/PID
    # pipeline IN-PROCESS (app/local_pipeline.py) and skips the network
    # entirely; `server`/ports/`protocol` above are then only used as the
    # automatic REMOTE FALLBACK if local startup fails (missing torch/
    # ultralytics, missing weights, no yolo-server checkout, …).
    local_enabled: bool = False
    # Path to the server-side YAML (model/tracker/Kalman/PID tuning). None =
    # auto-discover the repo's configs/server.yaml next to this checkout.
    local_server_config: Optional[str] = None
    # Path to the yolo-server checkout. None = auto-discover the monorepo
    # sibling (<repo>/yolo-server) or an installed `server` package.
    local_server_dir: Optional[str] = None
    fps: float = 30.0
    jpeg_quality: int = 72
    # Frame codec into the pipeline. "auto" (default) = raw RGB24 when the
    # in-process local transport is active (no encode + no decode on the
    # latency-critical path, no JPEG artifacts on the keypoints), JPEG when
    # frames actually cross a wire. "jpeg"/"raw" force one or the other;
    # forced raw over a remote transport is rejected back to JPEG (a 640²
    # raw frame is ~1.2 MB — it would not survive the datagram path).
    codec: str = "auto"
    roi: Optional[tuple[int, int, int, int]] = None
    # Capture backend selector. "dxgi" = bettercam -> mss -> PIL (current
    # default). "native_dxgi" = self-controlled IDXGIOutputDuplication
    # (app.dxgi_native) with the same chain as fallback. Anything else is
    # treated as "dxgi".
    capture_method: str = "dxgi"
    # Which DXGI output (monitor) the native backend duplicates; 0 = primary.
    capture_output_index: int = 0
    # Opt-in WinMM global timer tick (ms) for the capture pacer. 0 = leave the
    # OS tick alone. Usually unnecessary on Python 3.11+ (high-res sleep already);
    # see app/pacing.py. The absolute-schedule pacer is always on regardless.
    timer_resolution_ms: int = 0
    execute: bool = False
    max_dx: float = 256.0
    max_dy: float = 256.0
    max_rate: float = 18000.0
    deadzone_px: float = 1.0
    # Coast window on server predictions after the last real keypoint. Fast
    # targets are exactly the ones that motion-blur their own keypoints, and
    # the server now EXTRAPOLATES its prediction along the target's velocity
    # during dropouts (bounded by its 260 px offset clamp), so following it
    # for ~7 frames keeps the cursor moving WITH the target through blur
    # bursts instead of freezing at 2.4 frames (the old 40 ms): 不丢失 first.
    max_predict_age_ms: float = 120.0
    # Follow shaping (see ExecutorLimits): aim at the server-smoothed point,
    # snap fast beyond snap_radius_px, converge exponentially inside it,
    # hysteresis deadzone at rest. Defaults keep lock-on speed while removing
    # cursor jitter and overshoot.
    aim_point: str = "auto"
    predict_trust_radius_px: float = 16.0
    predict_lead_trust_s: float = 0.04
    snap_radius_px: float = 64.0
    smooth_tau_ms: float = 28.0
    deadzone_exit_px: float = 3.0
    velocity_ff: float = 1.0
    ff_tau_ms: float = 40.0
    # Residual-age lead + inter-packet coast (see ExecutorLimits for the full
    # rationale): extrapolate the aim by the frame age the server's published
    # horizon did not cover, and keep micro-stepping between packets.
    max_extra_lead_ms: float = 80.0
    coast_max_ms: float = 80.0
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
    parser.add_argument(
        "--mode",
        choices=("local", "remote"),
        help=(
            "local = run the yolo-server pipeline in-process (no network; "
            "remote settings become the fallback). remote = classic "
            "client/server over --protocol. Default: config local.enabled"
        ),
    )
    parser.add_argument(
        "--local-server-config",
        help="server-side YAML for local mode (default: auto-discover configs/server.yaml)",
    )
    parser.add_argument(
        "--local-server-dir",
        help="yolo-server checkout for local mode (default: auto-discover the monorepo sibling)",
    )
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
    codec = cfg_get(config, "encode.codec", "auto")
    if codec not in (None, "auto", "jpeg", "raw"):
        print(f"[config] encode.codec={codec!r} is not implemented; using auto")
        codec = "auto"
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

    # --mode CLI > local.enabled YAML > default remote (False).
    if raw.mode is not None:
        local_enabled = raw.mode == "local"
    else:
        local_enabled = bool(cfg_get(config, "local.enabled", False))

    return RunConfig(
        server=cfg_resolve(raw.server, config, "network.server_ip", "127.0.0.1"),
        video_port=int(cfg_resolve(raw.video_port, config, "network.video_port", 5000)),
        control_port=int(cfg_resolve(raw.control_port, config, "network.control_port", 5001)),
        protocol=protocol,
        fps=float(cfg_resolve(raw.fps, config, "capture.fps", 30.0)),
        jpeg_quality=int(cfg_resolve(raw.jpeg_quality, config, "encode.jpeg_quality", 72)),
        codec=str(codec or "auto"),
        roi=roi,
        capture_method=capture_method,
        capture_output_index=int(
            cfg_resolve(raw.capture_output_index, config, "capture.output_index", 0)
        ),
        timer_resolution_ms=int(cfg_get(config, "capture.timer_resolution_ms", 0)),
        execute=bool(raw.execute if raw.execute is not None else execute_from_config),
        max_dx=float(cfg_resolve(raw.max_dx, config, "executor.max_dx", 256.0)),
        max_dy=float(cfg_resolve(raw.max_dy, config, "executor.max_dy", 256.0)),
        max_rate=float(cfg_resolve(raw.max_rate, config, "executor.max_rate_px_per_s", 18000.0)),
        deadzone_px=float(cfg_get(config, "executor.deadzone_px", 1.0)),
        max_predict_age_ms=float(
            cfg_resolve(raw.max_predict_age_ms, config, "executor.max_predict_age_ms", 120.0)
        ),
        aim_point=str(cfg_get(config, "executor.aim_point", "auto")),
        predict_trust_radius_px=float(
            cfg_get(config, "executor.predict_trust_radius_px", 16.0)
        ),
        predict_lead_trust_s=float(
            cfg_get(config, "executor.predict_lead_trust_s", 0.04)
        ),
        snap_radius_px=float(cfg_get(config, "executor.snap_radius_px", 64.0)),
        smooth_tau_ms=float(cfg_get(config, "executor.smooth_tau_ms", 28.0)),
        deadzone_exit_px=float(cfg_get(config, "executor.deadzone_exit_px", 3.0)),
        velocity_ff=float(cfg_get(config, "executor.velocity_ff", 1.0)),
        ff_tau_ms=float(cfg_get(config, "executor.ff_tau_ms", 40.0)),
        max_extra_lead_ms=float(cfg_get(config, "executor.max_extra_lead_ms", 80.0)),
        coast_max_ms=float(cfg_get(config, "executor.coast_max_ms", 80.0)),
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
        local_enabled=local_enabled,
        local_server_config=_resolve_path(
            cfg_resolve(raw.local_server_config, config, "local.server_config", None),
            raw.config,
        ),
        local_server_dir=_resolve_path(
            cfg_resolve(raw.local_server_dir, config, "local.server_dir", None),
            raw.config,
        ),
    )


def _create_transport(cfg: RunConfig, log: LogFn = print) -> tuple[object, str]:
    """Build the frame→control backend for this session.

    Returns ``(transport, description)``. Order of preference:

      1. ``cfg.local_enabled`` → in-process pipeline (app/local_pipeline.py):
         capture, inference, and execution all on this machine, zero network.
      2. Remote transport per ``cfg.protocol`` (quic/tcp/udp) — also the
         automatic FALLBACK when local startup fails for any reason (missing
         ultralytics/torch/weights/yolo-server, bad config…). 保留远程模式
         作为 fallback: the failure is logged and the session still comes up.

    All transports share one duck-typed surface (start / send_video /
    get_control / pop_control / last_control_ts_ns / close), so callers never
    branch on the mode again after this point.
    """
    if cfg.local_enabled:
        try:
            from . import local_pipeline

            transport = local_pipeline.build_local_transport(
                cfg.local_server_config,
                cfg.local_server_dir,
                log=log,
            )
            return transport, "local in-process pipeline"
        except Exception as exc:  # noqa: BLE001 — any init failure ⇒ remote fallback
            log(
                f"[local] in-process pipeline unavailable ({exc}); "
                f"falling back to remote {cfg.protocol} → {cfg.server}:{cfg.video_port}"
            )

    if cfg.protocol == "quic":
        from .transport_quic import QuicClient

        return (
            QuicClient(
                cfg.server,
                cfg.video_port,
                cfg.control_port,
                server_name=cfg.quic_server_name or cfg.server,
                ca_file=cfg.quic_ca_file,
                insecure=cfg.quic_insecure,
                max_datagram_size=cfg.quic_max_datagram_size,
            ),
            f"{cfg.server}:{cfg.video_port} (quic)",
        )
    transport_cls = TcpClient if cfg.protocol == "tcp" else UdpClient
    return (
        transport_cls(cfg.server, cfg.video_port, cfg.control_port),
        f"{cfg.server}:{cfg.video_port} ({cfg.protocol})",
    )


def run(
    cfg: RunConfig,
    stop_event: Optional[threading.Event] = None,
    log: LogFn = print,
) -> None:
    """Capture→send and control→execute, on two decoupled threads.

    Thread A (this thread): capture → encode → send, paced to `cfg.fps` by an
    absolute-schedule `FramePacer`. Thread B (`control-exec`): blocks on the
    transport for control packets and applies them to the executor the instant
    they arrive, instead of waiting for the next capture iteration — which is
    where control→cursor latency used to accrue (a packet landing just after a
    poll waited out the rest of the period plus the next capture+encode+send).
    The executor is owned exclusively by Thread B, so its rate-limit / freshness
    state stays single-threaded; Thread A only publishes the aim context (an
    atomic reference write, and the ROI is constant per session).

    All status messages go through `log` so the GUI can tail them; the CLI
    just passes `print`. Returns when stop_event is set, on KeyboardInterrupt,
    or on fatal error.
    """
    from .capture import Roi, WindowsCapture

    if stop_event is None:
        stop_event = threading.Event()

    roi = Roi(*cfg.roi) if cfg.roi else None
    # Transport FIRST: the effective codec depends on where frames go. Local
    # in-process pipeline → raw RGB24 (skip JPEG encode AND decode on the
    # critical path); any wire transport → JPEG. Forced raw over a remote
    # transport cannot fit the datagram budget — reject back to JPEG loudly.
    transport, transport_desc = _create_transport(cfg, log)
    is_local = bool(getattr(transport, "is_local", False))
    codec = cfg.codec if cfg.codec in ("auto", "jpeg", "raw") else "auto"
    if codec == "auto":
        effective_codec = "raw" if is_local else "jpeg"
    elif codec == "raw" and not is_local:
        log("[config] encode.codec=raw needs the local pipeline; using JPEG for the wire")
        effective_codec = "jpeg"
    else:
        effective_codec = codec
    if effective_codec == "raw":
        log("[capture] raw RGB24 frames into the in-process pipeline (JPEG stage bypassed)")
    capture = WindowsCapture(
        roi=roi,
        jpeg_quality=cfg.jpeg_quality,
        use_native=cfg.capture_method == "native_dxgi",
        native_output_index=cfg.capture_output_index,
        codec=effective_codec,
    )
    aim_point = cfg.aim_point if cfg.aim_point in ("auto", "head") else "auto"
    if cfg.aim_point not in ("auto", "head"):
        log(f"[config] executor.aim_point={cfg.aim_point!r} unknown; using 'auto'")
    limits = ExecutorLimits(
        max_dx=cfg.max_dx,
        max_dy=cfg.max_dy,
        max_rate_px_per_s=cfg.max_rate,
        deadzone_px=cfg.deadzone_px,
        max_predict_age_ms=cfg.max_predict_age_ms,
        aim_point=aim_point,
        predict_trust_radius_px=cfg.predict_trust_radius_px,
        predict_lead_trust_s=cfg.predict_lead_trust_s,
        snap_radius_px=cfg.snap_radius_px,
        smooth_tau_ms=cfg.smooth_tau_ms,
        deadzone_exit_px=cfg.deadzone_exit_px,
        velocity_ff=cfg.velocity_ff,
        ff_tau_ms=cfg.ff_tau_ms,
        max_extra_lead_ms=cfg.max_extra_lead_ms,
        # Coast must self-expire before the watchdog declares silence, or the
        # two would fight over a dead stream (coast walking, watchdog stopping).
        coast_max_ms=min(cfg.coast_max_ms, max(0.0, cfg.watchdog_ms - 10.0)),
    )
    executor = WindowsSendInputExecutor(limits) if cfg.execute else DryRunExecutor()
    metrics = MetricsRegistry(CLIENT_METRICS)
    frame_period = 1.0 / max(cfg.fps, 1.0)
    next_metrics_log_s = time.perf_counter() + cfg.metrics_interval_s

    try:
        hotkey_vk = parse_hotkey(cfg.hotkey)
    except ValueError as exc:
        log(f"[hotkey] {exc}")
        return

    transport.start()
    hotkey_desc = "always-on" if hotkey_vk is None else f"hold {cfg.hotkey} (vk=0x{hotkey_vk:02X})"
    log(
        f"windows client → {transport_desc} "
        f"({'execute' if cfg.execute else 'dry-run'}, {hotkey_desc})"
    )

    # Thread B: consumes control packets and owns the executor.
    control_loop = ControlLoop(
        executor,
        metrics,
        max_control_age_ms=cfg.max_control_age_ms,
        watchdog_ms=cfg.watchdog_ms,
        log=log,
        hotkey_logging=hotkey_vk is not None,
    )
    control_thread = threading.Thread(
        target=_control_exec_loop,
        args=(control_loop, transport, stop_event, hotkey_vk),
        name="control-exec",
        daemon=True,
    )
    control_thread.start()

    pacer = FramePacer(frame_period)
    try:
        # timer_resolution is a no-op unless cfg.timer_resolution_ms > 0 (see
        # app/pacing.py); the FramePacer is the real, always-on pacing fix.
        with timer_resolution(int(cfg.timer_resolution_ms)):
            while not stop_event.is_set():
                packet = capture.capture()
                # head_x/head_y in the control reply live in the captured ROI's
                # pixel space (origin at ROI top-left); the executor needs this
                # offset + display scale to resolve them to absolute screen
                # pixels. ROI is constant per session, so publishing it here for
                # Thread B to read is a benign atomic reference write.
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

                if cfg.metrics_interval_s > 0 and time.perf_counter() >= next_metrics_log_s:
                    log(f"[client metrics] {metrics.format_line()}")
                    next_metrics_log_s = time.perf_counter() + cfg.metrics_interval_s

                pacer.wait()
    except KeyboardInterrupt:
        log("stopping windows client")
    finally:
        stop_event.set()
        control_thread.join(timeout=2.0)
        executor.stop()  # safe: Thread B has exited, so we are the only caller
        transport.close()
        log("[runner] transport closed")


def main() -> None:
    cfg = build_run_config(parse_args())
    run(cfg)


class ControlLoop:
    """Decision logic for one control/execute iteration, factored out of the
    thread so it is deterministically unit-testable. The executor is touched
    only from here (Thread B), keeping its rate-limit / freshness state
    single-threaded. `tick` is the exact body of one loop iteration; calling it
    with scripted inputs reproduces the live behaviour without real threads.
    """

    def __init__(
        self,
        executor: object,
        metrics: MetricsRegistry,
        *,
        max_control_age_ms: float,
        watchdog_ms: float,
        log: LogFn = print,
        hotkey_logging: bool = True,
    ) -> None:
        self._executor = executor
        self._metrics = metrics
        self._max_control_age_ms = max_control_age_ms
        self._watchdog_ms = watchdog_ms
        self._log = log
        self._hotkey_logging = hotkey_logging
        self.last_applied_frame = -1
        self.output_active = False
        self.hotkey_held_prev = False

    def tick(
        self,
        control: Optional[ControlPacket],
        hotkey_held: bool,
        now_ns_value: int,
        last_control_ts_ns: int,
    ) -> None:
        if hotkey_held != self.hotkey_held_prev:
            if self._hotkey_logging:
                self._log(f"[hotkey] {'engaged' if hotkey_held else 'released'}")
            if not hotkey_held:
                # Drop rate-limit history so the next engagement starts fresh.
                self._executor.stop()
                self.output_active = False
            self.hotkey_held_prev = hotkey_held

        if control is not None:
            _record_rtt(self._metrics, control, now_ns_value)
            if control.frame_id <= self.last_applied_frame:
                return  # replayed / reordered — ignore, don't disturb output
            self.last_applied_frame = control.frame_id
            stop_reason = _why_stop(control, now_ns_value, self._max_control_age_ms)
            if stop_reason is None and hotkey_held:
                self._executor.apply(control)
                self.output_active = True
            elif stop_reason is not None:
                self._executor.stop()
                if self.output_active:
                    self._log(f"[stop] {stop_reason}")
                    self.output_active = False
        else:
            silence_ms = 0.0
            if last_control_ts_ns:
                silence_ms = (now_ns_value - last_control_ts_ns) / 1_000_000.0
            if last_control_ts_ns and silence_ms > self._watchdog_ms:
                self._executor.stop()
                if self.output_active:
                    self._log(f"[stop] watchdog silence={silence_ms:.0f}ms")
                    self.output_active = False
            elif hotkey_held and self.output_active:
                # No packet this tick but the stream is alive: keep walking
                # toward the last aim point extrapolated along its velocity.
                # Control packets arrive at the INFERENCE rate; this thread
                # ticks every ~8 ms — coasting decouples cursor pursuit from
                # inference cadence so a fast target keeps being chased
                # between (or during a late) inference result. The executor
                # self-bounds the coast window (coast_max_ms < watchdog_ms)
                # and a stopped/lost stream cleared the basis already.
                coast = getattr(self._executor, "coast", None)
                if coast is not None:
                    coast()


def _control_exec_loop(
    control_loop: ControlLoop,
    transport: object,
    stop_event: threading.Event,
    hotkey_vk: Optional[int],
    poll_timeout_s: float = 0.008,
) -> None:
    """Thread B: apply control packets as they arrive. `get_control` blocks up
    to `poll_timeout_s`, so it wakes immediately on a packet yet still services
    hotkey-release and the silence watchdog when the stream goes quiet. Exits
    within one poll interval of `stop_event` being set."""
    while not stop_event.is_set():
        control = transport.get_control(timeout=poll_timeout_s)
        hotkey_held = hotkey_vk is None or is_pressed(hotkey_vk)
        control_loop.tick(control, hotkey_held, now_ns(), transport.last_control_ts_ns)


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
