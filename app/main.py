from __future__ import annotations

import argparse
import math
import threading
import time
from collections.abc import Callable, Sequence
from contextlib import ExitStack
from dataclasses import dataclass, field, fields, replace
from pathlib import Path

from server.common import MetricsRegistry, cfg_get, cfg_resolve, load_yaml_config
from server.protocol import ControlPacket, now_ns

from .capture import Roi, ScreenCapture
from .combined import CombinedMotion
from .executor import CursorExecutor, DryRunExecutor, ExecutorLimits
from .pacing import FramePacer, timer_resolution
from .platform_io import make_pointer, select_platform
from .session import Session, Settings
from .transport import TcpClient, UdpClient
from .tuning import TrackingOptions

ROOT = Path(__file__).resolve().parents[1]
CLIENT_METRICS = (
    "capture_to_send",
    "grab",
    "encode",
    "rtt",
    "server_processing_ms",
    "network_rtt_ms",
    "decision",
)
LogFn = Callable[[str], None]


@dataclass(slots=True)
class RunConfig:
    server: str = "127.0.0.1"
    video_port: int = 6006
    control_port: int = 6006
    protocol: str = "quic"
    local_enabled: bool = True
    local_server_config: str | None = None
    platform: str = "auto"
    model: str | None = None
    device: str | None = None
    precision: str | None = None
    conf: float | None = None
    fps: float = 60.0
    jpeg_quality: int = 72
    codec: str = "auto"
    roi: tuple[int, int, int, int] | None = None
    capture_method: str = "dxgi"
    capture_output_index: int = 0
    timer_resolution_ms: int = 0
    execute: bool = False
    limits: ExecutorLimits = field(default_factory=ExecutorLimits)
    watchdog_ms: float = 100
    max_control_age_ms: float = 120
    metrics_interval_s: float = 2
    hotkey: str = "right_mouse"
    quic_server_name: str | None = None
    quic_ca_file: str | None = None
    quic_insecure: bool = False
    quic_max_datagram_size: int = 1100
    replay_path: str | None = None
    tune: TrackingOptions | None = None

    def settings(self):
        return Settings(self.conf, self.limits.speed_x, self.limits.speed_y, self.fps)

    def validate(self):
        self.settings()
        if self.tune is not None:
            self.tune.validate()
        if self.replay_path is not None:
            if (
                not self.local_enabled
                or self.execute
                or self.roi is not None
                or self.capture_output_index
            ):
                raise ValueError("视频回放只支持本机观察，请关闭鼠标授权并清空屏幕区域")
            from .replay import local_video_path

            local_video_path(self.replay_path)
        if self.roi is not None:
            Roi(*self.roi)
        if not 0 < self.max_control_age_ms <= 2000 or not 0 < self.watchdog_ms <= 2000:
            raise ValueError("时效限制与看门狗必须在 0 至 2000 ms 之间")
        if not 0 <= self.capture_output_index < 2**31:
            raise ValueError("显示器索引无效")
        if self.capture_output_index and (not self.roi or self.capture_method != "native_dxgi"):
            raise ValueError("副屏需要 native_dxgi 和显式 ROI")
        if (
            not 1 <= self.jpeg_quality <= 100
            or not 1 <= self.video_port <= 65535
            or not 1 <= self.control_port <= 65535
        ):
            raise ValueError("请检查 JPEG 质量和端口")
        if self.execute and not self.local_enabled:
            raise ValueError("远程模式只允许观察，本机控制需要本地模型")
        if self.quic_insecure and self.server not in ("localhost", "127.0.0.1", "::1"):
            raise ValueError("只能对本机回环地址禁用证书验证")
        lim = self.limits
        if (
            lim.aim_point not in ("auto", "head")
            or min(lim.max_dx, lim.max_dy, lim.max_rate_px_per_s) <= 0
        ):
            raise ValueError("请检查位置模式和速度上限")
        for f in fields(lim):
            value = getattr(lim, f.name)
            if f.name != "aim_point" and (not math.isfinite(value) or value < 0):
                raise ValueError(f"Invalid value for {f.name}")


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Desktop vision client")
    parser.add_argument("--config", help="YAML config path; CLI values override it")
    parser.add_argument("--mode", choices=("local", "remote"))
    parser.add_argument("--replay", metavar="FILE", help="Observe one local video instead of the screen")
    parser.add_argument("--local-server-config")
    parser.add_argument("--platform", choices=("auto", "windows", "macos"))
    parser.add_argument("--model")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"))
    parser.add_argument("--precision", choices=("auto", "fp16", "fp32"))
    parser.add_argument("--conf", type=float)
    parser.add_argument("--speed-x", type=float)
    parser.add_argument("--speed-y", type=float)
    parser.add_argument("--protocol", choices=("udp", "tcp", "quic"))
    parser.add_argument("--quic-server-name", help="SNI / cert CN for QUIC TLS (default: --server)")
    parser.add_argument("--quic-ca-file", help="PEM CA bundle to verify QUIC server cert")
    parser.add_argument(
        "--quic-insecure",
        action="store_true",
        default=None,
        help="accept the QUIC server's self-signed cert without verification (loopback only)",
    )
    parser.add_argument(
        "--quic-max-datagram-size", type=int, help="QUIC DATAGRAM size limit (default: 1100)"
    )
    parser.add_argument("--server")
    parser.add_argument("--video-port", type=int)
    parser.add_argument("--control-port", type=int)
    parser.add_argument("--fps", type=float)
    parser.add_argument("--jpeg-quality", type=int)
    parser.add_argument("--roi", nargs=4, type=int, metavar=("X", "Y", "W", "H"))
    parser.add_argument(
        "--capture-method",
        choices=("dxgi", "native_dxgi", "mss"),
        help="capture backend: dxgi (bettercam->MSS->Pillow) or native_dxgi (own DXGI duplication)",
    )
    parser.add_argument(
        "--capture-output-index",
        type=int,
        help="DXGI output (monitor) index for native_dxgi; 0 = primary",
    )
    parser.add_argument(
        "--execute",
        action="store_true",
        default=None,
        help="authorize local, hold-to-run cursor movement in ROI",
    )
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
    parser.add_argument("--hotkey", help="hold to enable movement, e.g. right_mouse, shift")
    return parser.parse_args(argv)


def build_run_config(raw):
    config = load_yaml_config(raw.config)

    def opt(name, key, default=None):
        return cfg_resolve(getattr(raw, name, None), config, key, default)

    def path(name, key):
        cli = getattr(raw, name)
        value = opt(name, key)
        if not value:
            return None
        base = Path.cwd() if cli or not raw.config else Path(raw.config).resolve().parent
        return str((base / value).resolve())

    limits = ExecutorLimits()
    for f in fields(limits):
        name = f.name
        cli = "max_rate" if name == "max_rate_px_per_s" else name
        value = opt(cli, "executor." + name, getattr(limits, name))
        setattr(limits, name, str(value) if name == "aim_point" else float(value))
    method = opt("capture_method", "capture.method", "dxgi")
    roi = opt("roi", "capture.roi")
    if roi is not None and (not isinstance(roi, (list, tuple)) or len(roi) != 4):
        raise ValueError("ROI requires [x,y,width,height]")
    protocol = opt("protocol", "network.protocol", "quic")
    if protocol not in ("udp", "tcp", "quic"):
        raise ValueError(f"Unsupported protocol {protocol}")
    return RunConfig(
        server=opt("server", "network.server_ip", "127.0.0.1"),
        video_port=int(opt("video_port", "network.video_port", 6006)),
        control_port=int(opt("control_port", "network.control_port", 6006)),
        protocol=protocol,
        platform=opt("platform", "capture.platform", "auto"),
        local_enabled=raw.mode == "local" if raw.mode else bool(cfg_get(config, "local.enabled", True)),
        local_server_config=path("local_server_config", "local.server_config"),
        replay_path=getattr(raw, "replay", None),
        model=raw.model,
        device=raw.device,
        precision=raw.precision,
        conf=raw.conf,
        fps=float(opt("fps", "capture.fps", 60)),
        jpeg_quality=int(opt("jpeg_quality", "encode.jpeg_quality", 72)),
        codec=cfg_get(config, "encode.codec", "auto"),
        roi=tuple(map(int, roi)) if roi is not None else None,
        capture_method=method if method in ("dxgi", "native_dxgi", "mss") else "dxgi",
        capture_output_index=int(opt("capture_output_index", "capture.output_index", 0)),
        timer_resolution_ms=int(cfg_get(config, "capture.timer_resolution_ms", 0)),
        execute=bool(raw.execute),
        limits=limits,
        watchdog_ms=float(opt("watchdog_ms", "executor.watchdog_ms", 100)),
        max_control_age_ms=float(opt("max_control_age_ms", "executor.max_control_age_ms", 120)),
        metrics_interval_s=float(opt("metrics_interval_s", "metrics.interval_s", 2)),
        hotkey=opt("hotkey", "executor.hotkey", "right_mouse"),
        quic_server_name=opt("quic_server_name", "quic.server_name"),
        quic_ca_file=path("quic_ca_file", "quic.ca_file"),
        quic_insecure=bool(opt("quic_insecure", "quic.insecure", False)),
        quic_max_datagram_size=int(opt("quic_max_datagram_size", "quic.max_datagram_size", 1100)),
    )


def _create_transport(cfg, log=print, session=None):
    if cfg.local_enabled:
        from .local_pipeline import build_local_transport

        return build_local_transport(
            cfg.local_server_config,
            log=log,
            session=session,
            device=cfg.device,
            precision=cfg.precision,
            model=cfg.model,
            max_age_ms=cfg.max_control_age_ms,
            tune=cfg.tune,
        ), "local"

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


def run(cfg: RunConfig, stop_event=None, log=print, *, session=None):
    """Capture on this thread. Model and actuator state each have exactly one owner."""
    cfg.validate()
    session = session or Session(cfg.settings(), stop_event)
    if session.stop.is_set():
        return
    if cfg.replay_path is not None:
        from .replay import VideoReplay

        host = "replay"
        capture = VideoReplay(cfg.replay_path, session, log)
    else:
        host = select_platform(cfg.platform)
        codec = "jpeg" if not cfg.local_enabled or cfg.codec == "jpeg" else "raw"
        capture = ScreenCapture(
            Roi(*cfg.roi) if cfg.roi else None,
            cfg.jpeg_quality,
            host == "windows" and cfg.capture_method == "native_dxgi",
            cfg.capture_output_index,
            codec,
            log,
            cfg.capture_method,
        )
    transport = thread = None
    try:
        capture.prepare()
        if session.stop.is_set():
            return
        pointer = make_pointer(host, cfg.hotkey) if cfg.execute else None
        # A press during model warm-up is a new press if we saw the key up at launch.
        released = pointer is not None and not pointer.held()
        limits = replace(
            cfg.limits, coast_max_ms=min(cfg.limits.coast_max_ms, max(0, cfg.watchdog_ms - 10))
        )
        combined = None
        if pointer:
            combined = CombinedMotion(session, pointer, capture.roi, lambda key: make_pointer(host, key))
            # Observe a released compensation key before the same warm-up as the lock key.
            combined.begin()
            executor = CursorExecutor(
                limits, pointer, capture.roi, session, cfg.max_control_age_ms, combined=combined
            )
        else:
            executor = DryRunExecutor()
        metrics = MetricsRegistry(CLIENT_METRICS) if cfg.metrics_interval_s > 0 else None
        loop = ControlLoop(
            executor,
            metrics,
            max_control_age_ms=cfg.max_control_age_ms,
            watchdog_ms=cfg.watchdog_ms,
            log=log,
            hotkey_logging=pointer is not None,
        )
        transport, desc = _create_transport(cfg, log, session)
        if session.stop.is_set():
            return
        transport.start()
        log(
            f"[{host}] {desc} · {capture.roi} · " + ("按住启用键跟踪，Esc 急停" if pointer else "仅观察")
        )
        thread = threading.Thread(
            target=_control_exec_loop,
            args=(loop, transport, session, pointer),
            kwargs={"initially_released": released, "combined": combined},
            name="control",
            daemon=True,
        )
        thread.start()
        session.ready = True
        with timer_resolution(0 if cfg.replay_path is not None else cfg.timer_resolution_ms):
            _capture_loop(session, transport, capture, metrics, cfg.metrics_interval_s, log)
        if cfg.replay_path is not None and capture.eof and not session.stop.is_set():
            capture.wait_for_last_result(cfg.max_control_age_ms)
            session.replay_finished = not session.stop.is_set()
    except KeyboardInterrupt:
        log("停止")
    finally:
        session.cancel()
        # Always unblock and join both consumers, even if a native close fails.
        with ExitStack() as cleanup:
            if thread and thread.ident is not None:
                cleanup.callback(thread.join)
            if transport:
                cleanup.callback(transport.close)
            cleanup.callback(capture.close)
    if session.error:
        raise session.error


def _capture_loop(session, transport, capture, metrics, interval, log):
    pacer = FramePacer(1 / session.settings.fps, sleep=session.stop.wait)
    started = time.monotonic()
    count = 0
    cutoff = session.cutoff
    while session.wait_ready():
        if cutoff != session.cutoff:
            pacer.reset()
            cutoff = session.cutoff
        # File sources follow their native clock and sample frames at the requested cap.
        pacer.period = 1 / (session.replay_fps or session.settings.fps)
        pacer.wait()
        if session.stop.is_set() or session.paused:
            continue
        packet = capture.capture()
        if session.replay_fps and capture.eof:
            break
        if packet is not None and session.accepts(packet.timestamp_capture_ns):
            session.diagnostics.capture()
            sent = now_ns()
            packet.timestamp_client_send_ns = sent
            try:
                transport.send_video(packet)
            except (ValueError, OSError) as exc:
                if getattr(transport, "is_local", False):
                    raise
                log(f"[network] {exc}")
                if session.stop.wait(0.25):
                    break
                continue
            if metrics is not None:
                count += 1
                metrics.record_ns("capture_to_send", packet.timestamp_capture_ns, sent)
                metrics.record_value("grab", capture.last_grab_ms)
                metrics.record_value("encode", capture.last_encode_ms)
        if interval > 0 and (elapsed := time.monotonic() - started) >= interval:
            session.capture_fps = count / elapsed
            log(f"[capture] {session.capture_fps:.1f} FPS " + metrics.format_line())
            started = time.monotonic()
            count = 0


def main():
    run(build_run_config(parse_args()))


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
        metrics: MetricsRegistry | None,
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
        self.last_capture_ns = 0

    def disarm(self):
        self._executor.stop()
        self.output_active = False
        self.hotkey_held_prev = False

    def record_decision(self, control, end):
        if self._metrics is not None:
            self._metrics.record_ns("decision", control.timestamp_capture_ns, end)

    def tick(
        self,
        control: ControlPacket | None,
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
            if control.frame_id <= self.last_applied_frame:
                return
            if self._metrics is not None:
                _record_rtt(self._metrics, control, now_ns_value)
            self.last_capture_ns = control.timestamp_capture_ns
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
            expired = (
                self.last_capture_ns
                and not 0 <= now_ns_value - self.last_capture_ns <= self._max_control_age_ms * 1e6
            )
            if self.output_active and (
                expired or (last_control_ts_ns and silence_ms > self._watchdog_ms)
            ):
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
    loop,
    transport,
    session,
    pointer=None,
    poll_timeout_s=0.008,
    *,
    initially_released=False,
    combined=None,
):
    armed = initially_released
    cutoff = session.cutoff
    pressed_since = 0
    try:
        while session.wait_ready():
            control = transport.get_control(timeout=poll_timeout_s if pointer else 0.25)
            current = now_ns()
            if session.stop.is_set():
                break
            if cutoff != session.cutoff or session.paused:
                loop.disarm()
                cutoff = session.cutoff
                armed = False
                pressed_since = 0
            if session.paused:
                continue
            if pointer:
                if pointer.escape():
                    session.cancel()
                    break
                held = pointer.held()
                if not held:
                    armed = True
                    pressed_since = 0
                    session.pointer_status = "等待按键"
                elif not armed:
                    session.pointer_status = "请先松开启用键"
                elif armed and not pressed_since:
                    pressed_since = session.lock_since_ns = current
                    session.pointer_status = "等待新画面"
                held = held and armed
            else:
                held = True
            if control and (
                control.timestamp_capture_ns <= cutoff or control.timestamp_capture_ns < pressed_since
            ):
                control = None
            previous_frame = loop.last_applied_frame
            if combined is not None:
                combined.begin()
            loop.tick(control, held, current, transport.last_control_ts_ns)
            if combined is not None:
                combined.commit()
            if pointer and held:
                if control and not loop.output_active:
                    session.pointer_status = "等待有效目标"
                elif not control and not loop.output_active and current - pressed_since > 250_000_000:
                    session.pointer_status = "无新结果或超时"
            if control and control.frame_id > previous_frame:
                end = now_ns()
                loop.record_decision(control, end)
                session.diagnostics.decision(control, end)
                session.latest = (control, end)
                if session.replay_fps:
                    with session.condition:
                        session.condition.notify_all()
    except Exception as exc:
        session.cancel(exc)
    finally:
        loop.disarm()


def _why_stop(control: ControlPacket, now_ns_value: int, max_age_ms: float) -> str | None:
    """Returns a reason string when the executor should stop, else None."""
    if not control.valid:
        return f"valid=false frame={control.frame_id}"
    if control.mode == "stop":
        return f"mode=stop frame={control.frame_id}"
    if control.mode == "lost":
        return f"mode=lost frame={control.frame_id}"
    if control.mode != "track":
        return f"mode={control.mode} frame={control.frame_id}"
    age_ms = (now_ns_value - control.timestamp_capture_ns) / 1e6
    if not control.timestamp_capture_ns or not 0 <= age_ms <= max_age_ms:
        return f"stale age={age_ms:.1f}ms frame={control.frame_id}"
    if not all(
        map(
            math.isfinite,
            (
                control.head_x,
                control.head_y,
                control.predicted_x,
                control.predicted_y,
                control.predicted_vx,
                control.predicted_vy,
                control.aim_weight,
                control.pred_horizon_ms,
            ),
        )
    ):
        return "invalid coordinates"
    return None


def _record_rtt(metrics: MetricsRegistry, control: ControlPacket, now_ns_value: int) -> None:
    """Subtract only same-host timestamps. The residual also includes
    capture, encoding and scheduling, even on a purely local run.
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
