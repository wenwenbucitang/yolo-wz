"""In-process inference backend: run yolo-server's detector → tracker →
Kalman → PID pipeline directly inside the Windows client process.

Why: with capture and inference on the same machine there is no reason to pay
JPEG-over-network round-trip latency — the loop is lag-dominated, and the first
priority is 跟得上、跟得死. Local mode removes the WAN leg entirely; the remote
transports (QUIC/TCP/UDP in `transport.py` / `transport_quic.py`) remain fully
wired as the fallback when the local stack cannot start (no ultralytics/torch,
no weights, missing yolo-server checkout, …).

Shape: `LocalPipelineTransport` exposes the exact transport surface the rest of
the client already consumes —

  - start() / close()
  - send_video(packet)
  - get_control(timeout) / pop_control()
  - last_control_ts_ns

so `main.run()` swaps it in with zero changes to the capture loop, ControlLoop,
executor, or metrics. Internally it mirrors `yolo-server/server/service.py`:
`send_video` stamps recv_ns and drops the frame into a depth-1 LatestSlot; a
dedicated `local-infer` thread pulls the newest frame, discards it if it sat
longer than `max_frame_age_ms` (最新帧优先 / 过期帧丢弃), runs
`InferencePipeline.run`, and publishes the ControlPacket into the control slot.

Notes on types and clocks:
  - The pipeline is imported FROM yolo-server (`server.main.build_pipeline`),
    never copied — tuning in `configs/server.yaml` (tracker/Kalman/PID/assist)
    applies identically to remote and local runs.
  - The returned ControlPacket is yolo-server's dataclass, which is field-
    compatible with `app.protocol.ControlPacket`; every consumer (ControlLoop,
    executors, RTT metrics) is attribute-based, so duck typing holds.
  - All ControlPacket timestamps now live on ONE machine clock, so the client
    dashboard's `rtt` / `server_processing_ms` / `network_rtt_ms` stay
    meaningful: network_rtt_ms collapses to queue+scheduling overhead.
"""
from __future__ import annotations

import importlib
import os
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional

from .common import LatestSlot
from .protocol import VideoPacket, now_ns

LogFn = Callable[[str], None]


class LocalPipelineError(RuntimeError):
    """Local mode could not be brought up. Callers catch this (and any other
    constructor-time exception) and fall back to the remote transport."""


def _candidate_server_dirs() -> list[Path]:
    """Where to look for the yolo-server checkout when none is configured.

    The supported layout is the monorepo: `<repo>/win-app/app/local_pipeline.py`
    with `<repo>/yolo-server/server/` as a sibling package. A cwd-relative
    candidate covers running from the repo root with a relocated app dir.
    """
    candidates: list[Path] = []
    try:
        here = Path(__file__).resolve()
        candidates.append(here.parents[2] / "yolo-server")  # <repo>/yolo-server
    except (OSError, IndexError):
        pass
    candidates.append(Path.cwd() / "yolo-server")
    candidates.append(Path.cwd().parent / "yolo-server")
    return candidates


def _looks_like_server_dir(path: Path) -> bool:
    return (path / "server" / "__init__.py").is_file() and (
        path / "server" / "pipeline.py"
    ).is_file()


def import_server_main(server_dir: Optional[str] = None) -> Any:
    """Make yolo-server's `server` package importable and return `server.main`.

    Resolution order:
      1. Explicit `server_dir` (config `local.server_dir`) — honored strictly;
         a bad explicit path raises instead of silently picking something else.
      2. Repo-relative siblings (the normal "两者放一起" monorepo layout).
      3. Whatever `import server.main` already resolves to (uv workspace venv
         where yolo-server is installed/editable).
    """
    if server_dir:
        explicit = Path(server_dir).expanduser()
        if not _looks_like_server_dir(explicit):
            raise LocalPipelineError(
                f"local.server_dir={server_dir!r} does not contain a yolo-server "
                "checkout (expected <dir>/server/pipeline.py)"
            )
        return _import_from_dir(explicit)

    for cand in _candidate_server_dirs():
        if _looks_like_server_dir(cand):
            return _import_from_dir(cand)

    try:
        return importlib.import_module("server.main")
    except ImportError as exc:
        raise LocalPipelineError(
            "yolo-server package not found: not a sibling of win-app and not "
            f"importable from the environment ({exc}). Set local.server_dir in "
            "the client config or install the workspace (uv sync)."
        ) from exc


def _import_from_dir(server_dir: Path) -> Any:
    """Import `server.main` with `server_dir` prepended to sys.path, verifying
    we actually got the package from that directory (a previously-imported or
    site-installed `server` package would otherwise shadow it silently)."""
    resolved = str(server_dir.resolve())
    if resolved not in sys.path:
        sys.path.insert(0, resolved)
        importlib.invalidate_caches()
    module = importlib.import_module("server.main")
    pkg_file = getattr(sys.modules.get("server"), "__file__", None)
    if pkg_file:
        pkg_root = os.path.normcase(str(Path(pkg_file).resolve().parent))
        want_root = os.path.normcase(str((server_dir / "server").resolve()))
        if pkg_root != want_root:
            raise LocalPipelineError(
                f"a different 'server' package is already loaded from {pkg_file!r}; "
                f"cannot import yolo-server from {resolved!r} in this process"
            )
    return module


def find_default_server_config() -> Optional[str]:
    """Locate `configs/server.yaml` for the monorepo layout; None if absent."""
    try:
        repo = Path(__file__).resolve().parents[2]
    except (OSError, IndexError):
        return None
    for cand in (repo / "configs" / "server.yaml", Path.cwd() / "configs" / "server.yaml"):
        if cand.is_file():
            return str(cand)
    return None


@dataclass(slots=True)
class _PendingFrame:
    packet: VideoPacket
    recv_ns: int


class LocalPipelineTransport:
    """Transport-shaped wrapper around an in-process InferencePipeline.

    Threading mirrors the remote split exactly: the capture thread calls
    `send_video` (slot write, never blocks on inference), the `local-infer`
    thread is the analogue of the server's inference loop, and Thread B
    (`control-exec`) blocks on `get_control` exactly as it does on a socket
    transport. The pipeline object itself is touched ONLY by the infer thread.
    """

    # Duck-typed marker the capture setup keys on: frames handed to this
    # transport never cross a wire, so the client can skip JPEG and pass raw
    # RGB24 (codec="raw") straight into the detector — see app.capture.
    is_local = True

    def __init__(
        self,
        pipeline: Any,
        *,
        max_frame_age_ms: float = 200.0,
        metrics_interval_s: float = 2.0,
        log: LogFn = print,
    ) -> None:
        self._pipeline = pipeline
        self._max_frame_age_ms = float(max_frame_age_ms)
        self._metrics_interval_s = float(metrics_interval_s)
        self._log = log
        self._frame_slot: LatestSlot[_PendingFrame] = LatestSlot()
        self._control_slot: LatestSlot[Any] = LatestSlot()
        self._last_control_ts_ns = 0
        self._dropped_stale = 0
        self._run_failures = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(
            target=self._infer_loop, name="local-infer", daemon=True
        )

    # ---- transport surface (same as TcpClient / UdpClient / QuicClient) ----
    def start(self) -> None:
        self._thread.start()

    def close(self) -> None:
        self._stop.set()
        self._frame_slot.close()
        self._control_slot.close()
        self._thread.join(timeout=2.0)

    def send_video(self, packet: VideoPacket) -> None:
        # recv_ns is stamped HERE — the moment the frame "arrives" at the
        # pipeline boundary — so ControlPacket.timestamp_server_recv_ns and the
        # stale-drop below mean the same thing they mean on the remote server.
        self._frame_slot.put(_PendingFrame(packet, now_ns()))

    def pop_control(self) -> Optional[Any]:
        return self._control_slot.get(timeout=0.0)

    def get_control(self, timeout: float) -> Optional[Any]:
        """Block up to `timeout` seconds for the next control packet (latest
        wins), waking the instant inference publishes one. None on timeout."""
        return self._control_slot.get(timeout=timeout)

    @property
    def last_control_ts_ns(self) -> int:
        return self._last_control_ts_ns

    # ---- worker ----
    def _infer_loop(self) -> None:
        next_metrics_s = time.perf_counter() + self._metrics_interval_s
        while not self._stop.is_set():
            frame = self._frame_slot.get(timeout=0.25)
            if frame is not None:
                # Same skew-immune staleness rule as Service._inference_loop:
                # how long the frame waited for inference, on this one clock.
                age_ms = (now_ns() - frame.recv_ns) / 1_000_000.0
                if age_ms > self._max_frame_age_ms:
                    self._dropped_stale += 1
                else:
                    self._run_frame(frame)

            if (
                self._metrics_interval_s > 0
                and time.perf_counter() >= next_metrics_s
            ):
                line = self._pipeline.metrics.format_line()
                if line:
                    self._log(
                        f"[local metrics] dropped_stale={self._dropped_stale} {line}"
                    )
                next_metrics_s = time.perf_counter() + self._metrics_interval_s

    def _run_frame(self, frame: _PendingFrame) -> None:
        try:
            control = self._pipeline.run(frame.packet, frame.recv_ns)
        except Exception as exc:  # noqa: BLE001 — keep the loop alive
            # The detector already self-heals (_FallbackDetector); anything
            # surfacing here is a real bug in tracker/estimator/pipeline. Do
            # not kill the thread (the watchdog would just freeze the cursor
            # with no explanation) — log throttled and skip the frame.
            self._run_failures += 1
            if self._run_failures <= 3 or self._run_failures % 60 == 0:
                self._log(
                    f"[local] pipeline.run failed on frame {frame.packet.frame_id} "
                    f"({exc!r}); failures={self._run_failures}"
                )
            return
        self._last_control_ts_ns = now_ns()
        self._control_slot.put(control)


def build_local_transport(
    server_config: Optional[str] = None,
    server_dir: Optional[str] = None,
    *,
    log: LogFn = print,
) -> LocalPipelineTransport:
    """Construct the in-process pipeline transport, or raise LocalPipelineError.

    The pipeline (including the model) is built EAGERLY here, before any thread
    starts, so every failure mode — missing yolo-server, missing PyYAML/
    ultralytics/torch, unreadable config — surfaces as one exception at startup
    and the caller can fall back to the remote transport cleanly.

    Inference settings come from the same `configs/server.yaml` the remote
    server reads (model/engine paths resolve relative to that YAML), so local
    and remote runs share one source of tuning truth. `service.max_frame_age_ms`
    and `service.metrics_interval_s` govern the local loop exactly as they
    govern the remote service.
    """
    server_main = import_server_main(server_dir)

    config_path = server_config
    if config_path:
        if not Path(config_path).is_file():
            raise LocalPipelineError(
                f"local.server_config={config_path!r} not found"
            )
    else:
        config_path = find_default_server_config()
        if config_path is None:
            # Refuse to run on the all-defaults pipeline: without a config the
            # detector degrades to NullDetector (synthetic orbiting target),
            # which must never silently drive a real cursor. Remote fallback
            # is the correct behaviour here.
            raise LocalPipelineError(
                "no server config found (configs/server.yaml); local mode needs "
                "the model/tracker settings. Set local.server_config explicitly."
            )

    args = server_main.effective_args_from_config(config_path)
    pipeline = server_main.build_pipeline(args)

    # The server's build_detector deliberately self-heals to NullDetector
    # (synthetic orbiting head) when weights/ultralytics are unavailable —
    # right for a remote service that must keep serving, WRONG for local mode:
    # the user configured a real model and a synthetic target must never
    # drive the live cursor. Detect that degradation and fail local startup
    # so the caller falls back to the remote server instead. A config that
    # EXPLICITLY sets model_path/engine_path to null keeps NullDetector
    # (transport/loopback testing), matching server semantics.
    if args.model_path or args.engine_path:
        detector_mod = importlib.import_module("server.detector")
        if isinstance(pipeline.detector, detector_mod.NullDetector):
            raise LocalPipelineError(
                "configured model could not be loaded in-process (missing "
                "ultralytics/torch or weights — see [detector] lines above); "
                "refusing to aim with NullDetector"
            )

    log(
        f"[local] in-process pipeline ready (config={config_path}, "
        f"max_frame_age_ms={args.max_frame_age_ms:g})"
    )
    return LocalPipelineTransport(
        pipeline,
        max_frame_age_ms=args.max_frame_age_ms,
        metrics_interval_s=args.metrics_interval_s,
        log=log,
    )
