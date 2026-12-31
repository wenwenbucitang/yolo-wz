"""Latest-only in-process path. No sockets, encoder or separate server installation."""

from __future__ import annotations

import threading
import time
from pathlib import Path

from server.common import LatestSlot
from server.protocol import ControlPacket, VideoPacket, now_ns

from .session import Session, Settings


class LocalPipelineError(RuntimeError):
    pass


def _report_backend(session, detector):
    device = getattr(detector, "device", None)
    precision = getattr(detector, "precision", None)
    if isinstance(device, str) and isinstance(precision, str):
        current = (device, precision)
        if session.backend is not None and session.backend != current:
            session.degraded = True
        session.backend = current


class LocalPipelineTransport:
    is_local = True

    def __init__(
        self, pipeline, *, max_frame_age_ms=200.0, metrics_interval_s=2.0, log=print, session=None
    ):
        self._pipeline = pipeline
        self._max_frame_age_ms = max_frame_age_ms
        self._metrics_interval_s = metrics_interval_s
        self._log = log
        self._session = session or Session(Settings())
        self._frame_slot: LatestSlot[VideoPacket] = LatestSlot()
        self._control_slot: LatestSlot[ControlPacket] = LatestSlot()
        self.last_control_ts_ns = 0
        self._dropped_stale = 0
        self._thread = threading.Thread(target=self._infer_loop, name="local-infer", daemon=True)

    def start(self):
        self._thread.start()

    def close(self):
        self._session.cancel()
        self._frame_slot.close()
        self._control_slot.close()
        if self._thread.ident is not None:
            self._thread.join()

    def send_video(self, packet):
        if not packet.timestamp_client_send_ns:
            packet.timestamp_client_send_ns = now_ns()
        overwritten = self._frame_slot.overwrites
        self._frame_slot.put(packet)
        if self._frame_slot.overwrites != overwritten:
            self._session.diagnostics.drop("input_overwrites")

    def get_control(self, timeout):
        return self._control_slot.get(timeout)

    def _infer_loop(self):
        session = self._session
        next_log = time.monotonic() + self._metrics_interval_s
        cutoff = 0
        lock_since = 0
        overdue = 0
        limit = self._max_frame_age_ms * 1e6
        initial_conf = getattr(self._pipeline.detector, "det_conf", None)
        try:
            while not session.stop.is_set():
                packet = self._frame_slot.get()
                if packet is None:
                    return
                ts = packet.timestamp_capture_ns
                cutoff_before = session.cutoff
                accepted = session.accepts(ts)
                if not accepted or not 0 <= now_ns() - ts <= limit:
                    self._dropped_stale += 1
                    session.diagnostics.drop("stale_before" if accepted else "invalidated")
                    continue
                if cutoff != cutoff_before:
                    self._pipeline.reset()
                    cutoff = cutoff_before
                # Only the inference owner mutates selection state, on the first fresh
                # frame after an engagement. A queued pre-press frame cannot consume it.
                requested = session.lock_since_ns
                if lock_since < requested <= ts:
                    self._pipeline.release_target()
                    lock_since = requested
                if initial_conf is not None:
                    self._pipeline.detector.det_conf = session.settings.conf or initial_conf
                control = self._pipeline.run(packet, packet.timestamp_client_send_ns)
                end = now_ns()
                _report_backend(session, self._pipeline.detector)
                accepted = session.accepts(ts)
                if accepted and 0 <= end - ts <= limit:
                    overdue = 0
                    self.last_control_ts_ns = end
                    overwritten = self._control_slot.overwrites
                    self._control_slot.put(control)
                    if self._control_slot.overwrites != overwritten:
                        session.diagnostics.drop("result_overwrites")
                    session.publish_preview(packet, control, end)
                else:
                    self._dropped_stale += 1
                    session.diagnostics.drop("stale_after" if accepted else "invalidated")
                    if accepted and end - ts > limit:
                        overdue += 1
                        if overdue == 5:
                            self._log(
                                f"[local] 连续 5 帧超过 {self._max_frame_age_ms:g} ms，已丢弃。"
                                "请检查硬件加速，或停止后选择更小的模型。"
                            )
                if self._metrics_interval_s > 0 and time.monotonic() >= next_log:
                    self._log(
                        f"[local] stale={self._dropped_stale} overwritten={self._frame_slot.overwrites} "
                        + self._pipeline.metrics.format_line()
                    )
                    next_log = time.monotonic() + self._metrics_interval_s
        except Exception as exc:
            session.cancel(exc)
        finally:
            self._control_slot.close()


def load_local_pipeline(
    server_config=None,
    *,
    log=print,
    session=None,
    model=None,
    device=None,
    precision=None,
    tune=None,
):
    from server.main import build_pipeline, effective_args_from_config

    path = (
        Path(server_config)
        if server_config
        else Path(__file__).resolve().parents[1] / "configs/server.yaml"
    )
    try:
        args = effective_args_from_config(str(path))
        if (
            model is None
            and args.model_path
            and not Path(args.model_path).is_file()
            and server_config is None
        ):
            model = str(Path.cwd() / "model" / Path(args.model_path).name)
        if model:
            weights = Path(model).resolve()
            args.model_path = str(weights)
            args.engine_path = str(weights.with_suffix(".engine"))
        if precision:
            args.precision = precision
        if device:
            args.device = device
        if session and session.settings.conf is not None:
            args.det_conf = session.settings.conf
        if tune is not None:
            tune.apply(args)
        args.log = log
        pipeline = build_pipeline(args)
        if session and session.stop.is_set():
            return pipeline, args
        pipeline.detector.warmup()
        if session:
            _report_backend(session, pipeline.detector)
            if session.backend:
                active_device, active_precision = session.backend
                if (args.device != "auto" and not active_device.startswith(args.device)) or (
                    args.precision == "fp16" and active_precision == "fp32"
                ):
                    session.degraded = True
    except Exception as exc:
        raise LocalPipelineError(f"Local model unavailable ({path}): {exc}") from exc
    log("[local] 模型预热完成")
    return pipeline, args


def build_local_transport(
    server_config=None,
    *,
    log=print,
    session=None,
    model=None,
    device=None,
    precision=None,
    max_age_ms=None,
    tune=None,
):
    pipeline, args = load_local_pipeline(
        server_config,
        log=log,
        session=session,
        model=model,
        device=device,
        precision=precision,
        tune=tune,
    )
    pipeline.desktop_mode = True
    return LocalPipelineTransport(
        pipeline,
        session=session,
        log=log,
        max_frame_age_ms=min(args.max_frame_age_ms, max_age_ms or args.max_frame_age_ms),
        metrics_interval_s=0,
    )
