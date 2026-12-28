from __future__ import annotations

import argparse
import math
import os
from collections.abc import Sequence
from typing import Any

from .common import MetricsRegistry, cfg_get, cfg_resolve, load_yaml_config
from .controller import PidConfig, PidController
from .detector import build_detector
from .estimator import KalmanConfig, KalmanEstimator2D
from .pipeline import METRIC_SPECS, InferencePipeline, PipelineConfig
from .pose import COCO_HEAD_KEYPOINTS, KeypointFilter, KeypointFilterConfig
from .service import Service, ServiceConfig
from .tracker import TrackerConfig, build_tracker


def _resolve_path(value: str | None, config_path: str | None) -> str | None:
    """Paths stored in YAML are relative to that file."""
    if not value:
        return value
    if os.path.isabs(value):
        return value
    if not config_path:
        return value
    return os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(config_path)), value))


def _resolve_imgsz(raw: Any) -> int:
    """`model.input_size` accepts either a scalar (`640`) or a `[w, h]` list.
    Ultralytics takes a single int and letterboxes to the longer edge, so we
    collapse the list with max(); square models are unaffected.
    """
    if isinstance(raw, (list, tuple)):
        if not raw:
            return 640
        return int(max(raw))
    return int(raw)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="YOLO control server")
    parser.add_argument("--config", help="YAML config path; CLI values override it")
    parser.add_argument("--protocol", choices=("udp", "tcp", "quic"))
    parser.add_argument("--quic-cert", help="QUIC TLS cert PEM (required when --protocol quic)")
    parser.add_argument("--quic-key", help="QUIC TLS private key PEM (required when --protocol quic)")
    parser.add_argument("--quic-alpn", help="QUIC ALPN identifier (default: yolo-quic/1)")
    parser.add_argument(
        "--quic-max-datagram-size", type=int, help="QUIC DATAGRAM size limit (default: 1100)"
    )
    parser.add_argument(
        "--quic-idle-timeout-s", type=float, help="QUIC idle timeout in seconds (default: 30)"
    )
    parser.add_argument("--precision", choices=("auto", "fp32", "fp16"))
    parser.add_argument("--device", choices=("auto", "cuda", "mps", "cpu"))
    parser.add_argument("--synthetic", action="store_true", help="explicit loopback testing only")
    parser.add_argument("--host")
    parser.add_argument("--video-port", type=int)
    parser.add_argument("--control-port", type=int)
    parser.add_argument("--model-path", help="Ultralytics YOLO26-pose weight path")
    parser.add_argument(
        "--engine-path",
        help="Optional TensorRT FP16 .engine path; preferred over --model-path when present and valid",
    )
    parser.add_argument("--target-class", type=int, help="optional YOLO26 class id to track")
    parser.add_argument("--kp", type=float)
    parser.add_argument("--kd", type=float)
    parser.add_argument("--ki", type=float)
    parser.add_argument("--max-step", type=float)
    parser.add_argument("--deadzone", type=float)
    parser.add_argument("--track-thresh", type=float)
    parser.add_argument("--tracker-type", choices=("iou", "bytetrack"))
    parser.add_argument("--track-high-thresh", type=float)
    parser.add_argument("--track-low-thresh", type=float)
    parser.add_argument("--new-track-thresh", type=float)
    parser.add_argument("--match-iou", type=float)
    parser.add_argument("--track-buffer", type=int)
    parser.add_argument("--kalman-process-noise", type=float)
    parser.add_argument("--kalman-measurement-noise", type=float)
    parser.add_argument("--latency-comp-ms", type=float)
    parser.add_argument("--max-frame-age-ms", type=float)
    parser.add_argument("--metrics-interval-s", type=float)
    parser.add_argument("--min-keypoint-conf", type=float)
    parser.add_argument("--min-head-conf", type=float)
    parser.add_argument(
        "--visibility-memory-s",
        type=float,
        help="Seconds to retain head landmark offsets through partial occlusion (0 disables)",
    )
    parser.add_argument("--max-target-speed", type=float, help="head jump gate speed allowance in px/s")
    parser.add_argument("--lost-after-frames", type=int)
    return parser.parse_args(argv)


def build_effective_args(raw: argparse.Namespace) -> argparse.Namespace:
    config = load_yaml_config(raw.config)
    kalman = KalmanConfig()
    tracker_type = cfg_resolve(raw.tracker_type, config, "tracker.type", "bytetrack")
    if tracker_type not in ("iou", "bytetrack"):
        print(f"[config] tracker.type={tracker_type!r} unknown; using iou")
        tracker_type = "iou"
    model_task = cfg_get(config, "model.task")
    if model_task not in (None, "pose"):
        print(
            f"[config] model.task={model_task!r} not implemented; pose pipeline is the only Stage-2 mode"
        )
    kalman_target = cfg_get(config, "kalman.target_point", "head")
    if kalman_target not in (None, "head"):
        print(f"[config] kalman.target_point={kalman_target!r} not implemented; using head")
    pid_target = cfg_get(config, "pid.target_point", "head")
    if pid_target not in (None, "head"):
        print(f"[config] pid.target_point={pid_target!r} not implemented; using head")

    kp = cfg_resolve(raw.kp, config, "pid.kp_x", 0.2)
    kd = cfg_resolve(raw.kd, config, "pid.kd_x", 0.05)
    ki = cfg_resolve(raw.ki, config, "pid.ki_x", 0.0)
    # Detector confidence floor: explicit model.det_conf wins; otherwise track
    # the tracker's low band so ByteTrack stage-2 rescue candidates actually
    # exist (Ultralytics' internal default of 0.25 starved the [low, 0.25)
    # band). None/absent → derived.
    track_low = float(cfg_resolve(raw.track_low_thresh, config, "tracker.track_low_thresh", 0.1))
    det_conf_raw = cfg_get(config, "model.det_conf", None)
    det_conf = track_low if det_conf_raw is None else float(det_conf_raw)
    memory = float(
        cfg_resolve(
            getattr(raw, "visibility_memory_s", None),
            config,
            "pose.visibility_memory_s",
            KeypointFilterConfig().visibility_memory_s,
        )
    )
    if not math.isfinite(memory) or memory < 0:
        raise ValueError("pose.visibility_memory_s must be a finite non-negative duration")
    protocol = cfg_resolve(raw.protocol, config, "service.protocol", "quic")
    if protocol not in ("udp", "tcp", "quic"):
        print(f"[config] service.protocol={protocol!r} is not implemented; using QUIC")
        protocol = "quic"
    return argparse.Namespace(
        config=raw.config,
        precision=cfg_resolve(raw.precision, config, "model.precision", "auto"),
        device=cfg_resolve(raw.device, config, "model.device", "auto"),
        synthetic=raw.synthetic,
        protocol=protocol,
        host=cfg_resolve(raw.host, config, "service.host", "127.0.0.1"),
        video_port=int(cfg_resolve(raw.video_port, config, "service.video_port", 5000)),
        control_port=int(cfg_resolve(raw.control_port, config, "service.control_port", 5001)),
        model_path=_resolve_path(
            cfg_resolve(raw.model_path, config, "model.model_path", None),
            None if raw.model_path else raw.config,
        ),
        engine_path=_resolve_path(
            raw.engine_path
            if raw.model_path
            else cfg_resolve(raw.engine_path, config, "model.engine_path", None),
            None if raw.engine_path else raw.config,
        ),
        target_class=cfg_resolve(raw.target_class, config, "model.target_class", None),
        head_keypoints=tuple(cfg_get(config, "pose.head_keypoints", list(COCO_HEAD_KEYPOINTS))),
        min_keypoint_conf=float(
            cfg_resolve(raw.min_keypoint_conf, config, "pose.min_keypoint_conf", 0.35)
        ),
        min_head_conf=float(cfg_resolve(raw.min_head_conf, config, "pose.min_head_conf", 0.35)),
        lost_after_frames=int(cfg_resolve(raw.lost_after_frames, config, "pose.lost_after_frames", 10)),
        filter_reject_reset_after=int(cfg_get(config, "pose.filter_reject_reset_after", 3)),
        center_select_weight=float(cfg_get(config, "pose.center_select_weight", 0.6)),
        # Assist zone (detection range ≠ control range) — gates PID output by
        # the head's distance from the aim center. See configs/server.yaml.
        assist_zone_enabled=bool(cfg_get(config, "assist.enabled", True)),
        assist_outer_radius_px=float(cfg_get(config, "assist.outer_radius_px", 192.0)),
        assist_inner_radius_px=float(cfg_get(config, "assist.inner_radius_px", 128.0)),
        assist_edge_weight=float(cfg_get(config, "assist.edge_weight", 0.40)),
        assist_core_weight=float(cfg_get(config, "assist.core_weight", 1.00)),
        assist_enter_sharpness=float(cfg_get(config, "assist.enter_sharpness", 10.0)),
        assist_exit_sharpness=float(cfg_get(config, "assist.exit_sharpness", 24.0)),
        max_target_speed_px_per_s=float(
            cfg_resolve(raw.max_target_speed, config, "pose.max_target_speed_px_per_s", 30000.0)
        ),
        min_visible_head_keypoints=int(cfg_get(config, "pose.min_visible_head_keypoints", 1)),
        visibility_memory_s=memory,
        imgsz=_resolve_imgsz(cfg_get(config, "model.input_size", 640)),
        kp_x=float(kp),
        kd_x=float(kd),
        ki_x=float(ki),
        kp_y=float(cfg_get(config, "pid.kp_y", kp) if raw.kp is None else raw.kp),
        kd_y=float(cfg_get(config, "pid.kd_y", kd) if raw.kd is None else raw.kd),
        ki_y=float(cfg_get(config, "pid.ki_y", ki) if raw.ki is None else raw.ki),
        max_step=float(cfg_resolve(raw.max_step, config, "pid.max_step", 20.0)),
        deadzone=float(cfg_resolve(raw.deadzone, config, "pid.deadzone_px", 3.0)),
        pid_soft_deadzone=bool(cfg_get(config, "pid.soft_deadzone", True)),
        pid_d_filter_tau_ms=float(cfg_get(config, "pid.d_filter_tau_ms", 20.0)),
        tracker_type=tracker_type,
        track_thresh=float(cfg_resolve(raw.track_thresh, config, "tracker.track_thresh", 0.5)),
        track_high_thresh=float(
            raw.track_high_thresh
            if raw.track_high_thresh is not None
            else (
                raw.track_thresh
                if raw.track_thresh is not None
                else cfg_get(
                    config,
                    "tracker.track_high_thresh",
                    cfg_get(config, "tracker.track_thresh", 0.5),
                )
            )
        ),
        track_low_thresh=float(
            cfg_resolve(raw.track_low_thresh, config, "tracker.track_low_thresh", 0.1)
        ),
        new_track_thresh=float(
            cfg_resolve(raw.new_track_thresh, config, "tracker.new_track_thresh", 0.6)
        ),
        match_iou=float(cfg_resolve(raw.match_iou, config, "tracker.match_thresh", 0.3)),
        track_buffer=int(cfg_resolve(raw.track_buffer, config, "tracker.track_buffer", 30)),
        motion_assoc=bool(cfg_get(config, "tracker.motion_assoc", True)),
        motion_proj_max_px=float(cfg_get(config, "tracker.motion_proj_max_px", 160.0)),
        rescue_dist_factor=float(cfg_get(config, "tracker.rescue_dist_factor", 1.0)),
        kalman_process_noise=float(
            cfg_resolve(raw.kalman_process_noise, config, "kalman.process_noise", kalman.process_noise)
        ),
        kalman_measurement_noise=float(
            cfg_resolve(raw.kalman_measurement_noise, config, "kalman.measurement_noise", 5.0)
        ),
        kalman_vel_deadband=float(cfg_get(config, "kalman.vel_deadband_px_per_s", 12.0)),
        kalman_max_prediction_offset=float(cfg_get(config, "kalman.max_prediction_offset_px", 150.0)),
        kalman_innovation_reset_px=float(
            cfg_get(config, "kalman.innovation_reset_px", kalman.innovation_reset_px)
        ),
        kalman_innovation_reset_frames=int(cfg_get(config, "kalman.innovation_reset_frames", 2)),
        kalman_adaptive_q=bool(cfg_get(config, "kalman.adaptive_q", True)),
        kalman_adapt_nis_floor=float(cfg_get(config, "kalman.adapt_nis_floor", 16.0)),
        kalman_adapt_max_boost=float(cfg_get(config, "kalman.adapt_max_boost", 8.0)),
        det_conf=det_conf,
        latency_comp_ms=float(
            cfg_resolve(raw.latency_comp_ms, config, "kalman.latency_compensation_ms", 30.0)
        ),
        max_frame_age_ms=float(
            cfg_resolve(raw.max_frame_age_ms, config, "service.max_frame_age_ms", 200.0)
        ),
        metrics_interval_s=float(
            cfg_resolve(raw.metrics_interval_s, config, "service.metrics_interval_s", 2.0)
        ),
        quic_cert_file=_resolve_path(
            cfg_resolve(raw.quic_cert, config, "quic.cert_file", None), raw.config
        ),
        quic_key_file=_resolve_path(
            cfg_resolve(raw.quic_key, config, "quic.key_file", None), raw.config
        ),
        quic_alpn=cfg_resolve(raw.quic_alpn, config, "quic.alpn", None),
        quic_max_datagram_size=int(
            cfg_resolve(raw.quic_max_datagram_size, config, "quic.max_datagram_size", 1100)
        ),
        quic_idle_timeout_s=float(
            cfg_resolve(raw.quic_idle_timeout_s, config, "quic.idle_timeout_s", 30.0)
        ),
    )


def build_pipeline(args: argparse.Namespace) -> InferencePipeline:
    """Construct the full detector → tracker → Kalman → PID pipeline from an
    effective-args namespace (see `build_effective_args`).

    Factored out of `main()` so the exact same construction path — including
    model/engine resolution, tracker/Kalman/PID tuning, and the keypoint
    filter — can be used by the desktop app. Keep ALL
    pipeline assembly here: anything added only to `main()` would silently
    diverge between the remote server and the embedded client.
    """
    detector = build_detector(
        args.model_path,
        args.target_class,
        min_keypoint_conf=args.min_keypoint_conf,
        head_indices=tuple(int(i) for i in args.head_keypoints),
        imgsz=args.imgsz,
        engine_path=args.engine_path,
        device=args.device,
        precision=args.precision,
        synthetic=args.synthetic,
        log=getattr(args, "log", print),
        det_conf=getattr(args, "det_conf", 0.25),
    )
    tracker = build_tracker(
        args.tracker_type,
        TrackerConfig(
            track_thresh=args.track_thresh,
            match_iou_thresh=args.match_iou,
            track_buffer=args.track_buffer,
            track_high_thresh=args.track_high_thresh,
            track_low_thresh=args.track_low_thresh,
            new_track_thresh=args.new_track_thresh,
            min_head_conf=args.min_head_conf,
            motion_assoc=args.motion_assoc,
            motion_proj_max_px=args.motion_proj_max_px,
            rescue_dist_factor=args.rescue_dist_factor,
        ),
    )
    estimator = KalmanEstimator2D(
        KalmanConfig(
            process_noise=args.kalman_process_noise,
            measurement_noise=args.kalman_measurement_noise,
            vel_deadband_px_per_s=args.kalman_vel_deadband,
            max_prediction_offset_px=args.kalman_max_prediction_offset,
            innovation_reset_px=args.kalman_innovation_reset_px,
            innovation_reset_frames=args.kalman_innovation_reset_frames,
            adaptive_q=getattr(args, "kalman_adaptive_q", True),
            adapt_nis_floor=getattr(args, "kalman_adapt_nis_floor", 16.0),
            adapt_max_boost=getattr(args, "kalman_adapt_max_boost", 8.0),
        )
    )
    controller = PidController(
        PidConfig(
            kp_x=args.kp_x,
            kp_y=args.kp_y,
            kd_x=args.kd_x,
            kd_y=args.kd_y,
            ki_x=args.ki_x,
            ki_y=args.ki_y,
            output_limit_x=(-args.max_step, args.max_step),
            output_limit_y=(-args.max_step, args.max_step),
            deadzone_px=args.deadzone,
            soft_deadzone=args.pid_soft_deadzone,
            d_filter_tau_ms=args.pid_d_filter_tau_ms,
        )
    )
    metrics = MetricsRegistry(METRIC_SPECS)
    return InferencePipeline(
        detector=detector,
        tracker=tracker,
        estimator=estimator,
        controller=controller,
        metrics=metrics,
        config=PipelineConfig(
            latency_compensation_ms=args.latency_comp_ms,
            min_head_conf=args.min_head_conf,
            lost_after_frames=args.lost_after_frames,
            filter_reject_reset_after=args.filter_reject_reset_after,
            center_select_weight=args.center_select_weight,
            assist_zone_enabled=args.assist_zone_enabled,
            assist_outer_radius_px=args.assist_outer_radius_px,
            assist_inner_radius_px=args.assist_inner_radius_px,
            assist_edge_weight=args.assist_edge_weight,
            assist_core_weight=args.assist_core_weight,
            assist_enter_sharpness=args.assist_enter_sharpness,
            assist_exit_sharpness=args.assist_exit_sharpness,
        ),
        keypoint_filter=KeypointFilter(
            KeypointFilterConfig(
                min_head_conf=args.min_head_conf,
                min_visible_head_keypoints=args.min_visible_head_keypoints,
                visibility_memory_s=getattr(
                    args, "visibility_memory_s", KeypointFilterConfig().visibility_memory_s
                ),
                max_target_speed_px_per_s=args.max_target_speed_px_per_s,
            )
        ),
    )


def effective_args_from_config(config_path: str | None = None) -> argparse.Namespace:
    """Resolve the effective server arguments from a YAML config alone (no real
    CLI). Same precedence machinery as the server CLI — including
    `_resolve_path` re-rooting model/engine/cert paths at the YAML's directory
    — so an embedded caller and `python -m server.main --config …` can never
    disagree about what a config means.
    """
    argv = ["--config", config_path] if config_path else []
    return build_effective_args(parse_args(argv))


def main() -> None:
    args = build_effective_args(parse_args())
    if args.synthetic and args.host not in ("localhost", "127.0.0.1", "::1"):
        raise ValueError("Synthetic detector requires loopback")
    pipeline = build_pipeline(args)
    if not args.synthetic:
        pipeline.detector.warmup()
    service = Service(
        pipeline,
        ServiceConfig(
            host=args.host,
            video_port=args.video_port,
            control_port=args.control_port,
            protocol=args.protocol,
            max_frame_age_ms=args.max_frame_age_ms,
            metrics_log_interval_s=args.metrics_interval_s,
            quic_cert_file=args.quic_cert_file,
            quic_key_file=args.quic_key_file,
            quic_alpn=args.quic_alpn,
            quic_max_datagram_size=args.quic_max_datagram_size,
            quic_idle_timeout_s=args.quic_idle_timeout_s,
        ),
    )
    service.serve_forever()


if __name__ == "__main__":
    main()
