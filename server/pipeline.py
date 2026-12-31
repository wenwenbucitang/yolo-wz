from __future__ import annotations

import math
from dataclasses import dataclass

from .common import MetricsRegistry, StatSpec
from .controller import PidController
from .detector import Detector
from .estimator import KalmanEstimator2D
from .pose import HeadPoint, KeypointFilter, KeypointFilterConfig
from .protocol import ControlPacket, VideoPacket, now_ns
from .tracker import Track, Tracker


@dataclass(slots=True)
class PipelineConfig:
    lost_after_frames: int = 10
    # Rejected measurements reset filters separately from missing frames.
    filter_reject_reset_after: int = 3
    latency_compensation_ms: float = 30.0
    min_box_confidence: float = 0.3
    min_head_conf: float = 0.35
    target_type: str = "head"
    # Center proximity only affects the choice of a new track.
    center_select_weight: float = 0.6
    # Attenuate output near the edges without changing track selection.
    assist_zone_enabled: bool = True
    assist_outer_radius_px: float = 192.0  # beyond → weight 0 (detect-only / release)
    assist_inner_radius_px: float = 128.0  # within → full-strength band begins
    assist_edge_weight: float = 0.40  # weight at the inner-radius boundary
    assist_core_weight: float = 1.00  # weight at the aim center (full authority)
    assist_enter_sharpness: float = 10.0  # ramp-UP rate (1-exp(-k·dt)); 进入慢
    assist_exit_sharpness: float = 24.0  # ramp-DOWN rate; 退出快


METRIC_SPECS: tuple[StatSpec, ...] = (
    # Server timing uses only timestamps from the same host.
    StatSpec("queue_wait"),
    StatSpec("infer"),
    StatSpec("track"),
    StatSpec("control"),
    StatSpec("server_total"),
    # Pose-specific (Stage-2):
    StatSpec("target_select_ms"),
    StatSpec("head_valid_rate", "ratio"),
    StatSpec("head_confidence", "score"),
    StatSpec("head_jump_px", "distance_px"),
    StatSpec("keypoint_missing_count", "count"),
    StatSpec("track_id_switch_count", "count"),
    StatSpec("keypoint_filter_rejected_count", "count"),
    StatSpec("track_lock_held_count", "count"),
    StatSpec("prediction_hold_count", "count"),
)
# Back-compat alias for any caller still importing the bare-string tuple.
METRIC_NAMES = METRIC_SPECS


class InferencePipeline:
    """Synchronous single-stream detection, tracking, prediction and output."""

    def __init__(
        self,
        detector: Detector,
        tracker: Tracker,
        estimator: KalmanEstimator2D,
        controller: PidController,
        metrics: MetricsRegistry,
        config: PipelineConfig | None = None,
        keypoint_filter: KeypointFilter | None = None,
    ) -> None:
        self.detector = detector
        self.tracker = tracker
        self.estimator = estimator
        self.controller = controller
        self.metrics = metrics
        # Local executors consume positions and gain. Remote clients also receive PID deltas.
        self.desktop_mode = False
        self.config = config or PipelineConfig()
        self.keypoint_filter = keypoint_filter or KeypointFilter(
            KeypointFilterConfig(min_head_conf=self.config.min_head_conf)
        )
        # Missing heads govern expiry. Rejections govern filter resets.
        self._consecutive_lost = 0
        self._consecutive_filter_reject = 0
        self._active_target_id: int | None = None
        self._last_head_xy: tuple[float, float] | None = None
        # Start softly on acquisition. Use capture intervals for the gain ramp.
        self._assist_weight = 0.0
        self._last_capture_ns: int | None = None

    def new_session(self):
        """Share weights and bounded telemetry. Each stream has its own temporal state."""
        session = InferencePipeline(
            self.detector,
            type(self.tracker)(self.tracker.config),
            KalmanEstimator2D(self.estimator.config),
            PidController(self.controller.config),
            self.metrics,
            self.config,
            KeypointFilter(self.keypoint_filter.config),
        )
        session.desktop_mode = self.desktop_mode
        return session

    def _reset_measurements(self) -> None:
        self.estimator.reset()
        self.keypoint_filter.reset()
        if not self.desktop_mode:
            self.controller.reset()
        self._consecutive_filter_reject = 0
        self._last_head_xy = None

    def reset(self) -> None:
        """Discard temporal state on a session change, keeping the loaded model."""
        self.tracker.reset()
        self.release_target()
        self._last_capture_ns = None

    def release_target(self) -> None:
        """Re-select on a new hold without throwing away the tracker's current IDs."""
        self._reset_measurements()
        self._consecutive_lost = 0
        self._active_target_id = None
        self._assist_weight = 0.0

    def run(self, packet: VideoPacket, recv_ns: int) -> ControlPacket:
        metrics = None if self.desktop_mode else self.metrics
        infer_start = now_ns() if metrics is not None else 0
        detections = self.detector.detect(packet)
        infer_end = now_ns()
        tracks = self.tracker.update(detections)
        track_end = now_ns()

        if packet.roi_w > 0 and packet.roi_h > 0:
            aim_x, aim_y = packet.roi_w / 2.0, packet.roi_h / 2.0
        else:
            aim_x, aim_y = packet.width / 2.0, packet.height / 2.0

        if metrics is not None:
            head_select_start = now_ns()
        target, has_fresh_detection = self._select_target_with_lock(tracks, aim_x, aim_y)
        if metrics is not None:
            head_select_end = now_ns()

        target_id = target.track_id if target is not None else -1
        confidence = target.confidence if target is not None else 0.0
        head_x = head_y = head_conf = 0.0
        keypoint_valid = False
        if target is None or not has_fresh_detection:
            # A buffered track retains its ID but supplies no fresh measurement.
            self._consecutive_lost += 1
            if metrics is not None and target is not None:
                metrics.increment("track_lock_held_count")
        else:
            if self._active_target_id is not None and target_id != self._active_target_id:
                self._reset_measurements()
                if metrics is not None:
                    metrics.increment("track_id_switch_count")
            self._active_target_id = target_id

            if not target.keypoint_valid:
                self._consecutive_lost += 1
                if metrics is not None:
                    metrics.increment("keypoint_missing_count")
            else:
                ts_s = packet.timestamp_capture_ns / 1e9
                head = self.keypoint_filter.measure(
                    HeadPoint(
                        target.head_x,
                        target.head_y,
                        target.head_confidence,
                        target.visible_count,
                        True,
                        target.head_landmarks,
                    ),
                    ts_s,
                    (target.x1, target.y1, target.x2, target.y2),
                )
                if head is not None:
                    self.estimator.update(head.x, head.y, ts_s)
                    self._consecutive_lost = 0
                    self._consecutive_filter_reject = 0
                    head_x, head_y, head_conf = head.x, head.y, head.confidence
                    keypoint_valid = True
                else:
                    self._consecutive_filter_reject += 1
                    if metrics is not None:
                        metrics.increment("keypoint_filter_rejected_count")
                    if self._consecutive_filter_reject >= self.config.filter_reject_reset_after:
                        self._reset_measurements()

        # Hold frames project from the last update, including time without a measurement.
        extra_coast_s = 0.0
        last_update_ts = self.estimator.last_update_ts_s
        if last_update_ts is not None:
            extra_coast_s = packet.timestamp_capture_ns / 1e9 - last_update_ts
            extra_coast_s = min(0.5, max(0.0, extra_coast_s))
        horizon_s = self.config.latency_compensation_ms / 1000.0 + extra_coast_s
        pred_horizon_ms = horizon_s * 1000.0

        if self._last_capture_ns is not None:
            dt_s = (packet.timestamp_capture_ns - self._last_capture_ns) / 1e9
            dt_s = min(0.1, max(1e-3, dt_s))
        else:
            dt_s = 1.0 / 60.0
        self._last_capture_ns = packet.timestamp_capture_ns

        dx = dy = 0.0
        aim_weight = 1.0
        predicted_x = predicted_y = predicted_vx = predicted_vy = 0.0
        tracking = self.estimator.has_state and self._consecutive_lost < self.config.lost_after_frames
        prediction_valid = tracking and not keypoint_valid
        if tracking:
            ahead = self.estimator.predict_ahead(horizon_s)
            predicted_x, predicted_y = ahead.x, ahead.y
            predicted_vx, predicted_vy = ahead.vx, ahead.vy
            gain = 1.0
            if self.config.assist_zone_enabled:
                gain = self._advance_assist_weight(ahead, aim_x, aim_y, dt_s)
                aim_weight = min(1.0, max(0.0, gain))
            if not self.desktop_mode:
                step = self.controller.step(ahead.x, ahead.y, aim_x, aim_y, dt_s=dt_s)
                dx, dy = step.dx * gain, step.dy * gain
        else:
            if not self.desktop_mode:
                self.controller.reset()
            self._assist_weight = 0.0

        control_end = now_ns()
        if metrics is not None:
            metrics.record_ns("queue_wait", recv_ns, infer_start)
            metrics.record_ns("infer", infer_start, infer_end)
            metrics.record_ns("track", infer_end, track_end)
            metrics.record_ns("control", track_end, control_end)
            metrics.record_ns("server_total", recv_ns, control_end)
            metrics.record_ns("target_select_ms", head_select_start, head_select_end)
            metrics.record_value("head_valid_rate", 1.0 if keypoint_valid else 0.0)
            if prediction_valid:
                metrics.increment("prediction_hold_count")
            if keypoint_valid:
                metrics.record_value("head_confidence", head_conf)
                if self._last_head_xy is not None:
                    dx_px = head_x - self._last_head_xy[0]
                    dy_px = head_y - self._last_head_xy[1]
                    metrics.record_value("head_jump_px", (dx_px * dx_px + dy_px * dy_px) ** 0.5)
        if keypoint_valid:
            self._last_head_xy = (head_x, head_y)

        return ControlPacket(
            frame_id=packet.frame_id,
            timestamp_capture_ns=packet.timestamp_capture_ns,
            timestamp_server_recv_ns=recv_ns,
            timestamp_infer_end_ns=infer_end,
            timestamp_track_end_ns=track_end,
            timestamp_control_end_ns=control_end,
            timestamp_server_send_ns=control_end,
            valid=tracking,
            target_id=target_id,
            dx=dx,
            dy=dy,
            confidence=confidence,
            mode="track" if tracking else "lost",
            latency_estimate_ms=(control_end - packet.timestamp_capture_ns) / 1_000_000.0,
            target_type=self.config.target_type,
            track_id=target_id,
            head_x=head_x,
            head_y=head_y,
            head_confidence=head_conf,
            keypoint_valid=keypoint_valid,
            prediction_valid=prediction_valid,
            predicted_x=predicted_x,
            predicted_y=predicted_y,
            predicted_vx=predicted_vx,
            predicted_vy=predicted_vy,
            pred_horizon_ms=pred_horizon_ms,
            aim_weight=aim_weight,
        )

    def _select_target_with_lock(
        self, tracks: list[Track], aim_x: float, aim_y: float
    ) -> tuple[Track | None, bool]:
        """Keep the active ID through dropouts. Buffered tracks contain old measurements."""
        gate = self.keypoint_filter.config

        def usable(track):
            return (
                track.keypoint_valid
                and track.visible_count >= gate.min_visible_head_keypoints
                and track.head_confidence >= gate.min_head_conf
            )

        def in_range(track):
            point = (track.head_x, track.head_y) if track.keypoint_valid else self._last_head_xy
            if point is None:
                return False
            return math.hypot(point[0] - aim_x, point[1] - aim_y) < self.config.assist_outer_radius_px

        def candidates():
            return [t for t in tracks if t.confidence >= self.config.min_box_confidence and usable(t)]

        # An observable ID can have zero output weight outside the center zone.
        # Keep it visible when alone, but never let it block an eligible replacement.
        def replacement(track):
            if not self.config.assist_zone_enabled or in_range(track):
                return None
            return self._pick_target([t for t in candidates() if in_range(t)], aim_x, aim_y)

        active = None
        if self._active_target_id is not None:
            for track in tracks:
                if track.track_id == self._active_target_id:
                    if usable(track) or (
                        self.estimator.has_state
                        and self._consecutive_lost < self.config.lost_after_frames
                    ):
                        return replacement(track) or track, True
                    active = track
                    break
            if active is None:
                buffered = self.tracker.get_track(self._active_target_id)
                if buffered is not None and self._consecutive_lost < self.config.lost_after_frames:
                    if current := replacement(buffered):
                        return current, True
                    return buffered, False
            # Preserve the old ID until run() detects a switch and resets history.
        eligible = candidates()
        if self.config.assist_zone_enabled:
            eligible = [t for t in eligible if in_range(t)] or eligible
        candidate = self._pick_target(eligible, aim_x, aim_y)
        if candidate is not None:
            return candidate, True
        # Count invalid observations, but never let a box with no head win
        # acquisition over a visible person or permanently monopolize the lock.
        return active, active is not None

    def _pick_target(self, candidates: list[Track], aim_x: float, aim_y: float) -> Track | None:
        """Prefer a central candidate or defer to the tracker at zero center weight."""
        if not candidates:
            return None
        if self.config.center_select_weight <= 0.0:
            return self.tracker.main_target(candidates)
        # Normalize center distance by the center→corner span so the score is
        # ROI/frame-size independent (0 at a corner, 1 at dead center).
        r_norm = (aim_x * aim_x + aim_y * aim_y) ** 0.5 or 1.0
        return max(
            candidates,
            key=lambda t: self._acquire_score(t, aim_x, aim_y, r_norm),
        )

    def _acquire_score(self, track: Track, aim_x: float, aim_y: float, r_norm: float) -> float:
        """Acquisition score in ~[0,1]: center-distance dominant, with box
        confidence and track longevity as the non-center remainder so two
        equally-central candidates still resolve to the stabler track."""
        px = track.head_x if track.keypoint_valid else track.center_x
        py = track.head_y if track.keypoint_valid else track.center_y
        dist = ((px - aim_x) ** 2 + (py - aim_y) ** 2) ** 0.5
        center_score = max(0.0, 1.0 - dist / r_norm)
        conf_score = max(0.0, min(1.0, track.confidence))
        hits_score = track.hits / (track.hits + 10.0)  # saturating longevity
        w = self.config.center_select_weight
        return w * center_score + (1.0 - w) * (0.7 * conf_score + 0.3 * hits_score)

    def _advance_assist_weight(self, ahead, aim_x: float, aim_y: float, dt_s: float) -> float:
        """Ramp the gain on capture time, independently of the output method."""
        dist = ((ahead.x - aim_x) ** 2 + (ahead.y - aim_y) ** 2) ** 0.5
        target_w = self._assist_zone_weight(dist)
        sharp = (
            self.config.assist_enter_sharpness
            if target_w > self._assist_weight
            else self.config.assist_exit_sharpness
        )
        self._assist_weight += (target_w - self._assist_weight) * (1.0 - math.exp(-sharp * dt_s))
        return self._assist_weight

    def _assist_zone_weight(self, dist: float) -> float:
        """Spatial assist weight in [0, core_weight] from head→center distance."""
        cfg = self.config
        outer = cfg.assist_outer_radius_px
        inner = cfg.assist_inner_radius_px
        if dist >= outer:
            return 0.0
        if dist >= inner:
            # Outer ring: 0 at the outer radius → edge_weight at the inner.
            t = (outer - dist) / max(1e-6, outer - inner)
            return cfg.assist_edge_weight * _smoothstep(t)
        # Core: edge_weight at the inner radius → core_weight at dead center.
        t = 1.0 - dist / max(1e-6, inner)
        return cfg.assist_edge_weight + (cfg.assist_core_weight - cfg.assist_edge_weight) * _smoothstep(
            t
        )


def _smoothstep(t: float) -> float:
    t = 0.0 if t < 0.0 else 1.0 if t > 1.0 else t
    return t * t * (3.0 - 2.0 * t)
