from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from .common import MetricsRegistry
from .controller import PidController, PidStep
from .detector import Detector
from .estimator import KalmanEstimator2D
from .pose.keypoint_filter import KeypointFilter, KeypointFilterConfig
from .protocol import ControlPacket, VideoPacket, now_ns
from .tracker import IouTracker, Track


@dataclass(slots=True)
class PipelineConfig:
    lost_after_frames: int = 10
    latency_compensation_ms: float = 30.0
    min_box_confidence: float = 0.3
    min_head_conf: float = 0.35
    target_type: str = "head"


METRIC_NAMES = (
    "uplink",
    "decode_to_recv",
    "infer",
    "track",
    "control",
    "server_total",
    "end_to_end_server",
    # Pose-specific (Stage-2):
    "pose_infer_ms",
    "head_select_ms",
    "head_valid_rate",
    "head_confidence",
    "head_jump_px",
    "keypoint_missing_count",
    "track_id_switch_count",
)


class InferencePipeline:
    """Detector → IouTracker → KalmanEstimator(head) → PidController in one place.

    Synchronous: run() takes one VideoPacket and returns one ControlPacket.
    Threading lives in `service.py`. This keeps the per-frame logic testable
    without any IO.

    Targeting (Stage-2): the IoU tracker still maintains track_id off the
    bbox, but Kalman/PID are driven by the head keypoint center of the
    selected track. When `head_confidence < min_head_conf` the filter
    only predicts (no update). After `lost_after_frames` consecutive
    invalid-head frames the pipeline reports mode=lost.
    """

    def __init__(
        self,
        detector: Detector,
        tracker: IouTracker,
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
        self.config = config or PipelineConfig()
        self.keypoint_filter = keypoint_filter or KeypointFilter(
            KeypointFilterConfig(min_head_conf=self.config.min_head_conf)
        )
        self._consecutive_lost = 0
        self._active_target_id: Optional[int] = None
        self._last_head_xy: Optional[tuple[float, float]] = None

    def run(self, packet: VideoPacket, recv_ns: int) -> ControlPacket:
        infer_start = now_ns()
        detections = self.detector.detect(packet)
        infer_end = now_ns()

        tracks = self.tracker.update(detections)
        track_end = now_ns()

        # head_select cost: detector already computed head per detection;
        # tracker just copies it through. Surface a small constant so the
        # metric exists end-to-end (real cost lives inside the detector).
        head_select_start = now_ns()
        target = self._select_target(tracks)
        head_select_end = now_ns()

        # aim center: ROI center if present, else frame center.
        if packet.roi_w > 0 and packet.roi_h > 0:
            aim_x = packet.roi_w / 2.0
            aim_y = packet.roi_h / 2.0
        else:
            aim_x = packet.width / 2.0
            aim_y = packet.height / 2.0

        mode: str
        pid_step: PidStep
        confidence: float
        target_id: int
        head_x = 0.0
        head_y = 0.0
        head_conf = 0.0
        keypoint_valid = False
        keypoint_missing = 0

        if target is None or not target.keypoint_valid:
            # Either no track, or the track has no valid head this frame:
            # only PREDICT the Kalman state; do not update.
            self._consecutive_lost += 1
            if target is not None and not target.keypoint_valid:
                keypoint_missing = 1
            if self._consecutive_lost >= self.config.lost_after_frames:
                self.controller.reset()
                mode = "lost"
                pid_step = PidStep(0.0, 0.0, 0.0, 0.0)
            else:
                ahead = self.estimator.predict_ahead(self.config.latency_compensation_ms / 1000.0)
                # If we have no prior state yet, fall back to aim center to
                # avoid garbage PID output.
                if ahead.x == 0.0 and ahead.y == 0.0:
                    pid_step = PidStep(0.0, 0.0, 0.0, 0.0)
                else:
                    pid_step = self.controller.step(ahead.x, ahead.y, aim_x, aim_y)
                mode = "track" if target is not None else "lost"
            confidence = target.confidence if target is not None else 0.0
            target_id = (target.track_id if target is not None else self._active_target_id) or -1
            if target is not None:
                self._active_target_id = target.track_id
        else:
            ts_s = packet.timestamp_capture_ns / 1e9
            if self.keypoint_filter.accept(
                _as_head_point(target.head_x, target.head_y, target.head_confidence),
                ts_s,
            ):
                self.estimator.update(target.head_x, target.head_y, ts_s)
                self._consecutive_lost = 0
            else:
                # Confidence/jump rejected this sample; predict-only.
                self._consecutive_lost += 1
            ahead = self.estimator.predict_ahead(self.config.latency_compensation_ms / 1000.0)
            pid_step = self.controller.step(ahead.x, ahead.y, aim_x, aim_y)
            mode = "track" if self._consecutive_lost < self.config.lost_after_frames else "lost"

            if self._active_target_id is not None and target.track_id != self._active_target_id:
                self.metrics.record_ms("track_id_switch_count", 1.0)
            self._active_target_id = target.track_id
            target_id = target.track_id
            confidence = target.confidence
            head_x = target.head_x
            head_y = target.head_y
            head_conf = target.head_confidence
            keypoint_valid = True

            if self._last_head_xy is not None:
                dx = head_x - self._last_head_xy[0]
                dy = head_y - self._last_head_xy[1]
                self.metrics.record_ms("head_jump_px", (dx * dx + dy * dy) ** 0.5)
            self._last_head_xy = (head_x, head_y)

        control_end = now_ns()
        send_ns = control_end

        self.metrics.record_ns("uplink", packet.timestamp_client_send_ns or packet.timestamp_encode_ns, recv_ns)
        self.metrics.record_ns("decode_to_recv", recv_ns, infer_start)
        self.metrics.record_ns("infer", infer_start, infer_end)
        self.metrics.record_ns("track", infer_end, track_end)
        self.metrics.record_ns("control", track_end, control_end)
        self.metrics.record_ns("server_total", recv_ns, send_ns)
        self.metrics.record_ns("end_to_end_server", packet.timestamp_capture_ns, send_ns)
        self.metrics.record_ns("pose_infer_ms", infer_start, infer_end)
        self.metrics.record_ns("head_select_ms", head_select_start, head_select_end)
        self.metrics.record_ms("head_valid_rate", 1.0 if keypoint_valid else 0.0)
        if keypoint_valid:
            self.metrics.record_ms("head_confidence", head_conf)
        if keypoint_missing:
            self.metrics.record_ms("keypoint_missing_count", 1.0)

        return ControlPacket(
            frame_id=packet.frame_id,
            timestamp_capture_ns=packet.timestamp_capture_ns,
            timestamp_server_recv_ns=recv_ns,
            timestamp_infer_end_ns=infer_end,
            timestamp_track_end_ns=track_end,
            timestamp_control_end_ns=control_end,
            timestamp_server_send_ns=send_ns,
            valid=mode == "track",
            target_id=target_id,
            dx=pid_step.dx,
            dy=pid_step.dy,
            confidence=confidence,
            mode=mode,
            latency_estimate_ms=(send_ns - packet.timestamp_capture_ns) / 1_000_000.0,
            target_type=self.config.target_type,
            track_id=target_id,
            head_x=head_x,
            head_y=head_y,
            head_confidence=head_conf,
            keypoint_valid=keypoint_valid,
        )

    def _select_target(self, tracks: list[Track]) -> Optional[Track]:
        if not tracks:
            return None
        if self._active_target_id is not None:
            for track in tracks:
                if track.track_id == self._active_target_id and track.confidence >= self.config.min_box_confidence:
                    return track
        return self.tracker.main_target(
            [t for t in tracks if t.confidence >= self.config.min_box_confidence]
        )


def _as_head_point(x: float, y: float, conf: float):
    # Local import to avoid a circular import at module-load (pose.keypoint_filter
    # imports head_selector.HeadPoint; keep that the source-of-truth).
    from .pose.head_selector import HeadPoint

    return HeadPoint(x=x, y=y, confidence=conf, valid_count=1, valid=True)
