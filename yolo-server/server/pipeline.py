from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from .common import MetricsRegistry, StatSpec
from .controller import PidController, PidStep
from .detector import Detector
from .estimator import KalmanEstimator2D
from .pose.keypoint_filter import KeypointFilter, KeypointFilterConfig
from .protocol import ControlPacket, VideoPacket, now_ns
from .tracker import Track, Tracker


@dataclass(slots=True)
class PipelineConfig:
    lost_after_frames: int = 10
    # After this many consecutive KeypointFilter rejections (low-conf or
    # implausible jump), the Kalman + filter + PID state is reset so the
    # next accepted measurement re-locks the system. Distinct from
    # lost_after_frames, which counts frames with *no* head at all.
    # Tight by design: a long window here would let the client coast on
    # stale predictions for tens of frames, exactly the "ghost trajectory"
    # symptom we are eliminating in favor of instant lock-on.
    filter_reject_reset_after: int = 3
    latency_compensation_ms: float = 30.0
    min_box_confidence: float = 0.3
    min_head_conf: float = 0.35
    target_type: str = "head"


METRIC_SPECS: tuple[StatSpec, ...] = (
    # NOTE: we deliberately do NOT publish an "uplink" or "end_to_end_server"
    # metric here. Both would compare `timestamp_capture_ns` /
    # `timestamp_client_send_ns` (client wall clock) against this machine's
    # wall clock, which on a cross-public-internet deployment can be off by
    # hundreds of ms — the resulting numbers reflect NTP skew, not network
    # behavior, and have repeatedly misled triage. Single-machine deltas
    # below are all safe. `server_total` (recv→send on this clock) is the
    # canonical "how long the server held the frame" measure; the client
    # derives the same number from ControlPacket timestamps under the name
    # `server_processing_ms` for symmetry on its dashboard.
    StatSpec("decode_to_recv"),
    StatSpec("infer"),
    StatSpec("track"),
    StatSpec("control"),
    StatSpec("server_total"),
    # Pose-specific (Stage-2):
    StatSpec("pose_infer_ms"),
    StatSpec("head_select_ms"),
    StatSpec("head_valid_rate", "ratio"),
    StatSpec("head_confidence", "score"),
    StatSpec("head_jump_px", "distance_px"),
    StatSpec("keypoint_missing_count", "count"),
    StatSpec("track_id_switch_count", "count"),
    StatSpec("keypoint_filter_rejected_count", "count"),
)
# Back-compat alias for any caller still importing the bare-string tuple.
METRIC_NAMES = METRIC_SPECS


class InferencePipeline:
    """Detector → tracker → KalmanEstimator(head) → PidController in one place.

    Synchronous: run() takes one VideoPacket and returns one ControlPacket.
    Threading lives in `service.py`. This keeps the per-frame logic testable
    without any IO.

    Targeting (Stage-2): the tracker maintains track_id off the bbox,
    but Kalman/PID are driven by the head keypoint center of the
    selected track. When `head_confidence < min_head_conf` the filter
    only predicts (no update). After `lost_after_frames` consecutive
    invalid-head frames the pipeline reports mode=lost.
    """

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
        self.config = config or PipelineConfig()
        self.keypoint_filter = keypoint_filter or KeypointFilter(
            KeypointFilterConfig(min_head_conf=self.config.min_head_conf)
        )
        # Two independent staleness counters:
        #   _consecutive_lost          → frames with NO usable head (no track,
        #                                or tracked but keypoint_valid=False).
        #                                Drives mode=lost.
        #   _consecutive_filter_reject → frames where head was present but the
        #                                KeypointFilter rejected it (low conf
        #                                or implausibly large jump). Drives the
        #                                Kalman/filter/PID reset only — does
        #                                NOT mark the target as lost.
        self._consecutive_lost = 0
        self._consecutive_filter_reject = 0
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
        confidence: float = 0.0
        target_id: int = -1
        head_x = 0.0
        head_y = 0.0
        head_conf = 0.0
        keypoint_valid = False
        prediction_valid = False
        predicted_x = 0.0
        predicted_y = 0.0
        predicted_vx = 0.0
        predicted_vy = 0.0

        if target is None or not target.keypoint_valid:
            # No usable head this frame → step toward lost; Kalman keeps
            # predicting but is not updated.
            self._consecutive_lost += 1
            if target is not None and not target.keypoint_valid:
                self.metrics.increment("keypoint_missing_count")
            confidence = target.confidence if target is not None else 0.0
            target_id = (target.track_id if target is not None else self._active_target_id) or -1
            if target is not None:
                self._active_target_id = target.track_id
        else:
            # Track present and carries a head — feed the filter / Kalman.
            # Detect track-id switch BEFORE handing the measurement to the
            # filter / Kalman: otherwise the new track's first head would be
            # judged against the previous person's last position (and almost
            # certainly rejected as a jump) and Kalman.update would treat the
            # measurement as a continuation of an unrelated trajectory.
            if self._active_target_id is not None and target.track_id != self._active_target_id:
                self.metrics.increment("track_id_switch_count")
                self.estimator.reset()
                self.keypoint_filter.reset()
                self.controller.reset()
                self._consecutive_filter_reject = 0
                self._last_head_xy = None
            self._active_target_id = target.track_id

            ts_s = packet.timestamp_capture_ns / 1e9
            if self.keypoint_filter.accept(
                _as_head_point(target.head_x, target.head_y, target.head_confidence),
                ts_s,
            ):
                self.estimator.update(target.head_x, target.head_y, ts_s)
                self._consecutive_lost = 0
                self._consecutive_filter_reject = 0
                head_x = target.head_x
                head_y = target.head_y
                head_conf = target.head_confidence
                keypoint_valid = True
            else:
                # Sample rejected — the track is still alive, just don't trust
                # this one measurement. Do NOT advance _consecutive_lost: that
                # would mistake a few fast-motion outliers for losing the
                # target. After filter_reject_reset_after consecutive rejects
                # we reset Kalman/filter/PID so the next accepted sample
                # re-locks rather than coasting on stale state.
                self._consecutive_filter_reject += 1
                self.metrics.increment("keypoint_filter_rejected_count")
                if self._consecutive_filter_reject >= self.config.filter_reject_reset_after:
                    self.estimator.reset()
                    self.keypoint_filter.reset()
                    self.controller.reset()
                    self._consecutive_filter_reject = 0
                    self._last_head_xy = None
            target_id = target.track_id
            confidence = target.confidence

            if keypoint_valid and self._last_head_xy is not None:
                dx_px = head_x - self._last_head_xy[0]
                dy_px = head_y - self._last_head_xy[1]
                self.metrics.record_value("head_jump_px", (dx_px * dx_px + dy_px * dy_px) ** 0.5)
            if keypoint_valid:
                self._last_head_xy = (head_x, head_y)

        # prediction_valid is the *fallback* control surface for brief
        # keypoint loss only. On frames where keypoint_valid=True we leave
        # prediction_valid=False so the client unambiguously locks onto the
        # measured head (no "which one wins" branch). Kalman still has fresh
        # state from the just-accepted measurement, ready for the next frame
        # if that one drops out.
        ahead = self.estimator.predict_ahead(self.config.latency_compensation_ms / 1000.0)
        if (
            not keypoint_valid
            and self.estimator.has_state
            and self._consecutive_lost < self.config.lost_after_frames
        ):
            prediction_valid = True
            predicted_x = ahead.x
            predicted_y = ahead.y
            predicted_vx = ahead.vx
            predicted_vy = ahead.vy

        if self._consecutive_lost >= self.config.lost_after_frames:
            self.controller.reset()
            mode = "lost"
            pid_step = PidStep(0.0, 0.0, 0.0, 0.0)
        else:
            if self.estimator.has_state:
                pid_step = self.controller.step(ahead.x, ahead.y, aim_x, aim_y)
            else:
                # No prior Kalman state — emit zero step instead of pulling
                # the cursor toward ROI origin.
                pid_step = PidStep(0.0, 0.0, 0.0, 0.0)
            mode = "track" if (target is not None or self.estimator.has_state) else "lost"

        control_end = now_ns()
        send_ns = control_end

        # NOTE: all subtractions below stay on the SERVER clock (recv_ns ..
        # send_ns and the in-between phase marks). We intentionally do not
        # subtract `packet.timestamp_capture_ns` or `timestamp_client_send_ns`
        # from any server-side timestamp — those live on the client wall clock
        # and are useless without NTP sync. The client owns end-to-end RTT
        # accounting and derives a network-only number by subtracting the
        # `server_processing_ms` we publish here.
        self.metrics.record_ns("decode_to_recv", recv_ns, infer_start)
        self.metrics.record_ns("infer", infer_start, infer_end)
        self.metrics.record_ns("track", infer_end, track_end)
        self.metrics.record_ns("control", track_end, control_end)
        self.metrics.record_ns("server_total", recv_ns, send_ns)
        self.metrics.record_ns("pose_infer_ms", infer_start, infer_end)
        self.metrics.record_ns("head_select_ms", head_select_start, head_select_end)
        self.metrics.record_value("head_valid_rate", 1.0 if keypoint_valid else 0.0)
        if keypoint_valid:
            self.metrics.record_value("head_confidence", head_conf)
        # keypoint_missing_count and track_id_switch_count are counters now —
        # incremented at the point of the event, not summarised here.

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
            prediction_valid=prediction_valid,
            predicted_x=predicted_x,
            predicted_y=predicted_y,
            predicted_vx=predicted_vx,
            predicted_vy=predicted_vy,
        )

    def _select_target(self, tracks: list[Track]) -> Optional[Track]:
        if not tracks:
            return None
        if self._active_target_id is not None:
            for track in tracks:
                if track.track_id == self._active_target_id:
                    return track
        return self.tracker.main_target(
            [t for t in tracks if t.confidence >= self.config.min_box_confidence]
        )


def _as_head_point(x: float, y: float, conf: float):
    # Local import to avoid a circular import at module-load (pose.keypoint_filter
    # imports head_selector.HeadPoint; keep that the source-of-truth).
    from .pose.head_selector import HeadPoint

    return HeadPoint(x=x, y=y, confidence=conf, valid_count=1, valid=True)
