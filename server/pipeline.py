from __future__ import annotations

import math
from dataclasses import dataclass

from .common import MetricsRegistry, StatSpec
from .controller import PidController, PidStep
from .detector import Detector
from .estimator import KalmanEstimator2D
from .pose import HeadPoint, KeypointFilter, KeypointFilterConfig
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
    # Target ACQUISITION policy — only affects picking a NEW lead. An already-
    # locked target is held through dropouts via the track_buffer path and is
    # NOT re-scored here, so this never causes a lock to flicker.
    #
    # The shipped tracker.main_target() picks the longest-lived track wherever
    # it is in frame. That was fine for a 512 grab, but with a 640 FOV a long-
    # tracked EDGE person outranks a fresh CENTRAL one and hijacks the aim —
    # the "edge target steals control" failure. center_select_weight blends a
    # center-distance term into acquisition so the lead nearest the aim point
    # (what the PID drives to) wins. 1.0 = pure center distance; 0.0 = exact
    # legacy behaviour (longest-lived). The remainder weights box confidence
    # and track longevity, so ties near center still favour the stabler track.
    center_select_weight: float = 0.6
    # ── Assist zone (detection range ≠ control range) ────────────────────
    # The grab is 640 but the cursor should not be yanked toward a target just
    # because it is visible at the frame edge. This gates the PID OUTPUT by the
    # active head's distance from the aim center: full authority near center,
    # tapering to zero past the outer radius (detect-only / soft release). It
    # does NOT touch selection (center_select_weight) or the track lock
    # (track_buffer) — purely an output gain, so an off-center or re-acquired
    # target is approached gently instead of snapped to.
    #
    # NOTE for THIS architecture: weight at center is kept at 1.0 on purpose.
    # The loop is lag-dominated (see tools/follow_loop_sim.py); attenuating
    # near center would only add settling lag. We attenuate the EDGE, not the
    # core. Radii are in ROI pixels measured from the aim center; defaults
    # follow the 640 layering (outer 384², inner 256²).
    assist_zone_enabled: bool = True
    assist_outer_radius_px: float = 192.0  # beyond → weight 0 (detect-only / release)
    assist_inner_radius_px: float = 128.0  # within → full-strength band begins
    assist_edge_weight: float = 0.40  # weight at the inner-radius boundary
    assist_core_weight: float = 1.00  # weight at the aim center (full authority)
    assist_enter_sharpness: float = 10.0  # ramp-UP rate (1-exp(-k·dt)); 进入慢
    assist_exit_sharpness: float = 24.0  # ramp-DOWN rate; 退出快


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
    # Frames where the active track_id was kept alive across a momentary
    # tracker dropout (lost_count > 0 but still in track_buffer). Climbs
    # whenever the head was briefly invisible without the pipeline
    # switching targets — the lock-on equivalent of "we held the bead".
    StatSpec("track_lock_held_count", "count"),
    # Frames where keypoint_valid=False but the pipeline still emitted
    # mode=track + valid=true using the Kalman-ahead prediction. Each
    # one is a stop-event the client did NOT see (the per-frame "valid=
    # false → executor.stop()" stutter the new control loop fixes).
    StatSpec("prediction_hold_count", "count"),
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
        self._active_target_id: int | None = None
        self._last_head_xy: tuple[float, float] | None = None
        # Assist-zone output gain (temporally smoothed). Starts at 0 so the
        # first lock ramps in (进入慢); reset to 0 on lost / re-lock so a new
        # acquisition engages softly instead of snapping. _last_capture_ns
        # gives the frame dt for the frame-rate-independent ramp.
        self._assist_weight = 0.0
        self._last_capture_ns: int | None = None

    def new_session(self):
        """Share weights and bounded telemetry. Each stream has its own temporal state."""
        return InferencePipeline(
            self.detector,
            type(self.tracker)(self.tracker.config),
            KalmanEstimator2D(self.estimator.config),
            PidController(self.controller.config),
            self.metrics,
            self.config,
            KeypointFilter(self.keypoint_filter.config),
        )

    def reset(self) -> None:
        """Discard temporal state on a session change, keeping the loaded model."""
        self.tracker.reset()
        self.estimator.reset()
        self.controller.reset()
        self.keypoint_filter.reset()
        self._consecutive_lost = self._consecutive_filter_reject = 0
        self._active_target_id = self._last_head_xy = self._last_capture_ns = None
        self._assist_weight = 0.0

    def run(self, packet: VideoPacket, recv_ns: int) -> ControlPacket:
        infer_start = now_ns()
        detections = self.detector.detect(packet)
        infer_end = now_ns()

        tracks = self.tracker.update(detections)
        track_end = now_ns()

        # aim center: ROI center if present, else frame center. Computed
        # before target selection so acquisition can prefer the candidate
        # nearest the point the PID actually drives to (see _pick_target) —
        # the load-bearing fix once the grab widens to 640 and more off-center
        # candidates appear.
        if packet.roi_w > 0 and packet.roi_h > 0:
            aim_x = packet.roi_w / 2.0
            aim_y = packet.roi_h / 2.0
        else:
            aim_x = packet.width / 2.0
            aim_y = packet.height / 2.0

        # head_select cost: detector already computed head per detection;
        # tracker just copies it through. Surface a small constant so the
        # metric exists end-to-end (real cost lives inside the detector).
        head_select_start = now_ns()
        target, has_fresh_detection = self._select_target_with_lock(tracks, aim_x, aim_y)
        head_select_end = now_ns()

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

        if target is None:
            # No active lock AND nothing new to grab onto — step toward lost.
            # Kalman keeps state if it had any; the output branch below
            # decides whether the cursor still coasts on the prediction.
            self._consecutive_lost += 1
        elif not has_fresh_detection:
            # Active target lock survived this frame's tracker dropout
            # (lost_count > 0 but still within track_buffer). Do NOT
            # reset Kalman / PID / filter and do NOT switch active id —
            # the whole point of the lock is to absorb brief dropouts.
            # We still tick _consecutive_lost so the lost_after_frames
            # ceiling applies, but the cursor will be held by the
            # prediction branch below rather than going to mode=lost
            # on the very next frame.
            #
            # Counter discipline: `track_lock_held_count` covers this
            # case exclusively. We deliberately do NOT also bump
            # `keypoint_missing_count` here — that counter is now
            # scoped to "tracker matched a fresh bbox but the detector
            # gave us no usable head", which is a different fault
            # mode (likely model / head_selector issue) than "no
            # fresh detection at all this frame". Splitting them keeps
            # dashboards comparable before/after this change.
            self._consecutive_lost += 1
            self.metrics.increment("track_lock_held_count")
            target_id = target.track_id
            confidence = target.confidence
        else:
            # Fresh detection. Either the active id matched in this
            # frame's tracks, or main_target picked a new lead. Detect
            # track-id switch BEFORE handing the measurement to the
            # filter / Kalman: otherwise the new track's first head would
            # be judged against the previous person's last position (and
            # almost certainly rejected as a jump) and Kalman.update would
            # treat the measurement as a continuation of an unrelated
            # trajectory.
            if self._active_target_id is not None and target.track_id != self._active_target_id:
                self.metrics.increment("track_id_switch_count")
                self.estimator.reset()
                self.keypoint_filter.reset()
                self.controller.reset()
                self._consecutive_filter_reject = 0
                self._last_head_xy = None
            self._active_target_id = target.track_id
            target_id = target.track_id
            confidence = target.confidence

            if not target.keypoint_valid:
                # bbox refreshed but no usable head keypoints — same as
                # "missing head" for lost counting, but the active id and
                # Kalman state both stay intact for next frame.
                self._consecutive_lost += 1
                self.metrics.increment("keypoint_missing_count")
            else:
                ts_s = packet.timestamp_capture_ns / 1e9
                if self.keypoint_filter.accept(
                    HeadPoint(
                        target.head_x, target.head_y, target.head_confidence, target.visible_count, True
                    ),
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
                    # Sample rejected — the track is still alive, just don't
                    # trust this one measurement. Do NOT advance
                    # _consecutive_lost: that would mistake a few fast-motion
                    # outliers for losing the target. After
                    # filter_reject_reset_after consecutive rejects we reset
                    # Kalman/filter/PID so the next accepted sample re-locks
                    # rather than coasting on stale state.
                    self._consecutive_filter_reject += 1
                    self.metrics.increment("keypoint_filter_rejected_count")
                    if self._consecutive_filter_reject >= self.config.filter_reject_reset_after:
                        self.estimator.reset()
                        self.keypoint_filter.reset()
                        self.controller.reset()
                        self._consecutive_filter_reject = 0
                        self._last_head_xy = None

            if keypoint_valid and self._last_head_xy is not None:
                dx_px = head_x - self._last_head_xy[0]
                dy_px = head_y - self._last_head_xy[1]
                self.metrics.record_value("head_jump_px", (dx_px * dx_px + dy_px * dy_px) ** 0.5)
            if keypoint_valid:
                self._last_head_xy = (head_x, head_y)

        # Kalman one-shot predict-ahead. Used for two output paths:
        #   (a) measured-frame: PID error fed with predicted-ahead head
        #       (latency compensation), exactly the existing behaviour.
        #   (b) prediction-hold: keypoint missing, filter-rejected, or
        #       active-lock held without a fresh detection — PID still
        #       steps on Kalman state so the cursor coasts smoothly
        #       instead of stuttering.
        #
        # NOTE on what actually fixed the stutter: the *old* output
        # block already emitted mode=track + valid=true on a single
        # missing-keypoint frame whenever has_state was True. The user-
        # visible "valid=false → executor.stop" was driven by paths
        # that knocked has_state back to False:
        #   - filter_reject_reset_after consecutive rejects → reset
        #     Kalman → next frame has_state=False → mode=lost.
        #   - active track temporarily disappears from update()'s
        #     output → _select_target falls through to main_target →
        #     track switch reset → same cascade.
        # The load-bearing fixes are upstream of this block — the
        # head_confidence sum_w/valid_count口径 cuts filter rejects,
        # and _select_target_with_lock + tracker.get_track stops the
        # spurious track switches. This branch is the conservative
        # backstop: even if has_state is unexpectedly True with no
        # current measurement, we still walk the cursor.
        #
        # EXTRAPOLATED coast: the horizon is latency compensation PLUS the
        # time elapsed since the Kalman last accepted a measurement. On a
        # measured frame that elapsed term is ~0 (update just ran) and this
        # is exactly the old behaviour. On hold/reject frames it grows each
        # frame, so the predicted aim point keeps moving WITH the target's
        # velocity instead of freezing where it was last seen — a fast
        # target under motion blur used to walk away from a frozen
        # prediction within 2-3 frames (the cursor visibly stalls), which
        # violates the first priority: keep up, never lose. The estimator's
        # max_prediction_offset_px clamp (150 px) bounds how far this can
        # extrapolate, and lost_after_frames still caps total coast time.
        extra_coast_s = 0.0
        last_update_ts = self.estimator.last_update_ts_s
        if last_update_ts is not None:
            extra_coast_s = packet.timestamp_capture_ns / 1e9 - last_update_ts
            extra_coast_s = min(0.5, max(0.0, extra_coast_s))
        horizon_s = self.config.latency_compensation_ms / 1000.0 + extra_coast_s
        ahead = self.estimator.predict_ahead(horizon_s)
        # Published so the client can extrapolate the RESIDUAL latency this
        # horizon did not cover: its own (now − capture_ts) minus this value,
        # along predicted_vx/vy. Capture clock and apply clock live on the
        # client machine in both local and remote mode, so that subtraction is
        # clock-skew-free there — this is the one number it cannot derive.
        pred_horizon_ms = horizon_s * 1000.0

        kalman_has_state = self.estimator.has_state
        within_lost = self._consecutive_lost < self.config.lost_after_frames

        # Frame dt for the assist-zone ramp (frame-rate independent). Uses the
        # client capture clock delta between consecutive frames; clamped so a
        # late/dropped frame can't make the gain jump.
        if self._last_capture_ns is not None:
            dt_s = (packet.timestamp_capture_ns - self._last_capture_ns) / 1e9
            dt_s = min(0.1, max(1e-3, dt_s))
        else:
            dt_s = 1.0 / 60.0
        self._last_capture_ns = packet.timestamp_capture_ns

        aim_weight = 1.0
        if not within_lost or not kalman_has_state:
            # Either out of patience (no head for lost_after_frames) or
            # never locked on in the first place — stop output cleanly.
            self.controller.reset()
            # Drop the assist gain so the NEXT acquisition ramps in softly
            # (进入慢) rather than snapping at whatever weight we left off at.
            self._assist_weight = 0.0
            mode = "lost"
            pid_step = PidStep(0.0, 0.0, 0.0, 0.0)
        else:
            pid_step = self.controller.step(ahead.x, ahead.y, aim_x, aim_y, dt_s=dt_s)
            mode = "track"
            if self.config.assist_zone_enabled:
                # Gate the PID output by the active head's distance from the
                # aim center: full authority near center, tapering to 0 past
                # the outer radius. Detection range (640) ≠ control range.
                pid_step = self._apply_assist_zone(pid_step, ahead, aim_x, aim_y, dt_s)
                # The live client follows predicted_x/y directly (it never
                # consumes dx/dy), so scaling only the PID output above left
                # the assist zone with NO effect on the real cursor. Publish
                # the same smoothed weight so the executor applies the
                # designed authority taper to its own step. Clamped to [0,1]:
                # w>1 would let the client step PAST its remaining error and
                # break the planner's no-overshoot invariant.
                aim_weight = min(1.0, max(0.0, self._assist_weight))
            # The smoothed, latency-compensated aim point is published on
            # EVERY track frame, not just hold frames. The Windows client
            # aims the cursor at a point (not at dx/dy); giving it only the
            # raw per-frame keypoint meant every pixel of detection noise
            # went straight to SetCursorPos. With predicted_x/y always
            # available, the client can follow the Kalman output — same
            # trajectory on fresh and hold frames, no stutter at the
            # boundary between the two. `prediction_valid` keeps its
            # original, narrower meaning ("this frame is a coast/hold
            # frame") so existing age-gating logic is untouched.
            predicted_x = ahead.x
            predicted_y = ahead.y
            predicted_vx = ahead.vx
            predicted_vy = ahead.vy
            if not keypoint_valid:
                # Server is holding the cursor on the predicted head this
                # frame. Surface it both as a counter (so the new "no per-
                # frame stop" behaviour shows up in metrics) and via the
                # existing prediction_valid bit on the packet (diagnostic
                # for client-side dashboards; control logic does NOT branch
                # on it — valid=true is enough to keep executing).
                self.metrics.increment("prediction_hold_count")
                prediction_valid = True

        control_end = now_ns()
        send_ns = control_end

        # NOTE: all subtractions below stay on the SERVER clock (recv_ns ..
        # send_ns and the in-between phase marks). We intentionally do not
        # subtract `packet.timestamp_capture_ns` or `timestamp_client_send_ns`
        # from any server-side timestamp — those live on the client wall clock
        # and are useless without NTP sync. The client owns end-to-end RTT
        # accounting and derives a network-only number by subtracting the
        # `server_processing_ms` we publish here.
        self.metrics.record_ns("queue_wait", recv_ns, infer_start)
        self.metrics.record_ns("infer", infer_start, infer_end)
        self.metrics.record_ns("track", infer_end, track_end)
        self.metrics.record_ns("control", track_end, control_end)
        self.metrics.record_ns("server_total", recv_ns, send_ns)
        self.metrics.record_ns("target_select_ms", head_select_start, head_select_end)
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
            pred_horizon_ms=pred_horizon_ms,
            aim_weight=aim_weight,
        )

    def _select_target_with_lock(
        self, tracks: list[Track], aim_x: float, aim_y: float
    ) -> tuple[Track | None, bool]:
        """Pick this frame's target and report whether it has a fresh detection.

        Returns ``(target, has_fresh_detection)``:

          - ``(Track, True)`` — active id matched in this frame's ``tracks``
            (a brand-new detection arrived), or no active id existed yet
            and ``main_target`` picked a new lead. Caller will (re)set the
            active id and feed the measurement into Kalman/filter/PID.
          - ``(Track, False)`` — active id was NOT in this frame's tracks
            list, but the tracker still has it buffered within
            ``track_buffer`` (``lost_count > 0``). The caller MUST NOT
            switch active id or reset state; this is the "hold the bead
            through a momentary dropout" path that prevents target
            ID-flips on every transient keypoint loss. Carried Track
            fields (head_x/head_y/keypoint_valid) reflect the LAST
            observed values and must not be treated as a fresh measurement.
          - ``(None, False)`` — no active id (or it's been evicted from the
            buffer entirely) AND ``main_target`` found nothing to lock on.

        Acceptance for the active-id lock: a prior reviewer flagged that
        the older ``_select_target`` returned the active track only when
        it appeared in this frame's ``tracks`` (``lost_count == 0`` filter
        in ``Tracker.update``). One dropped frame on the active track and
        we'd fall through to ``main_target`` and switch targets — the
        direct cause of ``track_id_switch_count`` climbing under brief
        occlusion. This method asks the tracker via ``get_track`` instead,
        which still respects ``track_buffer`` for eviction.
        """
        if self._active_target_id is not None:
            for track in tracks:
                if track.track_id == self._active_target_id:
                    return track, True
            buffered = self.tracker.get_track(self._active_target_id)
            if buffered is not None:
                return buffered, False
            # Active id has been fully evicted from track_buffer. Do NOT
            # clear self._active_target_id here — the run() track-switch
            # check needs the stale id to compare against whatever
            # main_target picks next, so it can fire the Kalman / PID /
            # filter reset. Without that reset, the first frame after a
            # new acquisition would feed Kalman a measurement on top of
            # the previous target's stale state and the PID would step
            # at its output_limit on frame one. The id is overwritten
            # by run() once a fresh main_target choice is committed.
        candidate = self._pick_target(
            [t for t in tracks if t.confidence >= self.config.min_box_confidence],
            aim_x,
            aim_y,
        )
        if candidate is None:
            return None, False
        return candidate, True

    def _pick_target(self, candidates: list[Track], aim_x: float, aim_y: float) -> Track | None:
        """Choose this frame's NEW lead from the confidence-gated candidates.

        With ``center_select_weight == 0`` this defers to the tracker's own
        ``main_target`` (longest-lived) for byte-identical legacy behaviour.
        Otherwise it scores each candidate with ``_acquire_score`` so the lead
        nearest the aim center wins, and falls back to ``main_target`` if the
        list is empty.
        """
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

    def _apply_assist_zone(
        self, step: PidStep, ahead, aim_x: float, aim_y: float, dt_s: float
    ) -> PidStep:
        """Scale the PID output by the smoothed assist-zone gain.

        Spatial shaping: full ``assist_core_weight`` near the aim center,
        smoothstep-tapered to ``assist_edge_weight`` at the inner radius, then
        to 0 at the outer radius (detect-only / soft release). Temporal
        shaping: the gain ramps toward that spatial target with
        ``assist_enter_sharpness`` when rising and ``assist_exit_sharpness``
        when falling (进入慢, 退出快), both frame-rate independent. Returns a new
        PidStep with dx/dy scaled; error fields pass through for diagnostics.
        """
        dist = ((ahead.x - aim_x) ** 2 + (ahead.y - aim_y) ** 2) ** 0.5
        target_w = self._assist_zone_weight(dist)
        sharp = (
            self.config.assist_enter_sharpness
            if target_w > self._assist_weight
            else self.config.assist_exit_sharpness
        )
        self._assist_weight += (target_w - self._assist_weight) * (1.0 - math.exp(-sharp * dt_s))
        w = self._assist_weight
        return PidStep(step.dx * w, step.dy * w, step.error_x, step.error_y)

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
