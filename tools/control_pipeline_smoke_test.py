"""Smoke tests for the instant-lock control pass.

Pure Python — no torch, no display, no network. Run with:

    python3 tools/control_pipeline_smoke_test.py

Covers:
  A. Protocol round-trip with prediction_valid / predicted_x/y/vx/vy and
     back-compat decode of older packets that omit them.
  B. Pipeline:
       - keypoint_valid frame: prediction_valid=False (server emits the
         prediction payload ONLY when the keypoint is missing, so the
         client never has to choose between two truths on a fresh frame).
       - brief keypoint loss with Kalman state present: mode=track,
         valid=True, keypoint_valid=False, prediction_valid=True.
       - lost_after_frames consecutive misses → mode=lost.
       - track-id switch immediately resets Kalman + filter + PID so the
         new id is not judged against the previous person's state.
       - filter_reject_reset_after consecutive rejects clears Kalman so
         the client stops coasting on a stale prediction.
  C. Executor target-selection:
       - keypoint_valid=True ALWAYS wins, even if prediction is also valid.
       - keypoint_valid=False + prediction_valid=True + age within
         max_predict_age_ms → coast on prediction.
       - prediction past max_predict_age_ms → halt (return None).
       - first frame with no prior keypoint → halt regardless of
         prediction_valid.
       - nothing valid → halt.

The mac and Windows executors are independent files but share the same
contract; we exercise mac by default and explicitly sanity-check Windows
for cross-platform parity of ExecutorLimits + _resolve_target_point.
"""
from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    server_proto = _import_module(ROOT / "yolo-server", "server.protocol", "server")
    mac_proto = _import_module(ROOT / "mac-app-C++", "app.protocol", "app")
    win_proto = _import_module(ROOT / "win-app", "app.protocol", "app")
    mac_exec = _import_module(ROOT / "mac-app-C++", "app.executor", "app")
    win_exec = _import_module(ROOT / "win-app", "app.executor", "app")

    _test_protocol_roundtrip(server_proto)
    _test_protocol_backcompat(server_proto)
    # mac/win protocol files duplicate the server schema; sanity-check that
    # the round-trip is symmetric across all three so a client built against
    # one cannot silently drop a field the other emits.
    _test_protocol_cross_decode(server_proto, mac_proto)
    _test_protocol_cross_decode(server_proto, win_proto)

    _test_pipeline_emits_no_prediction_on_fresh_keypoint()
    _test_pipeline_coasts_through_brief_loss()
    _test_pipeline_lost_after_threshold()
    _test_pipeline_track_switch_resets_state()
    _test_pipeline_filter_reject_resets_state()

    for mod in (mac_exec, win_exec):
        _test_executor_prefers_head(mod)
        _test_executor_uses_prediction_when_keypoint_missing(mod)
        _test_executor_halts_when_prediction_too_old(mod)
        _test_executor_halts_before_first_keypoint(mod)
        _test_executor_skips_when_nothing_valid(mod)

    _test_limits_surface_parity(mac_exec, win_exec)

    print("control pipeline smoke ok")
    return 0


# ---------- Helpers ----------


def _import_module(path: Path, module_name: str, clear_prefix: str):
    for name in list(sys.modules):
        if name == clear_prefix or name.startswith(clear_prefix + "."):
            sys.modules.pop(name, None)
    sys.path.insert(0, str(path))
    try:
        return importlib.import_module(module_name)
    finally:
        sys.path.remove(str(path))


def _assert(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def _approx(a: float, b: float, tol: float = 1e-6) -> bool:
    return abs(a - b) <= tol


# ---------- A. Protocol ----------


def _make_control(proto, **overrides):
    fields = dict(
        frame_id=7,
        timestamp_capture_ns=1,
        timestamp_server_recv_ns=2,
        timestamp_infer_end_ns=3,
        timestamp_track_end_ns=4,
        timestamp_control_end_ns=5,
        timestamp_server_send_ns=6,
        valid=True,
        target_id=11,
        dx=1.5,
        dy=-2.25,
        confidence=0.9,
        mode="track",
        latency_estimate_ms=12.5,
        target_type="head",
        track_id=11,
        head_x=123.0,
        head_y=456.0,
        head_confidence=0.8,
        keypoint_valid=True,
        prediction_valid=True,
        predicted_x=125.5,
        predicted_y=458.5,
        predicted_vx=600.0,
        predicted_vy=-300.0,
    )
    fields.update(overrides)
    return proto.ControlPacket(**fields)


def _test_protocol_roundtrip(proto) -> None:
    packet = _make_control(proto)
    decoded = proto.decode_control(proto.encode_control(packet))
    _assert(decoded.prediction_valid is True, "prediction_valid must survive round-trip")
    _assert(_approx(decoded.predicted_x, 125.5), "predicted_x must survive round-trip")
    _assert(_approx(decoded.predicted_y, 458.5), "predicted_y must survive round-trip")
    _assert(_approx(decoded.predicted_vx, 600.0), "predicted_vx must survive round-trip")
    _assert(_approx(decoded.predicted_vy, -300.0), "predicted_vy must survive round-trip")
    # Sanity: the pre-existing payload still round-trips alongside the new fields.
    _assert(_approx(decoded.head_x, 123.0), "head_x must survive round-trip")
    _assert(decoded.keypoint_valid is True, "keypoint_valid must survive round-trip")
    _assert(decoded.mode == "track", "mode must survive round-trip")


def _test_protocol_backcompat(proto) -> None:
    # Hand-build a v1-style header that lacks the prediction fields. The decoder
    # must default them rather than KeyError, so older servers/clients keep
    # talking to the new build.
    header = {
        "type": "control",
        "v": 1,
        "frame_id": 1,
        "timestamp_capture_ns": 0,
        "timestamp_server_recv_ns": 0,
        "timestamp_infer_end_ns": 0,
        "timestamp_track_end_ns": 0,
        "timestamp_control_end_ns": 0,
        "timestamp_server_send_ns": 0,
        "valid": True,
        "target_id": 1,
        "dx": 0.0,
        "dy": 0.0,
        "confidence": 0.0,
        "mode": "track",
        "latency_estimate_ms": 0.0,
    }
    body = json.dumps(header, separators=(",", ":")).encode("utf-8")
    import struct
    raw = struct.pack("!I", len(body)) + body
    decoded = proto.decode_control(raw)
    _assert(decoded.prediction_valid is False, "old packets must decode with prediction_valid=False")
    _assert(_approx(decoded.predicted_x, 0.0), "old packets must default predicted_x to 0.0")
    _assert(_approx(decoded.predicted_y, 0.0), "old packets must default predicted_y to 0.0")
    _assert(_approx(decoded.predicted_vx, 0.0), "old packets must default predicted_vx to 0.0")
    _assert(_approx(decoded.predicted_vy, 0.0), "old packets must default predicted_vy to 0.0")
    _assert(decoded.keypoint_valid is False, "old packets must default keypoint_valid to False")
    _assert(decoded.target_type == "head", "old packets must default target_type to 'head'")


def _test_protocol_cross_decode(server_proto, client_proto) -> None:
    """The server emits ControlPacket; the client decodes it. Both modules
    re-implement the schema, so verify a server-encoded packet round-trips
    through the client decoder without losing prediction fields."""
    packet = _make_control(server_proto, predicted_x=999.0, predicted_y=-1.0)
    encoded = server_proto.encode_control(packet)
    decoded = client_proto.decode_control(encoded)
    _assert(_approx(decoded.predicted_x, 999.0), "client must decode predicted_x from server payload")
    _assert(_approx(decoded.predicted_y, -1.0), "client must decode predicted_y from server payload")
    _assert(decoded.prediction_valid is True, "client must decode prediction_valid from server payload")


# ---------- B. Pipeline ----------


def _build_pipeline(lost_after_frames: int = 5, filter_reject_reset_after: int = 3):
    detector_mod = importlib.import_module("server.detector")
    tracker_mod = importlib.import_module("server.tracker")
    pipeline_mod = importlib.import_module("server.pipeline")
    controller_mod = importlib.import_module("server.controller")
    estimator_mod = importlib.import_module("server.estimator")
    common_mod = importlib.import_module("server.common")

    cfg = tracker_mod.TrackerConfig(track_buffer=lost_after_frames + 5)
    pipeline = pipeline_mod.InferencePipeline(
        detector=detector_mod.NullDetector(),
        tracker=tracker_mod.ByteTracker(cfg),
        estimator=estimator_mod.KalmanEstimator2D(estimator_mod.KalmanConfig()),
        controller=controller_mod.PidController(controller_mod.PidConfig()),
        metrics=common_mod.MetricsRegistry(pipeline_mod.METRIC_SPECS),
        config=pipeline_mod.PipelineConfig(
            lost_after_frames=lost_after_frames,
            filter_reject_reset_after=filter_reject_reset_after,
        ),
    )
    protocol = importlib.import_module("server.protocol")

    def packet(frame_id: int):
        ts = 1_000_000_000 + frame_id * 16_000_000
        return protocol.VideoPacket(
            frame_id=frame_id,
            timestamp_capture_ns=ts,
            timestamp_encode_ns=ts,
            timestamp_client_send_ns=ts,
            width=640, height=480,
            roi_x=0, roi_y=0, roi_w=640, roi_h=480,
            codec="jpeg", payload=b"",
        )

    return pipeline, packet


class _FixedDetector:
    """Returns a single PoseDetection per frame.

    Each entry in `frames` is either None (no detection) or a tuple
    ((bbox_cx, bbox_cy), (head_x, head_y)). Splitting bbox center from head
    point lets us keep ByteTrack happy (stable bbox → same track_id) while
    feeding the keypoint filter an outlier head — exactly the situation that
    exercises filter_reject_reset_after.
    """

    def __init__(self, frames, conf: float = 0.9, bbox_half: float = 20.0):
        self._frames = list(frames)
        self._conf = conf
        self._bbox_half = bbox_half
        self._i = 0

    def detect(self, _packet):
        if self._i >= len(self._frames):
            return []
        entry = self._frames[self._i]
        self._i += 1
        if entry is None:
            return []
        (cx, cy), (hx, hy) = entry
        det_mod = importlib.import_module("server.detector")
        return [
            det_mod.PoseDetection(
                detection_id=0,
                bbox_xyxy=(
                    cx - self._bbox_half, cy - self._bbox_half,
                    cx + self._bbox_half, cy + self._bbox_half,
                ),
                box_confidence=self._conf,
                class_id=0,
                keypoints_xy=[(hx, hy)],
                keypoints_conf=[self._conf],
                head_x=hx,
                head_y=hy,
                head_confidence=self._conf,
                keypoint_valid=True,
            )
        ]


def _run_pipeline_test(test_fn):
    sys.path.insert(0, str(ROOT / "yolo-server"))
    try:
        for name in list(sys.modules):
            if name == "server" or name.startswith("server."):
                sys.modules.pop(name, None)
        test_fn()
    finally:
        sys.path.remove(str(ROOT / "yolo-server"))


def _test_pipeline_emits_no_prediction_on_fresh_keypoint() -> None:
    """On a frame where the keypoint is valid, prediction_valid MUST be False.

    This is the contract that lets the client decide unambiguously: a fresh
    measurement always wins, no need to compare against a same-frame
    prediction that would otherwise be 30ms ahead of it.
    """

    def run():
        pipeline, packet = _build_pipeline()
        first = pipeline.run(packet(0), recv_ns=1_000_000_000)
        _assert(first.keypoint_valid is True, "primer frame must produce keypoint_valid=True")
        _assert(
            first.prediction_valid is False,
            "server must NOT emit prediction_valid=True on a fresh-keypoint frame "
            "(client should never have to pick between head and prediction)",
        )
        # And it should report the measured head, not zeros.
        _assert(first.head_x > 0.0 and first.head_y > 0.0, "head_x/head_y must be populated on fresh frame")

    _run_pipeline_test(run)


def _test_pipeline_coasts_through_brief_loss() -> None:
    def run():
        pipeline, packet = _build_pipeline(lost_after_frames=5)

        # Prime with a real head detection so the Kalman gets state.
        first = pipeline.run(packet(0), recv_ns=1_000_000_000)
        _assert(first.keypoint_valid, "primer frame must produce keypoint_valid=True")

        class _EmptyDetector:
            def detect(self, _packet):
                return []

        pipeline.detector = _EmptyDetector()
        for i in range(1, 5):  # 4 coast frames < lost_after_frames=5
            ctrl = pipeline.run(packet(i), recv_ns=1_000_000_000 + i * 16_000_000)
            _assert(ctrl.mode == "track", f"coast frame {i} must keep mode=track (got {ctrl.mode!r})")
            _assert(ctrl.valid is True, f"coast frame {i} must keep valid=True")
            _assert(ctrl.keypoint_valid is False, f"coast frame {i} must report keypoint_valid=False")
            _assert(ctrl.prediction_valid is True, f"coast frame {i} must expose prediction_valid=True")
            _assert(
                ctrl.predicted_x != 0.0 or ctrl.predicted_y != 0.0,
                f"coast frame {i} must emit a predicted position from Kalman state",
            )

    _run_pipeline_test(run)


def _test_pipeline_lost_after_threshold() -> None:
    def run():
        pipeline, packet = _build_pipeline(lost_after_frames=3)
        # Prime.
        pipeline.run(packet(0), recv_ns=1_000_000_000)

        class _EmptyDetector:
            def detect(self, _packet):
                return []

        pipeline.detector = _EmptyDetector()
        # Burn through lost_after_frames empties; the next frame must flip
        # to mode=lost with valid=False and the controller reset.
        for i in range(1, 5):
            ctrl = pipeline.run(packet(i), recv_ns=1_000_000_000 + i * 16_000_000)
            if i >= 3:
                _assert(ctrl.mode == "lost", f"frame {i} past threshold must be mode=lost")
                _assert(ctrl.valid is False, f"frame {i} past threshold must be valid=False")
                _assert(_approx(ctrl.dx, 0.0), f"lost frame {i} must emit dx=0")
                _assert(_approx(ctrl.dy, 0.0), f"lost frame {i} must emit dy=0")

    _run_pipeline_test(run)


def _test_pipeline_track_switch_resets_state() -> None:
    """When ByteTrack assigns a new track id mid-stream, the pipeline must
    drop the prior Kalman/filter/PID state on the same frame — otherwise the
    new track's first measurement is judged against the previous person's
    last head position and the client coasts on a stale prediction."""

    def run():
        # Use the real pipeline + a hand-rigged tracker so we can force the
        # track_id to flip on the second frame.
        detector_mod = importlib.import_module("server.detector")
        tracker_mod = importlib.import_module("server.tracker")
        pipeline_mod = importlib.import_module("server.pipeline")
        controller_mod = importlib.import_module("server.controller")
        estimator_mod = importlib.import_module("server.estimator")
        common_mod = importlib.import_module("server.common")
        proto = importlib.import_module("server.protocol")

        class _FakeTracker:
            """Emits a single Track whose id we control externally."""

            def __init__(self):
                self.next_id = 1
                self.next_head = (100.0, 100.0)

            def update(self, _detections):
                head_x, head_y = self.next_head
                tr = tracker_mod.Track(
                    track_id=self.next_id,
                    x1=head_x - 20.0,
                    y1=head_y - 20.0,
                    x2=head_x + 20.0,
                    y2=head_y + 20.0,
                    confidence=0.9,
                    class_id=0,
                    lost_count=0,
                    hits=1,
                    head_x=head_x,
                    head_y=head_y,
                    head_confidence=0.9,
                    keypoint_valid=True,
                )
                return [tr]

            def main_target(self, tracks):
                return tracks[0] if tracks else None

            def get_track(self, _track_id):
                # This fake keeps no track buffer: every update() emits one
                # brand-new Track whose id we set externally. The real
                # trackers' get_track answers "is my locked id still alive
                # within track_buffer?"; _select_target_with_lock only calls
                # it for an id that is NOT in the current frame's tracks. For
                # this fake that means the active id has been replaced — i.e.
                # fully evicted — so we return None. That forces the fall-
                # through to main_target, which is exactly the track-switch
                # (id 1 → 2) this test relies on to fire the Kalman/PID/filter
                # reset. A non-None return would take the "hold the bead"
                # path instead and the switch-reset assertions would fail.
                return None

        tracker = _FakeTracker()
        pipeline = pipeline_mod.InferencePipeline(
            detector=detector_mod.NullDetector(),
            tracker=tracker,
            estimator=estimator_mod.KalmanEstimator2D(estimator_mod.KalmanConfig()),
            controller=controller_mod.PidController(controller_mod.PidConfig()),
            metrics=common_mod.MetricsRegistry(pipeline_mod.METRIC_SPECS),
            config=pipeline_mod.PipelineConfig(),
        )

        def packet(fid: int):
            ts = 1_000_000_000 + fid * 16_000_000
            return proto.VideoPacket(
                frame_id=fid, timestamp_capture_ns=ts, timestamp_encode_ns=ts,
                timestamp_client_send_ns=ts, width=640, height=480,
                roi_x=0, roi_y=0, roi_w=640, roi_h=480, codec="jpeg", payload=b"",
            )

        # Frame 0: track_id=1 at (100,100) seeds Kalman.
        ctrl0 = pipeline.run(packet(0), recv_ns=1_000_000_000)
        _assert(ctrl0.track_id == 1, "primer must adopt track_id=1")
        _assert(pipeline.estimator.has_state, "Kalman must have state after primer frame")

        # Frame 1: new track_id=2 appears at (2000,2000). Distance from
        # (100,100) is ~2687 px — comfortably above the loose default jump
        # gate (max_jump_px=600, max_target_speed=30000 * 16ms ≈ 480), so
        # without the pre-accept reset of keypoint_filter._last_x/_last_y the
        # filter WOULD reject this frame and keypoint_valid would be False.
        # The reset clears that anchor so the new track's first head is
        # accepted and re-seeds Kalman from scratch.
        tracker.next_id = 2
        tracker.next_head = (2000.0, 2000.0)
        ctrl1 = pipeline.run(packet(1), recv_ns=1_000_000_000 + 16_000_000)
        _assert(ctrl1.track_id == 2, "must adopt new track_id=2")
        _assert(
            ctrl1.keypoint_valid is True,
            "new track's first head must be accepted; if False, the pre-accept "
            "keypoint_filter.reset() on track switch has regressed",
        )
        _assert(
            _approx(ctrl1.head_x, 2000.0) and _approx(ctrl1.head_y, 2000.0),
            "control must carry the new track's head, not coast on the old one",
        )

    _run_pipeline_test(run)


def _test_pipeline_filter_reject_resets_state() -> None:
    """After filter_reject_reset_after consecutive filter rejections, the
    pipeline must drop Kalman state so the next frame stops emitting a
    confident prediction. This is the bound on how long the client coasts on
    a stale trajectory after a series of bad measurements."""

    def run():
        pose_mod = importlib.import_module("server.pose.keypoint_filter")
        # Tight filter: anything more than 5 px away from the last accepted
        # point counts as a jump under the test's 16ms dt.
        kf = pose_mod.KeypointFilter(
            pose_mod.KeypointFilterConfig(
                min_head_conf=0.1,
                max_jump_px=5.0,
                max_jump_window_s=0.1,
                max_target_speed_px_per_s=0.0,  # disable adaptive bound
            )
        )

        detector_mod = importlib.import_module("server.detector")
        tracker_mod = importlib.import_module("server.tracker")
        pipeline_mod = importlib.import_module("server.pipeline")
        controller_mod = importlib.import_module("server.controller")
        estimator_mod = importlib.import_module("server.estimator")
        common_mod = importlib.import_module("server.common")
        proto = importlib.import_module("server.protocol")

        # Sequence: bbox stays anchored at (100,100) so ByteTrack keeps the
        # same track_id across all frames; only the head point jumps so the
        # KeypointFilter is what gates accept/reject.
        det = _FixedDetector(
            frames=[
                ((100.0, 100.0), (100.0, 100.0)),  # accepted, seeds Kalman
                ((100.0, 100.0), (500.0, 500.0)),  # rejected (head jump > 5 px)
                ((100.0, 100.0), (500.0, 500.0)),  # rejected
                ((100.0, 100.0), (500.0, 500.0)),  # rejected → triggers reset
                ((100.0, 100.0), (500.0, 500.0)),  # accepted (filter is fresh)
            ],
            bbox_half=40.0,  # generous IoU overlap so ByteTrack never re-IDs
        )
        pipeline = pipeline_mod.InferencePipeline(
            detector=det,
            tracker=tracker_mod.ByteTracker(tracker_mod.TrackerConfig(track_buffer=10)),
            estimator=estimator_mod.KalmanEstimator2D(estimator_mod.KalmanConfig()),
            controller=controller_mod.PidController(controller_mod.PidConfig()),
            metrics=common_mod.MetricsRegistry(pipeline_mod.METRIC_SPECS),
            config=pipeline_mod.PipelineConfig(filter_reject_reset_after=3),
            keypoint_filter=kf,
        )

        def packet(fid: int):
            ts = 1_000_000_000 + fid * 16_000_000
            return proto.VideoPacket(
                frame_id=fid, timestamp_capture_ns=ts, timestamp_encode_ns=ts,
                timestamp_client_send_ns=ts, width=640, height=480,
                roi_x=0, roi_y=0, roi_w=640, roi_h=480, codec="jpeg", payload=b"",
            )

        ctrl0 = pipeline.run(packet(0), recv_ns=1_000_000_000)
        _assert(ctrl0.keypoint_valid, "seed frame must produce keypoint_valid=True")
        _assert(pipeline.estimator.has_state, "Kalman must have state after seed")

        # Two rejects so far — Kalman should still hold prior state.
        for fid in (1, 2):
            ctrl = pipeline.run(packet(fid), recv_ns=1_000_000_000 + fid * 16_000_000)
            _assert(ctrl.keypoint_valid is False, f"frame {fid} should be rejected by filter")
            _assert(
                pipeline.estimator.has_state,
                f"Kalman must still hold state after {fid} rejects (< reset_after=3)",
            )

        # Third reject hits the threshold and clears state inside the same call.
        ctrl3 = pipeline.run(packet(3), recv_ns=1_000_000_000 + 3 * 16_000_000)
        _assert(ctrl3.keypoint_valid is False, "frame 3 should still be rejected")
        _assert(
            pipeline.estimator.has_state is False,
            "Kalman state must be cleared after filter_reject_reset_after consecutive rejects",
        )

        # Fourth frame: filter was reset, so the same point is now accepted
        # (no last_x/last_y to compare against) and Kalman is re-seeded.
        ctrl4 = pipeline.run(packet(4), recv_ns=1_000_000_000 + 4 * 16_000_000)
        _assert(ctrl4.keypoint_valid is True, "post-reset frame must be accepted")
        _assert(pipeline.estimator.has_state, "post-reset frame must re-seed Kalman state")

    _run_pipeline_test(run)


# ---------- C. Executor target-selection ----------


def _make_client_control(executor_mod, **overrides):
    proto = importlib.import_module(executor_mod.__name__.split(".")[0] + ".protocol")
    return _make_control(proto, **overrides)


def _aim_ctx(executor_mod, roi_x=0.0, roi_y=0.0, scale=1.0):
    return executor_mod.AimContext(roi_x=roi_x, roi_y=roi_y, scale=scale)


def _resolve(executor_mod, control, *, now_s, last_keypoint_ts_s, max_predict_age_ms=40.0):
    # win-app names it _resolve_target_point (screen px); mac-app-C++ names it
    # _resolve_target_px (capture px — the native mover applies /scale). With
    # the roi=0 / scale=1 AimContext used here the two spaces coincide, so the
    # same assertions pin the shared contract for both.
    resolve = getattr(executor_mod, "_resolve_target_point", None)
    if resolve is None:
        resolve = executor_mod._resolve_target_px
    return resolve(
        control, _aim_ctx(executor_mod), now_s, last_keypoint_ts_s, max_predict_age_ms
    )


def _test_executor_prefers_head(executor_mod) -> None:
    """keypoint_valid=True MUST win even when prediction is also valid.

    The server is supposed to omit prediction on fresh-keypoint frames, but
    the client must defend its own contract anyway: a measured head is more
    trustworthy than any Kalman extrapolation."""
    control = _make_client_control(
        executor_mod,
        keypoint_valid=True,
        head_x=42.0,
        head_y=24.0,
        prediction_valid=True,
        predicted_x=999.0,
        predicted_y=-999.0,
    )
    result, ts = _resolve(executor_mod, control, now_s=10.0, last_keypoint_ts_s=None)
    _assert(result is not None, "target must resolve on a fresh keypoint")
    tx, ty = result
    _assert(_approx(tx, 42.0), f"head_x must beat predicted_x (got {tx})")
    _assert(_approx(ty, 24.0), f"head_y must beat predicted_y (got {ty})")
    _assert(_approx(ts, 10.0), "fresh keypoint must refresh the freshness anchor to now")


def _test_executor_uses_prediction_when_keypoint_missing(executor_mod) -> None:
    """keypoint_valid=False but prediction_valid=True and we've had a recent
    keypoint → coast on the prediction. The freshness anchor must not move."""
    control = _make_client_control(
        executor_mod,
        keypoint_valid=False,
        head_x=0.0,
        head_y=0.0,
        prediction_valid=True,
        predicted_x=200.0,
        predicted_y=100.0,
    )
    result, ts = _resolve(
        executor_mod, control,
        now_s=10.020,             # 20ms after last keypoint
        last_keypoint_ts_s=10.0,  # well within max_predict_age_ms=40ms
        max_predict_age_ms=40.0,
    )
    _assert(result is not None, "must coast on prediction when within max_predict_age_ms")
    tx, ty = result
    _assert(_approx(tx, 200.0), f"predicted_x not used (got {tx})")
    _assert(_approx(ty, 100.0), f"predicted_y not used (got {ty})")
    _assert(_approx(ts, 10.0), "coasting must NOT refresh the freshness anchor")


def _test_executor_halts_when_prediction_too_old(executor_mod) -> None:
    """If no fresh keypoint has arrived within max_predict_age_ms, the cursor
    must halt rather than continue drifting along an outdated Kalman state."""
    control = _make_client_control(
        executor_mod,
        keypoint_valid=False,
        prediction_valid=True,
        predicted_x=200.0,
        predicted_y=100.0,
    )
    result, ts = _resolve(
        executor_mod, control,
        now_s=10.100,             # 100ms after last keypoint
        last_keypoint_ts_s=10.0,
        max_predict_age_ms=40.0,
    )
    _assert(result is None, "stale prediction must NOT move the cursor")
    _assert(_approx(ts, 10.0), "stale-prediction halt must not change the anchor")


def _test_executor_halts_before_first_keypoint(executor_mod) -> None:
    """Until we have seen at least one keypoint we have nothing to anchor the
    age check against — predictions alone must not move the cursor.

    Without this, an executor that starts up while the server is mid-coast
    on a previous session would silently follow whatever Kalman state the
    server happens to hold."""
    control = _make_client_control(
        executor_mod,
        keypoint_valid=False,
        prediction_valid=True,
        predicted_x=200.0,
        predicted_y=100.0,
    )
    result, ts = _resolve(
        executor_mod, control,
        now_s=10.0,
        last_keypoint_ts_s=None,  # never seen a keypoint
        max_predict_age_ms=40.0,
    )
    _assert(result is None, "must not coast on prediction with no prior keypoint anchor")
    _assert(ts is None, "anchor must stay None when nothing was applied")


def _test_executor_skips_when_nothing_valid(executor_mod) -> None:
    control = _make_client_control(
        executor_mod,
        keypoint_valid=False,
        prediction_valid=False,
    )
    result, ts = _resolve(
        executor_mod, control, now_s=10.0, last_keypoint_ts_s=10.0, max_predict_age_ms=40.0,
    )
    _assert(result is None, "no movement when neither prediction nor head is valid")
    _assert(_approx(ts, 10.0), "skip must not change the anchor")


# ---------- D. Cross-platform parity ----------


def _test_limits_surface_parity(mac_exec, win_exec) -> None:
    mac_limits = mac_exec.ExecutorLimits()
    win_limits = win_exec.ExecutorLimits()
    # max_predict_age_ms is intentionally EXCLUDED from the equality check:
    # win coasts 120 ms (its server prediction is velocity-extrapolated and
    # its planner clamps every step to the remaining error, so a long coast
    # is safe and required for fast targets under motion blur), while
    # mac-app-C++ keeps the legacy 40 ms. Both must still HAVE the field.
    for field in (
        "max_dx",
        "max_dy",
        "max_rate_px_per_s",
        "deadzone_px",
        "max_predict_age_ms",
    ):
        _assert(hasattr(mac_limits, field), f"mac ExecutorLimits missing {field}")
        _assert(hasattr(win_limits, field), f"win ExecutorLimits missing {field}")
        if field != "max_predict_age_ms":
            _assert(
                getattr(mac_limits, field) == getattr(win_limits, field),
                f"ExecutorLimits.{field} default mismatch between mac and win",
            )
    # Old motion-shaping knobs must NOT come back without an audit.
    for stale in ("max_accel_px_per_s2", "follow_time_s"):
        _assert(
            not hasattr(mac_limits, stale),
            f"mac ExecutorLimits still carries stale knob {stale!r}",
        )
        _assert(
            not hasattr(win_limits, stale),
            f"win ExecutorLimits still carries stale knob {stale!r}",
        )


if __name__ == "__main__":
    raise SystemExit(main())
