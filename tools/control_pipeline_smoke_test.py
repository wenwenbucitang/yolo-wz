"""Smoke tests for the prediction/coasting + motion-shaping pass.

Pure Python — no torch, no display, no network. Run with:

    python3 tools/control_pipeline_smoke_test.py

Covers:
  A. Protocol round-trip with prediction_valid / predicted_x/y/vx/vy and
     back-compat decode of older packets that omit them.
  B. Pipeline: brief keypoint loss with Kalman state present → mode=track,
     valid=True, keypoint_valid=False, prediction_valid=True; after
     lost_after_frames consecutive misses → mode=lost.
  C. Executor target-selection priority: predicted > measured head > skip.
  D. Motion shaping: no overshoot (small + large error), velocity reset on
     stop() and on target_id change, dt-aware step size that preserves the
     px/s budget as FPS changes, and the burst / rate / accel clamps.

The mac and Windows executors share the same _shape_step helpers (one file
per platform but identical math), so we exercise the mac module by default;
the Windows module is also imported to confirm both APIs surface the same
ExecutorLimits fields.
"""
from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    server_proto = _import_module(ROOT / "yolo-server", "server.protocol", "server")
    mac_proto = _import_module(ROOT / "mac-app", "app.protocol", "app")
    win_proto = _import_module(ROOT / "win-app", "app.protocol", "app")
    mac_exec = _import_module(ROOT / "mac-app", "app.executor", "app")
    win_exec = _import_module(ROOT / "win-app", "app.executor", "app")

    _test_protocol_roundtrip(server_proto)
    _test_protocol_backcompat(server_proto)
    # mac/win protocol files duplicate the server schema; sanity-check that
    # the round-trip is symmetric across all three so a client built against
    # one cannot silently drop a field the other emits.
    _test_protocol_cross_decode(server_proto, mac_proto)
    _test_protocol_cross_decode(server_proto, win_proto)

    _test_pipeline_coasts_through_brief_loss()
    _test_pipeline_lost_after_threshold()

    _test_executor_prefers_prediction(mac_exec)
    _test_executor_falls_back_to_head(mac_exec)
    _test_executor_skips_when_nothing_valid(mac_exec)

    _test_motion_no_overshoot_small_error(mac_exec)
    _test_motion_no_overshoot_large_error(mac_exec)
    _test_motion_burst_clamp(mac_exec)
    _test_motion_rate_clamp(mac_exec)
    _test_motion_accel_clamp(mac_exec)
    _test_motion_velocity_reset_on_stop(mac_exec)
    _test_motion_velocity_reset_on_target_switch(mac_exec)
    _test_motion_dt_aware_step(mac_exec)

    # Confirm the Windows executor surfaces the same control knobs so the
    # YAML/CLI wiring in win-app/app/main.py stays in sync with mac-app.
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


def _build_pipeline(lost_after_frames: int = 5):
    detector = importlib.import_module("server.detector")
    tracker_mod = importlib.import_module("server.tracker")
    pipeline_mod = importlib.import_module("server.pipeline")
    controller_mod = importlib.import_module("server.controller")
    estimator_mod = importlib.import_module("server.estimator")
    common_mod = importlib.import_module("server.common")

    cfg = tracker_mod.TrackerConfig(track_buffer=lost_after_frames + 2)
    pipeline = pipeline_mod.InferencePipeline(
        detector=detector.NullDetector(),
        tracker=tracker_mod.ByteTracker(cfg),
        estimator=estimator_mod.KalmanEstimator2D(estimator_mod.KalmanConfig()),
        controller=controller_mod.PidController(controller_mod.PidConfig()),
        metrics=common_mod.MetricsRegistry(pipeline_mod.METRIC_SPECS),
        config=pipeline_mod.PipelineConfig(lost_after_frames=lost_after_frames),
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


def _run_pipeline_test(test_fn):
    sys.path.insert(0, str(ROOT / "yolo-server"))
    try:
        for name in list(sys.modules):
            if name == "server" or name.startswith("server."):
                sys.modules.pop(name, None)
        test_fn()
    finally:
        sys.path.remove(str(ROOT / "yolo-server"))


def _test_pipeline_coasts_through_brief_loss() -> None:
    def run():
        pipeline, packet = _build_pipeline(lost_after_frames=5)

        # Prime with a real head detection so the Kalman has state.
        first = pipeline.run(packet(0), recv_ns=1_000_000_000)
        _assert(first.keypoint_valid, "primer frame must produce keypoint_valid=True")
        _assert(first.prediction_valid, "primer frame should expose prediction once Kalman has state")

        # Now feed empty-detector frames so the pipeline must coast on
        # Kalman alone. _consecutive_lost stays < lost_after_frames.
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
            _assert(ctrl.predicted_x != 0.0 or ctrl.predicted_y != 0.0,
                    f"coast frame {i} must emit a predicted position from Kalman state")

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


# ---------- C. Executor target-selection ----------


def _make_client_control(executor_mod, **overrides):
    # The mac/win executor modules import their own ControlPacket type from
    # their app.protocol; reuse that so the dataclass call matches the slot
    # layout the executor expects.
    proto = importlib.import_module(executor_mod.__name__.split(".")[0] + ".protocol")
    return _make_control(proto, **overrides)


def _aim_ctx(executor_mod, roi_x=0.0, roi_y=0.0, scale=1.0):
    return executor_mod.AimContext(roi_x=roi_x, roi_y=roi_y, scale=scale)


def _test_executor_prefers_prediction(executor_mod) -> None:
    control = _make_client_control(
        executor_mod,
        prediction_valid=True,
        predicted_x=200.0,
        predicted_y=100.0,
        keypoint_valid=True,
        head_x=10.0,
        head_y=10.0,
    )
    target = executor_mod._resolve_target_point(control, _aim_ctx(executor_mod))
    _assert(target is not None, "target must resolve when prediction is valid")
    tx, ty = target
    _assert(_approx(tx, 200.0), f"prediction must beat raw head on x (got {tx})")
    _assert(_approx(ty, 100.0), f"prediction must beat raw head on y (got {ty})")


def _test_executor_falls_back_to_head(executor_mod) -> None:
    control = _make_client_control(
        executor_mod,
        prediction_valid=False,
        predicted_x=0.0,
        predicted_y=0.0,
        keypoint_valid=True,
        head_x=42.0,
        head_y=24.0,
    )
    target = executor_mod._resolve_target_point(control, _aim_ctx(executor_mod))
    _assert(target is not None, "target must resolve when only head keypoint is valid")
    tx, ty = target
    _assert(_approx(tx, 42.0), f"head_x fallback failed (got {tx})")
    _assert(_approx(ty, 24.0), f"head_y fallback failed (got {ty})")


def _test_executor_skips_when_nothing_valid(executor_mod) -> None:
    control = _make_client_control(
        executor_mod,
        prediction_valid=False,
        keypoint_valid=False,
    )
    target = executor_mod._resolve_target_point(control, _aim_ctx(executor_mod))
    _assert(target is None, "no movement when neither prediction nor head is valid")


# ---------- D. Motion shaping ----------


def _shape(executor_mod, error_x, error_y, dt_s, limits=None, state=None):
    limits = limits or executor_mod.ExecutorLimits()
    state = state or executor_mod._MotionState()
    step_x, step_y = executor_mod._shape_step(error_x, error_y, dt_s, limits, state)
    return step_x, step_y, state


def _test_motion_no_overshoot_small_error(executor_mod) -> None:
    # Tiny error must never produce a larger step.
    step_x, step_y, _ = _shape(executor_mod, 0.5, -0.5, 1 / 60)
    _assert(abs(step_x) <= 0.5 + 1e-6, "small +x error must not overshoot")
    _assert(abs(step_y) <= 0.5 + 1e-6, "small -y error must not overshoot")


def _test_motion_no_overshoot_large_error(executor_mod) -> None:
    # Big error closed in one shot must stop exactly at the target.
    limits = executor_mod.ExecutorLimits(
        max_dx=10_000.0, max_dy=10_000.0,
        max_rate_px_per_s=10_000_000.0,
        max_accel_px_per_s2=10_000_000_000.0,
        follow_time_s=1e-3,
        deadzone_px=0.0,
    )
    step_x, step_y, state = _shape(executor_mod, 300.0, -300.0, 1 / 60, limits=limits)
    _assert(abs(step_x) <= 300.0 + 1e-6, "step must not exceed error on x")
    _assert(abs(step_y) <= 300.0 + 1e-6, "step must not exceed error on y")
    # And velocity stays bounded — the overshoot clamp should also normalize
    # velocity to the actual step / dt so the next frame starts fresh.
    _assert(state.velocity_x <= limits.max_rate_px_per_s, "velocity_x must stay under rate cap after clamp")


def _test_motion_burst_clamp(executor_mod) -> None:
    # An absurd desired velocity must be sliced to max_dx per frame.
    limits = executor_mod.ExecutorLimits(
        max_dx=20.0, max_dy=20.0,
        max_rate_px_per_s=1_000_000.0,
        max_accel_px_per_s2=1_000_000_000.0,
        follow_time_s=1e-3,
        deadzone_px=0.0,
    )
    step_x, step_y, _ = _shape(executor_mod, 1000.0, -1000.0, 1 / 60, limits=limits)
    _assert(abs(step_x) <= 20.0 + 1e-6, f"burst clamp violated on x ({step_x})")
    _assert(abs(step_y) <= 20.0 + 1e-6, f"burst clamp violated on y ({step_y})")


def _test_motion_rate_clamp(executor_mod) -> None:
    # With acceleration unbounded and burst loose, the only limit left should
    # be max_rate_px_per_s. Step ≈ max_rate * dt.
    limits = executor_mod.ExecutorLimits(
        max_dx=10_000.0, max_dy=10_000.0,
        max_rate_px_per_s=1000.0,
        max_accel_px_per_s2=1_000_000_000.0,
        follow_time_s=1e-3,
        deadzone_px=0.0,
    )
    step_x, _, _ = _shape(executor_mod, 10_000.0, 0.0, 1 / 60, limits=limits)
    expected = 1000.0 / 60.0
    _assert(abs(step_x - expected) < 1.0, f"rate clamp wrong (got {step_x}, expected ≈{expected})")


def _test_motion_accel_clamp(executor_mod) -> None:
    # Starting from rest, a single frame must not jump straight to max rate.
    limits = executor_mod.ExecutorLimits(
        max_dx=10_000.0, max_dy=10_000.0,
        max_rate_px_per_s=1_000_000.0,
        max_accel_px_per_s2=6000.0,
        follow_time_s=1e-3,
        deadzone_px=0.0,
    )
    step_x, _, state = _shape(executor_mod, 10_000.0, 0.0, 1 / 60, limits=limits)
    # Δv ≤ accel * dt = 6000 / 60 = 100 px/s → step ≤ 100/60 ≈ 1.67 px
    expected_max = limits.max_accel_px_per_s2 / 60.0 / 60.0 + 1e-6
    _assert(step_x <= expected_max, f"accel clamp wrong (got {step_x}, expected ≤{expected_max})")
    _assert(state.velocity_x <= limits.max_accel_px_per_s2 / 60.0 + 1e-6,
            "velocity must ramp, not snap to max rate")


def _test_motion_velocity_reset_on_stop(executor_mod) -> None:
    state = executor_mod._MotionState()
    state.velocity_x = 500.0
    state.velocity_y = -500.0
    state.target_id = 7
    state.last_apply_ts_s = 1.0
    executor_mod._reset_motion(state)
    _assert(state.velocity_x == 0.0, "stop() must zero velocity_x")
    _assert(state.velocity_y == 0.0, "stop() must zero velocity_y")
    _assert(state.target_id is None, "stop() must clear target_id")
    _assert(state.last_apply_ts_s is None, "stop() must clear last_apply_ts_s")


def _test_motion_velocity_reset_on_target_switch(executor_mod) -> None:
    state = executor_mod._MotionState()
    state.velocity_x = 500.0
    state.velocity_y = 250.0
    state.target_id = 7

    # Same id → no reset.
    control_same = _make_client_control(executor_mod, track_id=7, target_id=7)
    executor_mod._sync_target_identity(state, control_same)
    _assert(state.velocity_x == 500.0, "same track_id must not zero velocity")
    _assert(state.target_id == 7, "same track_id must not change target_id")

    # Different id → reset everything.
    control_switch = _make_client_control(executor_mod, track_id=9, target_id=9)
    executor_mod._sync_target_identity(state, control_switch)
    _assert(state.velocity_x == 0.0, "target switch must zero velocity_x")
    _assert(state.velocity_y == 0.0, "target switch must zero velocity_y")
    _assert(state.target_id == 9, "target switch must adopt the new id")


def _test_motion_dt_aware_step(executor_mod) -> None:
    """Higher FPS must reduce per-frame step but keep the px/s budget.

    Simulate the same total elapsed time at 60 vs 120 FPS, starting from rest
    against the same large error. Total displacement should match within a
    small tolerance.
    """
    limits = executor_mod.ExecutorLimits(
        max_dx=10_000.0, max_dy=10_000.0,
        max_rate_px_per_s=3000.0,
        max_accel_px_per_s2=1_000_000.0,
        follow_time_s=1e-3,
        deadzone_px=0.0,
    )

    def simulate(fps: float, total_s: float = 0.2) -> float:
        state = executor_mod._MotionState()
        dt = 1.0 / fps
        steps = int(total_s * fps)
        displacement = 0.0
        for _ in range(steps):
            step_x, _ = executor_mod._shape_step(10_000.0, 0.0, dt, limits, state)
            displacement += step_x
        return displacement

    d60 = simulate(60.0)
    d120 = simulate(120.0)
    # The two displacements should agree closely — both saturate at max_rate
    # almost immediately, and the trapezoidal accel ramp is brief.
    _assert(abs(d60 - d120) < 5.0, f"FPS change broke px/s budget (60: {d60}, 120: {d120})")
    # Per-frame step at 120 FPS must be roughly half of 60 FPS.
    state60 = executor_mod._MotionState()
    state120 = executor_mod._MotionState()
    # Prime each so velocity is at steady state (call once to ramp).
    executor_mod._shape_step(10_000.0, 0.0, 1 / 60, limits, state60)
    executor_mod._shape_step(10_000.0, 0.0, 1 / 120, limits, state120)
    step60, _ = executor_mod._shape_step(10_000.0, 0.0, 1 / 60, limits, state60)
    step120, _ = executor_mod._shape_step(10_000.0, 0.0, 1 / 120, limits, state120)
    _assert(step120 < step60, f"higher FPS must reduce per-frame step (60: {step60}, 120: {step120})")
    # Ratio close to 2 (allow slack for accel ramp non-linearity).
    ratio = step60 / max(step120, 1e-9)
    _assert(1.5 < ratio < 2.5, f"per-frame step ratio (60/120) should be ≈2, got {ratio}")


# ---------- E. Cross-platform parity ----------


def _test_limits_surface_parity(mac_exec, win_exec) -> None:
    mac_limits = mac_exec.ExecutorLimits()
    win_limits = win_exec.ExecutorLimits()
    for field in (
        "max_dx",
        "max_dy",
        "max_rate_px_per_s",
        "max_accel_px_per_s2",
        "follow_time_s",
        "deadzone_px",
    ):
        _assert(hasattr(mac_limits, field), f"mac ExecutorLimits missing {field}")
        _assert(hasattr(win_limits, field), f"win ExecutorLimits missing {field}")
        _assert(
            getattr(mac_limits, field) == getattr(win_limits, field),
            f"ExecutorLimits.{field} default mismatch between mac and win",
        )


if __name__ == "__main__":
    raise SystemExit(main())
