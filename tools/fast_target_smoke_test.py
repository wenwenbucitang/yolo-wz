"""Fast-target smoke tests — the "never lose a fast mover" contract.

Pure Python, no torch/network/display. Run with:

    python3 tools/fast_target_smoke_test.py

Priority order under test (per project direction): 跟得上 → 跟得紧 → 锁得死/
不丢失 → 防过冲/防抖. Every scenario here is a way a FAST target used to
shake the system off; each must now hold.

Covers:
  A. ByteTracker @ high speed:
       - same track_id maintained at per-frame displacements that zero out
         bbox IoU (motion-compensated association + distance rescue).
       - id survives a multi-frame detection dropout mid-flight (projected
         search box).
       - motion_assoc=False reproduces the legacy ID-switch (guards that the
         new path is actually the thing fixing it).
  B. KalmanEstimator2D divergence recovery preserves velocity:
       - sustained ultra-fast motion: predict_ahead keeps a same-sign lead
         (a v=0 re-seed loop would pin it at zero).
  C. Pipeline extrapolated coast:
       - during a dropout burst the emitted predicted_x ADVANCES frame over
         frame along the target's velocity instead of freezing.
  D. End-to-end client chase at 3000 px/s with a 4-frame dropout burst:
       - the cursor keeps moving through the dropout and re-converges,
         never trailing more than a screen-relevant bound.
"""
from __future__ import annotations

import importlib
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _import_with_path(path: Path, module_name: str, clear_prefix: str):
    for name in list(sys.modules):
        if name == clear_prefix or name.startswith(clear_prefix + "."):
            sys.modules.pop(name, None)
    sys.path.insert(0, str(path))
    try:
        return importlib.import_module(module_name)
    finally:
        sys.path.remove(str(path))


def _assert(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


# ---------------------------------------------------------------- A. tracker

def _det_mod():
    return importlib.import_module("server.detector")


def _make_det(cx: float, cy: float, half: float = 50.0, conf: float = 0.9):
    det = _det_mod()
    return det.PoseDetection(
        detection_id=0,
        bbox_xyxy=(cx - half, cy - half, cx + half, cy + half),
        box_confidence=conf,
        class_id=0,
        keypoints_xy=[(cx, cy - half * 0.6)],
        keypoints_conf=[conf],
        head_x=cx,
        head_y=cy - half * 0.6,
        head_confidence=conf,
        keypoint_valid=True,
    )


def test_tracker_holds_id_at_high_speed() -> None:
    tracker_mod = importlib.import_module("server.tracker")
    # 120 px/frame on a 100 px-wide box → consecutive boxes do NOT overlap
    # (IoU = 0). Legacy association would re-id every frame.
    tr = tracker_mod.ByteTracker(tracker_mod.TrackerConfig())
    ids = set()
    x = 100.0
    for k in range(20):
        tracks = tr.update([_make_det(x, 200.0)])
        _assert(len(tracks) == 1, f"frame {k}: expected exactly 1 track, got {len(tracks)}")
        ids.add(tracks[0].track_id)
        x += 120.0
    _assert(
        len(ids) == 1,
        f"track_id must survive 120 px/frame motion (7200 px/s @60FPS); saw ids={ids}",
    )


def test_tracker_survives_dropout_mid_flight() -> None:
    tracker_mod = importlib.import_module("server.tracker")
    tr = tracker_mod.ByteTracker(tracker_mod.TrackerConfig())
    x = 100.0
    tid = None
    for _ in range(6):  # establish velocity
        tracks = tr.update([_make_det(x, 200.0)])
        tid = tracks[0].track_id
        x += 90.0
    for _ in range(3):  # detector blind (motion blur burst); target keeps moving
        tr.update([])
        x += 90.0
    tracks = tr.update([_make_det(x, 200.0)])  # reappears ~360 px further on
    _assert(len(tracks) == 1, "exactly one track after dropout re-acquire")
    _assert(
        tracks[0].track_id == tid,
        f"id must survive a 3-frame dropout at 90 px/frame (projected search box); "
        f"got {tracks[0].track_id} != {tid}",
    )


def test_legacy_assoc_still_switches_id() -> None:
    """Meta-test: with motion_assoc disabled the same scenario MUST re-id —
    proving the new path is what holds the lock (not an accident)."""
    tracker_mod = importlib.import_module("server.tracker")
    tr = tracker_mod.ByteTracker(tracker_mod.TrackerConfig(motion_assoc=False))
    ids = set()
    x = 100.0
    for _ in range(6):
        tracks = [t for t in tr.update([_make_det(x, 200.0)])]
        if tracks:
            ids.add(tracks[0].track_id)
        x += 120.0
    _assert(
        len(ids) > 1,
        "legacy (motion_assoc=false) should ID-switch at 120 px/frame — if it "
        "doesn't, this smoke test's fast-motion scenario is too easy",
    )


# ------------------------------------------------------------- B. estimator

def test_innovation_reset_preserves_velocity() -> None:
    est_mod = importlib.import_module("server.estimator")
    est = est_mod.KalmanEstimator2D(est_mod.KalmanConfig())
    dt = 1.0 / 60.0
    # 3500 px/s: per-frame innovation ≈ 58 px > gate(50). With a v=0 re-seed
    # this would re-trigger every frame and predict_ahead would never lead.
    x = 0.0
    for k in range(30):
        est.update(x, 0.0, k * dt)
        x += 3500.0 * dt
    ahead = est.predict_ahead(0.030)
    filt = est.predict_ahead(0.0)
    _assert(ahead.vx > 1000.0, f"velocity must survive divergence recovery (vx={ahead.vx:.0f})")
    _assert(
        ahead.x - filt.x > 20.0,
        f"predict_ahead must lead a 3500 px/s target (lead={ahead.x - filt.x:.1f}px)",
    )


# -------------------------------------------------------------- C. pipeline

def test_pipeline_coast_extrapolates() -> None:
    detector_mod = importlib.import_module("server.detector")
    tracker_mod = importlib.import_module("server.tracker")
    pipeline_mod = importlib.import_module("server.pipeline")
    controller_mod = importlib.import_module("server.controller")
    estimator_mod = importlib.import_module("server.estimator")
    common_mod = importlib.import_module("server.common")
    proto = importlib.import_module("server.protocol")

    class _ScriptedDetector:
        def __init__(self):
            self.x = 100.0
            self.blind = False

        def detect(self, _packet):
            if self.blind:
                return []
            return [_make_det(self.x, 200.0)]

    det = _ScriptedDetector()
    pipeline = pipeline_mod.InferencePipeline(
        detector=det,
        tracker=tracker_mod.ByteTracker(tracker_mod.TrackerConfig()),
        estimator=estimator_mod.KalmanEstimator2D(estimator_mod.KalmanConfig()),
        controller=controller_mod.PidController(controller_mod.PidConfig()),
        metrics=common_mod.MetricsRegistry(pipeline_mod.METRIC_SPECS),
        config=pipeline_mod.PipelineConfig(lost_after_frames=30),
    )

    def packet(fid: int):
        ts = 1_000_000_000 + fid * 16_666_667
        return proto.VideoPacket(
            frame_id=fid, timestamp_capture_ns=ts, timestamp_encode_ns=ts,
            timestamp_client_send_ns=ts, width=640, height=480,
            roi_x=0, roi_y=0, roi_w=640, roi_h=480, codec="jpeg", payload=b"",
        )

    # Prime with steady 30 px/frame motion (1800 px/s) so Kalman locks the velocity.
    fid = 0
    for _ in range(12):
        pipeline.run(packet(fid), recv_ns=fid)
        det.x += 30.0
        fid += 1

    # Dropout burst: detector blind 4 frames. The emitted prediction must
    # keep advancing in the motion direction (extrapolated coast), not freeze.
    det.blind = True
    preds = []
    for _ in range(4):
        ctrl = pipeline.run(packet(fid), recv_ns=fid)
        _assert(ctrl.mode == "track", "must hold mode=track through a short dropout")
        _assert(ctrl.prediction_valid, "dropout frames must carry prediction_valid=True")
        preds.append(ctrl.predicted_x)
        fid += 1
    advances = [preds[i + 1] - preds[i] for i in range(len(preds) - 1)]
    _assert(
        all(a > 10.0 for a in advances),
        f"predicted_x must ADVANCE ≈30 px/frame during dropout (got deltas {advances})",
    )


# ------------------------------------------------- D. end-to-end client chase

def test_client_chase_3000px_s_with_dropout() -> None:
    app_exec = _import_with_path(ROOT / "win-app", "app.executor", "app")
    proto = _import_with_path(ROOT / "win-app", "app.protocol", "app")
    est_mod = importlib.import_module("server.estimator")

    import random
    rng = random.Random(5)
    dt = 1.0 / 60.0
    est = est_mod.KalmanEstimator2D(est_mod.KalmanConfig())
    lim = app_exec.ExecutorLimits()
    planner = app_exec.FollowPlanner(lim)
    ctx = app_exec.AimContext(roi_x=0.0, roi_y=0.0, scale=1.0)

    def pkt(kp_valid, head, pred):
        return proto.ControlPacket(
            frame_id=0, timestamp_capture_ns=0, timestamp_server_recv_ns=0,
            timestamp_infer_end_ns=0, timestamp_track_end_ns=0,
            timestamp_control_end_ns=0, timestamp_server_send_ns=0,
            valid=True, target_id=1, dx=0.0, dy=0.0, confidence=0.9,
            mode="track", latency_estimate_ms=0.0, keypoint_valid=kp_valid,
            head_x=head, head_y=0.0, prediction_valid=not kp_valid,
            predicted_x=pred, predicted_y=0.0,
        )

    selector = app_exec.AimSelector(lim)
    v = 3000.0
    target = 0.0
    cursor = 0.0
    worst_gap_moving = 0.0
    last_update_ts = 0.0
    for k in range(150):
        now = k * dt
        target += v * dt
        blind = 60 <= k < 64  # 4-frame blur burst mid-flight
        if not blind:
            meas = target + rng.gauss(0, 2.5)
            est.update(meas, 0.0, now)
            last_update_ts = now
        coast = max(0.0, now - last_update_ts)
        ahead = est.predict_ahead(0.030 + coast)
        control = pkt(not blind, meas if not blind else 0.0, ahead.x)

        point = selector.select(control, ctx, now)
        _assert(point is not None, f"frame {k}: aim must resolve (blind={blind})")
        step, _ = planner.plan(point[0] - cursor, 0.0, now)
        cursor += step
        if k > 30:
            worst_gap_moving = max(worst_gap_moving, abs(target - cursor))
    _assert(
        worst_gap_moving < 220.0,
        f"cursor must stay within ~loop-latency reach of a 3000 px/s target "
        f"through a 4-frame dropout (worst gap {worst_gap_moving:.0f}px)",
    )
    _assert(abs(target - cursor) < 120.0, "must re-converge after the dropout")


def main() -> int:
    sys.path.insert(0, str(ROOT / "yolo-server"))
    try:
        for name in list(sys.modules):
            if name == "server" or name.startswith("server."):
                sys.modules.pop(name, None)
        test_tracker_holds_id_at_high_speed()
        test_tracker_survives_dropout_mid_flight()
        test_legacy_assoc_still_switches_id()
        test_innovation_reset_preserves_velocity()
        test_pipeline_coast_extrapolates()
        test_client_chase_3000px_s_with_dropout()
    finally:
        sys.path.remove(str(ROOT / "yolo-server"))
    print("fast target smoke ok")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
