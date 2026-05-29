"""Tests for the mac-app-C++ closed-loop target resolution.

The Mac executor regressed by consuming the server's open-loop `dx/dy`
(≈ `Kp·(head − ROI_center)`): with a fixed center-grab ROI and a static target,
that delta is constant, so applying it relatively every frame drifts the cursor
forever and never locks (the user-visible "cursor slowly slides left"). The fix
closes the loop on the absolute head position like win-app — these tests pin the
two halves of that:

  1. `_resolve_target_px` picks head / predicted / halt with the same priority
     and freshness gate as win-app `_resolve_target_point`, and crucially never
     reads `head_x/head_y` on a `keypoint_valid=False` frame (the server zeroes
     them, so blind use would snap the cursor to the ROI corner).
  2. Feeding `target − cursor` to a faithful model of the native mover CONVERGES
     into the deadzone and stays (locks), whereas the old constant-delta path
     diverges (drifts) — the regression and its fix, side by side.
"""
from __future__ import annotations

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.executor import AimContext, _resolve_target_px  # noqa: E402
from app.protocol import ControlPacket  # noqa: E402


def _control(
    *,
    keypoint_valid=True,
    head_x=0.0,
    head_y=0.0,
    prediction_valid=False,
    predicted_x=0.0,
    predicted_y=0.0,
    dx=0.0,
    dy=0.0,
    mode="track",
    valid=True,
) -> ControlPacket:
    return ControlPacket(
        frame_id=1,
        timestamp_capture_ns=0,
        timestamp_server_recv_ns=0,
        timestamp_infer_end_ns=0,
        timestamp_track_end_ns=0,
        timestamp_control_end_ns=0,
        timestamp_server_send_ns=0,
        valid=valid,
        target_id=0,
        dx=dx,
        dy=dy,
        confidence=1.0,
        mode=mode,
        latency_estimate_ms=0.0,
        head_x=head_x,
        head_y=head_y,
        keypoint_valid=keypoint_valid,
        prediction_valid=prediction_valid,
        predicted_x=predicted_x,
        predicted_y=predicted_y,
    )


# ROI is a centered 640 grab on a 3024x1964 retina display (scale 2.0), so its
# top-left sits at (1192, 662) in capture pixels — the live numbers from the bug
# report. roi_w/2 == 320 is the server's aim center, i.e. a head at head_x=320
# is dead-center and a head at head_x<320 sits left of center.
ROI_X, ROI_Y, SCALE = 1192.0, 662.0, 2.0
CTX = AimContext(roi_x=ROI_X, roi_y=ROI_Y, scale=SCALE)
MAX_AGE_MS = 40.0


class ResolveTargetTests(unittest.TestCase):
    def test_valid_keypoint_resolves_to_absolute_head(self):
        # Head left of the ROI center (200 < 320): the resolved target must be
        # an absolute pixel position, NOT a center-relative offset. This is what
        # lets the client close the loop and stop once the cursor arrives.
        ctrl = _control(keypoint_valid=True, head_x=200.0, head_y=300.0)
        target, ts = _resolve_target_px(ctrl, CTX, now_s=5.0, last_keypoint_ts_s=None, max_predict_age_ms=MAX_AGE_MS)
        self.assertEqual(target, (ROI_X + 200.0, ROI_Y + 300.0))
        self.assertEqual(ts, 5.0, "a fresh keypoint must re-anchor the freshness clock")

    def test_fresh_prediction_used_when_keypoint_missing(self):
        ctrl = _control(
            keypoint_valid=False, head_x=0.0, head_y=0.0,
            prediction_valid=True, predicted_x=210.0, predicted_y=305.0,
        )
        # Last real keypoint seen 30ms ago — within the 40ms budget.
        target, ts = _resolve_target_px(ctrl, CTX, now_s=5.030, last_keypoint_ts_s=5.0, max_predict_age_ms=MAX_AGE_MS)
        self.assertEqual(target, (ROI_X + 210.0, ROI_Y + 305.0))
        self.assertEqual(ts, 5.0, "coasting on a prediction must NOT advance the anchor")

    def test_missing_keypoint_never_reads_zeroed_head(self):
        # The trap: keypoint_valid=False frames carry head_x/head_y == 0. If the
        # resolver fell back to head it would aim at the ROI corner. With no
        # usable prediction it must halt (None) instead.
        ctrl = _control(keypoint_valid=False, head_x=0.0, head_y=0.0, prediction_valid=False)
        target, ts = _resolve_target_px(ctrl, CTX, now_s=5.0, last_keypoint_ts_s=5.0, max_predict_age_ms=MAX_AGE_MS)
        self.assertIsNone(target)
        self.assertEqual(ts, 5.0)

    def test_stale_prediction_halts(self):
        ctrl = _control(keypoint_valid=False, prediction_valid=True, predicted_x=210.0, predicted_y=305.0)
        # 41ms since the last real keypoint — past the 40ms budget → halt.
        target, _ = _resolve_target_px(ctrl, CTX, now_s=5.041, last_keypoint_ts_s=5.0, max_predict_age_ms=MAX_AGE_MS)
        self.assertIsNone(target, "stale prediction must halt, not coast on dead reckoning")

    def test_prediction_without_prior_keypoint_halts(self):
        # prediction_valid but we have never anchored a real keypoint → halt.
        ctrl = _control(keypoint_valid=False, prediction_valid=True, predicted_x=210.0, predicted_y=305.0)
        target, _ = _resolve_target_px(ctrl, CTX, now_s=5.0, last_keypoint_ts_s=None, max_predict_age_ms=MAX_AGE_MS)
        self.assertIsNone(target)


def _native_step(cursor_pt: float, delta_px: float, *, max_dx: float, deadzone_px: float, scale: float) -> float:
    """Faithful model of one native `apply_delta` on the default (direct, no-EMA,
    rate-not-binding) path: clamp the delta, kill it inside the deadzone, then
    move the cursor by delta/scale points. Returns the new cursor (points)."""
    d = max(-max_dx, min(max_dx, delta_px))
    if abs(d) < deadzone_px:
        d = 0.0
    return cursor_pt + d / scale


class ClosedLoopConvergenceTests(unittest.TestCase):
    MAX_DX = 256.0
    DEADZONE = 1.0

    def test_closed_loop_locks_on_and_holds(self):
        # Head sits left of center (200 < 320 == roi_w/2): target pixel 1392.
        target_px = ROI_X + 200.0
        ctrl = _control(keypoint_valid=True, head_x=200.0)
        # Start the cursor at the ROI center in points (where the crosshair is).
        cursor_pt = (ROI_X + 320.0) / SCALE
        for _ in range(200):
            target, _ = _resolve_target_px(ctrl, CTX, 0.0, None, MAX_AGE_MS)
            self.assertIsNotNone(target)
            delta_px = target[0] - cursor_pt * SCALE
            cursor_pt = _native_step(cursor_pt, delta_px, max_dx=self.MAX_DX, deadzone_px=self.DEADZONE, scale=SCALE)

        residual_px = abs(target_px - cursor_pt * SCALE)
        self.assertLessEqual(residual_px, self.DEADZONE, "cursor must settle onto the head and lock")

        # And it must HOLD: one more step from the locked position moves nothing.
        target, _ = _resolve_target_px(ctrl, CTX, 0.0, None, MAX_AGE_MS)
        held = _native_step(cursor_pt, target[0] - cursor_pt * SCALE, max_dx=self.MAX_DX, deadzone_px=self.DEADZONE, scale=SCALE)
        self.assertEqual(held, cursor_pt, "a locked cursor must not jitter")

    def test_closed_loop_moves_toward_target_first_frame(self):
        # Direction check: head left of center must drive the cursor LEFT toward
        # it (negative delta) — and, unlike the open-loop bug, the step shrinks
        # to zero as the cursor arrives rather than repeating forever.
        target_px = ROI_X + 200.0
        cursor_px_start = ROI_X + 320.0
        ctrl = _control(keypoint_valid=True, head_x=200.0)
        target, _ = _resolve_target_px(ctrl, CTX, 0.0, None, MAX_AGE_MS)
        first_delta = target[0] - cursor_px_start
        self.assertLess(first_delta, 0.0, "head left of center → move left toward it")
        self.assertAlmostEqual(first_delta, -120.0)

    def test_open_loop_constant_delta_drifts_forever(self):
        # Regression contrast: the OLD path fed the server's constant dx every
        # frame (here Kp·(head-center) with Kp=0.2, head 120px left of center →
        # dx = -24). With no cursor feedback the cursor never settles — it slides
        # left without bound. This is the exact "slowly moving left" symptom.
        server_dx = 0.2 * (200.0 - 320.0)  # = -24.0, constant every frame
        cursor_pt = (ROI_X + 320.0) / SCALE
        positions = []
        for _ in range(200):
            cursor_pt = _native_step(cursor_pt, server_dx, max_dx=self.MAX_DX, deadzone_px=self.DEADZONE, scale=SCALE)
            positions.append(cursor_pt)
        # Never settles: the last step still moved the cursor (the deadzone never
        # bites, because the input delta is constant, not error-based).
        self.assertNotAlmostEqual(positions[-1], positions[-2])
        # And it has slid far past the head (drifted off to the left).
        self.assertLess(cursor_pt * SCALE, ROI_X + 200.0 - 500.0)


if __name__ == "__main__":
    unittest.main()
