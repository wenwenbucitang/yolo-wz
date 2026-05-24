from __future__ import annotations

import ctypes
import time
from ctypes import wintypes
from dataclasses import dataclass
from typing import Optional

from .protocol import ControlPacket


@dataclass(slots=True)
class ExecutorLimits:
    """Per-frame motion bounds for the direct cursor path.

    Design: this stack prioritises *instant lock-on* over smoothness. We
    apply only the bare minimum that prevents OS-level glitches:

      * `max_dx` / `max_dy` — single-frame burst clamp so one delayed packet
        cannot teleport the cursor across the screen.
      * `max_rate_px_per_s` — long-term px/s budget so a stream of large
        deltas cannot saturate `SetCursorPos` faster than the OS can render.
      * `deadzone_px` — silence sub-pixel jitter at rest.
      * `max_predict_age_ms` — how long the executor is willing to coast on
        Kalman-predicted points after the last real keypoint was seen. Past
        this the executor halts rather than drift along a stale trajectory.

    There is intentionally NO velocity / acceleration / follow-time state:
    every frame we close as much of the measured error as the burst and
    rate clamps allow.
    """

    max_dx: float = 256.0
    max_dy: float = 256.0
    max_rate_px_per_s: float = 18000.0
    deadzone_px: float = 1.0
    max_predict_age_ms: float = 40.0


@dataclass(slots=True)
class AimContext:
    """Where the most recent video frame was captured from, in *screen pixels*,
    plus the display's backing scale (1.0 on Windows, kept for API symmetry).

    The executor uses this to convert the server's head_x/head_y (which live
    in the captured ROI image, origin at the ROI top-left) into absolute
    screen coordinates that `SetCursorPos` can consume.
    """

    roi_x: float
    roi_y: float
    scale: float


class DryRunExecutor:
    """Logs the control packet instead of touching the OS input layer."""

    def set_aim_context(self, ctx: AimContext) -> None:  # noqa: D401 — no-op
        return

    def apply(self, control: ControlPacket) -> None:
        print(
            f"control frame={control.frame_id} mode={control.mode} "
            f"valid={control.valid} dx={control.dx:.2f} dy={control.dy:.2f} "
            f"head=({control.head_x:.1f},{control.head_y:.1f}) "
            f"pred=({control.predicted_x:.1f},{control.predicted_y:.1f}) "
            f"latency={control.latency_estimate_ms:.1f}ms"
        )

    def stop(self) -> None:
        return


class MouseInput(ctypes.Structure):
    _fields_ = [
        ("dx", wintypes.LONG),
        ("dy", wintypes.LONG),
        ("mouseData", wintypes.DWORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ctypes.POINTER(ctypes.c_ulong)),
    ]


class Input(ctypes.Structure):
    _fields_ = [
        ("type", wintypes.DWORD),
        ("mi", MouseInput),
    ]


class WindowsSendInputExecutor:
    """Steers the Windows cursor directly toward the detected head.

    Whenever the server reports `keypoint_valid=True` we lock onto the
    measured `head_x/head_y`. When the keypoint drops out for a few frames
    we coast on `predicted_x/predicted_y` (Kalman one-step-ahead), but only
    while the last fresh measurement is younger than `max_predict_age_ms`
    — after that the executor halts rather than drift on stale state.

    There is no velocity / acceleration state. Each frame closes as much
    of the screen-pixel error as the burst clamp and rate budget allow.

    Uses `SetCursorPos` for the actual move: it writes absolute screen
    coordinates and bypasses the OS pointer-acceleration curve that
    `SendInput` MOUSEEVENTF_MOVE would otherwise apply.
    """

    INPUT_MOUSE = 0
    MOUSEEVENTF_MOVE = 0x0001

    def __init__(self, limits: ExecutorLimits | None = None) -> None:
        self.limits = limits or ExecutorLimits()
        self._last_apply_ts_s: Optional[float] = None
        self._last_keypoint_ts_s: Optional[float] = None
        self._aim_ctx: Optional[AimContext] = None
        self._user32 = ctypes.windll.user32

    def set_aim_context(self, ctx: AimContext) -> None:
        self._aim_ctx = ctx

    def apply(self, control: ControlPacket) -> None:
        if not control.valid or control.mode != "track":
            return
        ctx = self._aim_ctx
        if ctx is None or ctx.scale <= 0:
            return

        now = time.perf_counter()
        resolved, self._last_keypoint_ts_s = _resolve_target_point(
            control, ctx, now, self._last_keypoint_ts_s, self.limits.max_predict_age_ms
        )
        if resolved is None:
            return
        target_x, target_y = resolved

        point = wintypes.POINT()
        if not self._user32.GetCursorPos(ctypes.byref(point)):
            return
        dx = target_x - point.x
        dy = target_y - point.y

        dx = max(-self.limits.max_dx, min(self.limits.max_dx, dx))
        dy = max(-self.limits.max_dy, min(self.limits.max_dy, dy))
        if abs(dx) < self.limits.deadzone_px:
            dx = 0.0
        if abs(dy) < self.limits.deadzone_px:
            dy = 0.0

        if self._last_apply_ts_s is not None:
            dt = max(1e-3, now - self._last_apply_ts_s)
            cap = self.limits.max_rate_px_per_s * dt
            dx = max(-cap, min(cap, dx))
            dy = max(-cap, min(cap, dy))
        self._last_apply_ts_s = now

        if dx == 0.0 and dy == 0.0:
            return

        new_x = int(round(point.x + dx))
        new_y = int(round(point.y + dy))
        self._user32.SetCursorPos(new_x, new_y)

    def stop(self) -> None:
        self._last_apply_ts_s = None
        self._last_keypoint_ts_s = None


def _resolve_target_point(
    control: ControlPacket,
    ctx: AimContext,
    now_s: float,
    last_keypoint_ts_s: Optional[float],
    max_predict_age_ms: float,
) -> tuple[Optional[tuple[float, float]], Optional[float]]:
    """Pick the control point and update the freshness anchor.

    Priority is deliberate: a fresh `keypoint_valid` measurement ALWAYS
    beats any prediction the server emitted. Predictions are accepted
    only when the keypoint is missing AND the last accepted measurement
    is within `max_predict_age_ms`; older than that, return None so the
    caller halts the cursor instead of dragging it along stale Kalman
    velocity.

    Returns (resolved_screen_xy_or_None, updated_last_keypoint_ts_s).
    """
    if control.keypoint_valid:
        screen_x = (ctx.roi_x + control.head_x) / ctx.scale
        screen_y = (ctx.roi_y + control.head_y) / ctx.scale
        return (screen_x, screen_y), now_s
    if (
        control.prediction_valid
        and last_keypoint_ts_s is not None
        and (now_s - last_keypoint_ts_s) * 1000.0 <= max_predict_age_ms
    ):
        screen_x = (ctx.roi_x + control.predicted_x) / ctx.scale
        screen_y = (ctx.roi_y + control.predicted_y) / ctx.scale
        return (screen_x, screen_y), last_keypoint_ts_s
    return None, last_keypoint_ts_s
