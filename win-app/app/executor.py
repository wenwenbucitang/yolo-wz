from __future__ import annotations

import ctypes
import time
from ctypes import wintypes
from dataclasses import dataclass
from typing import Optional

from .protocol import ControlPacket


@dataclass(slots=True)
class ExecutorLimits:
    """Per doc §1.5 / §3.6: clamp, rate-limit, deadzone (all in screen pixels)."""

    max_dx: float = 64.0
    max_dy: float = 64.0
    max_rate_px_per_s: float = 9000.0
    max_accel_px_per_s2: float = 120000.0
    follow_time_s: float = 0.035
    deadzone_px: float = 1.0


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


@dataclass(slots=True)
class _MotionState:
    velocity_x: float = 0.0
    velocity_y: float = 0.0
    last_apply_ts_s: float | None = None
    target_id: int | None = None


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
    """Steers the Windows cursor toward the detected head's absolute position.

    The server returns a PID delta (`dx, dy`) computed as if moving the mouse
    will pan the camera and bring the head back to the ROI center — the FPS
    aimbot model. That assumption does **not** hold on a static-ROI desktop
    capture: moving the OS cursor never changes the next captured frame, so
    the PID error never closes and the cursor drifts indefinitely.

    Instead, when the server reports a valid head keypoint we resolve it to
    an *absolute* screen pixel and step the cursor toward it within the
    configured per-frame clamp / rate-limit / deadzone. The loop converges as
    soon as the cursor reaches the head and stays put while the head holds.

    Uses `SetCursorPos` for the actual move: it writes absolute screen
    coordinates and bypasses the OS pointer-acceleration curve that
    `SendInput` MOUSEEVENTF_MOVE would otherwise apply.
    """

    INPUT_MOUSE = 0
    MOUSEEVENTF_MOVE = 0x0001

    def __init__(self, limits: ExecutorLimits | None = None) -> None:
        self.limits = limits or ExecutorLimits()
        self._motion = _MotionState()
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

        target = _resolve_target_point(control, ctx)
        if target is None:
            return
        _sync_target_identity(self._motion, control)
        target_x, target_y = target

        point = wintypes.POINT()
        if not self._user32.GetCursorPos(ctypes.byref(point)):
            return
        dx = target_x - point.x
        dy = target_y - point.y

        now = time.perf_counter()
        dt = _motion_dt(self._motion, now)
        dx, dy = _shape_step(dx, dy, dt, self.limits, self._motion)
        self._motion.last_apply_ts_s = now

        if dx == 0.0 and dy == 0.0:
            return

        new_x = int(round(point.x + dx))
        new_y = int(round(point.y + dy))
        self._user32.SetCursorPos(new_x, new_y)

    def stop(self) -> None:
        _reset_motion(self._motion)


def _resolve_target_point(
    control: ControlPacket,
    ctx: AimContext,
) -> Optional[tuple[float, float]]:
    if control.prediction_valid:
        target_x = control.predicted_x
        target_y = control.predicted_y
    elif control.keypoint_valid:
        target_x = control.head_x
        target_y = control.head_y
    else:
        return None
    return ((ctx.roi_x + target_x) / ctx.scale, (ctx.roi_y + target_y) / ctx.scale)


def _sync_target_identity(state: _MotionState, control: ControlPacket) -> None:
    target_id = control.track_id if control.track_id > 0 else control.target_id
    if state.target_id is not None and target_id != state.target_id:
        _reset_motion(state)
    state.target_id = target_id


def _motion_dt(state: _MotionState, now_s: float) -> float:
    if state.last_apply_ts_s is None:
        return 1.0 / 60.0
    return max(1e-3, min(0.05, now_s - state.last_apply_ts_s))


def _shape_step(
    error_x: float,
    error_y: float,
    dt_s: float,
    limits: ExecutorLimits,
    state: _MotionState,
) -> tuple[float, float]:
    error_x = 0.0 if abs(error_x) <= limits.deadzone_px else error_x
    error_y = 0.0 if abs(error_y) <= limits.deadzone_px else error_y

    step_x, state.velocity_x = _axis_step(
        error_x, dt_s, state.velocity_x, limits.max_dx, limits
    )
    step_y, state.velocity_y = _axis_step(
        error_y, dt_s, state.velocity_y, limits.max_dy, limits
    )
    return step_x, step_y


def _axis_step(
    error: float,
    dt_s: float,
    velocity: float,
    burst_limit: float,
    limits: ExecutorLimits,
) -> tuple[float, float]:
    if error == 0.0:
        return 0.0, 0.0

    follow_time = max(1e-3, limits.follow_time_s)
    desired_velocity = _clamp(
        error / follow_time,
        -limits.max_rate_px_per_s,
        limits.max_rate_px_per_s,
    )
    accel_cap = max(0.0, limits.max_accel_px_per_s2) * dt_s
    velocity = _approach(velocity, desired_velocity, accel_cap)
    step = _clamp(velocity * dt_s, -burst_limit, burst_limit)
    if abs(step) > abs(error):
        return error, 0.0
    if dt_s > 0.0:
        velocity = step / dt_s
    return step, velocity


def _reset_motion(state: _MotionState) -> None:
    state.velocity_x = 0.0
    state.velocity_y = 0.0
    state.last_apply_ts_s = None
    state.target_id = None


def _approach(value: float, target: float, max_delta: float) -> float:
    if value < target:
        return min(value + max_delta, target)
    return max(value - max_delta, target)


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))
