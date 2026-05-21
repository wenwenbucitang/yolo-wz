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

    max_dx: float = 20.0
    max_dy: float = 20.0
    max_rate_px_per_s: float = 4000.0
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


class DryRunExecutor:
    """Logs the control packet instead of touching the OS input layer."""

    def set_aim_context(self, ctx: AimContext) -> None:  # noqa: D401 — no-op
        return

    def apply(self, control: ControlPacket) -> None:
        print(
            f"control frame={control.frame_id} mode={control.mode} "
            f"valid={control.valid} dx={control.dx:.2f} dy={control.dy:.2f} "
            f"head=({control.head_x:.1f},{control.head_y:.1f}) "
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
        self._last_apply_ts_s: float | None = None
        self._aim_ctx: Optional[AimContext] = None
        self._user32 = ctypes.windll.user32

    def set_aim_context(self, ctx: AimContext) -> None:
        self._aim_ctx = ctx

    def apply(self, control: ControlPacket) -> None:
        if not control.valid or control.mode != "track":
            return
        if not control.keypoint_valid:
            return
        ctx = self._aim_ctx
        if ctx is None or ctx.scale <= 0:
            return

        target_x = (ctx.roi_x + control.head_x) / ctx.scale
        target_y = (ctx.roi_y + control.head_y) / ctx.scale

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

        now = time.perf_counter()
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
