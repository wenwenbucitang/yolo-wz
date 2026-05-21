from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Optional

from .protocol import ControlPacket


@dataclass(slots=True)
class ExecutorLimits:
    """Per doc §1.5 / §3.6: clamp, rate-limit, deadzone (all in display points)."""

    max_dx: float = 20.0
    max_dy: float = 20.0
    max_rate_px_per_s: float = 4000.0
    deadzone_px: float = 1.0


@dataclass(slots=True)
class AimContext:
    """Where the most recent video frame was captured from, in *native pixels*,
    plus the display's backing scale (pixels per point).

    The executor uses this to convert the server's head_x/head_y (which live
    in the captured ROI image, in native pixels with origin at the ROI top-left)
    into absolute screen coordinates in *points* — the unit CGEvent APIs use.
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


class QuartzExecutor:
    """Steers the macOS cursor toward the detected head's absolute position.

    The server returns a PID delta (`dx, dy`) computed as if moving the mouse
    will pan the camera and bring the head back to the ROI center — the FPS
    aimbot model. That assumption does **not** hold on a static-ROI desktop
    capture: moving the OS cursor never changes the next captured frame, so
    the PID error never closes and the cursor drifts indefinitely.

    Instead, when the server reports a valid head keypoint we resolve it to
    an *absolute* screen point and step the cursor toward it within the
    configured per-frame clamp / rate-limit / deadzone. The loop converges as
    soon as the cursor reaches the head and stays put while the head holds.
    """

    def __init__(self, limits: ExecutorLimits | None = None) -> None:
        import Quartz  # type: ignore

        self.quartz = Quartz
        self.limits = limits or ExecutorLimits()
        self._last_apply_ts_s: float | None = None
        self._aim_ctx: Optional[AimContext] = None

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

        target_pt_x = (ctx.roi_x + control.head_x) / ctx.scale
        target_pt_y = (ctx.roi_y + control.head_y) / ctx.scale

        event = self.quartz.CGEventCreate(None)
        location = self.quartz.CGEventGetLocation(event)
        dx = target_pt_x - location.x
        dy = target_pt_y - location.y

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

        move = self.quartz.CGEventCreateMouseEvent(
            None,
            self.quartz.kCGEventMouseMoved,
            (location.x + dx, location.y + dy),
            self.quartz.kCGMouseButtonLeft,
        )
        self.quartz.CGEventPost(self.quartz.kCGHIDEventTap, move)

    def stop(self) -> None:
        self._last_apply_ts_s = None
