from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable, Optional

from .protocol import ControlPacket


DEFAULT_BOARD_SERIAL_PORT = "/dev/cu.usbserial-210"
DEFAULT_BOARD_SERIAL_BAUD = 38400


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


class BoardSerialExecutor:
    """Steers through the STM32 HID mouse board over the CH340 serial link.

    This path keeps the same target calculation and safety limits as the
    Quartz executor, but the only host-side OS call is reading the current
    cursor position. Actual movement is emitted as ASCII `M` / `S` commands
    to the development board, whose second USB cable appears as a HID mouse
    on the target host.
    """

    def __init__(
        self,
        limits: ExecutorLimits | None = None,
        *,
        port: str = DEFAULT_BOARD_SERIAL_PORT,
        baud: int = DEFAULT_BOARD_SERIAL_BAUD,
        log: Callable[[str], None] = print,
    ) -> None:
        import Quartz  # type: ignore

        try:
            import serial  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "pyserial is required for executor.type=hid_serial. "
                "Install with: python3 -m pip install pyserial"
            ) from exc

        self.quartz = Quartz
        self.limits = limits or ExecutorLimits()
        self.port = port
        self.baud = baud
        self._log = log
        self._last_apply_ts_s: float | None = None
        self._aim_ctx: Optional[AimContext] = None
        self._last_frame_id = 0
        self._active = False
        self._rx_buf = bytearray()

        try:
            self._serial = serial.Serial(
                port=port,
                baudrate=baud,
                bytesize=8,
                parity="N",
                stopbits=1,
                timeout=0,
                write_timeout=0.02,
            )
        except Exception as exc:
            raise RuntimeError(f"could not open board serial port {port!r} @ {baud}: {exc}") from exc

        self._write_line(f"P mac-{int(time.time() * 1000)}")

    def set_aim_context(self, ctx: AimContext) -> None:
        self._aim_ctx = ctx

    def apply(self, control: ControlPacket) -> None:
        self._drain_replies()
        if not control.valid or control.mode != "track":
            self.stop()
            return
        if not control.keypoint_valid:
            self.stop()
            return
        ctx = self._aim_ctx
        if ctx is None or ctx.scale <= 0:
            return

        target_px_x = ctx.roi_x + control.head_x
        target_px_y = ctx.roi_y + control.head_y
        target_pt_x = target_px_x / ctx.scale
        target_pt_y = target_px_y / ctx.scale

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

        step_x = int(round(dx))
        step_y = int(round(dy))
        if step_x == 0 and step_y == 0:
            return

        frame_id = self._coerce_frame_id(control.frame_id)
        self._last_frame_id = frame_id
        target_x = int(round(target_px_x))
        target_y = int(round(target_px_y))
        if self._write_line(f"M {frame_id} {target_x} {target_y} {step_x} {step_y} 0"):
            self._active = True

    def stop(self) -> None:
        self._last_apply_ts_s = None
        self._drain_replies()
        if not self._active:
            return
        stop_frame_id = (self._last_frame_id + 1) & 0xFFFFFFFF
        self._write_line(f"S {stop_frame_id}")
        self._last_frame_id = stop_frame_id
        self._active = False

    def close(self) -> None:
        self.stop()
        try:
            self._serial.close()
        except Exception:
            return

    def _write_line(self, line: str) -> bool:
        if not line.endswith("\n"):
            line += "\n"
        try:
            self._serial.write(line.encode("ascii"))
            return True
        except Exception as exc:
            self._log(f"[board serial] write failed on {self.port}: {exc}")
            return False

    def _drain_replies(self) -> None:
        try:
            waiting = int(getattr(self._serial, "in_waiting", 0))
            if waiting <= 0:
                return
            data = self._serial.read(waiting)
        except Exception as exc:
            self._log(f"[board serial] read failed on {self.port}: {exc}")
            return

        for b in data:
            if b == 10:
                line = self._rx_buf.decode("ascii", errors="replace").rstrip("\r")
                self._rx_buf.clear()
                if line.startswith("ERR"):
                    self._log(f"[board serial] {line}")
            elif len(self._rx_buf) < 512:
                self._rx_buf.append(b)
            else:
                self._rx_buf.clear()
                self._log("[board serial] dropped overlong reply line")

    @staticmethod
    def _coerce_frame_id(frame_id: int) -> int:
        return max(0, min(0xFFFFFFFF, int(frame_id)))
