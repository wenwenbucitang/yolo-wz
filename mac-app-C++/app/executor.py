from __future__ import annotations

import ctypes
import platform
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from .protocol import ControlPacket


@dataclass(slots=True)
class ExecutorLimits:
    """Per-frame motion bounds applied by the native C++ executor."""

    max_dx: float = 256.0
    max_dy: float = 256.0
    max_rate_px_per_s: float = 18000.0
    deadzone_px: float = 1.0
    max_predict_age_ms: float = 40.0
    movement_path: str = "direct"
    movement_strength: float = 1.0
    exponential_power: float = 2.0
    adaptive_threshold_px: float = 100.0
    ema_smoothing: bool = False
    ema_alpha: float = 0.5


@dataclass(slots=True)
class AimContext:
    """Capture context kept so the mac-app-C++ main loop matches mac-app."""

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


class _NativeLimits(ctypes.Structure):
    _fields_ = [
        ("max_dx", ctypes.c_double),
        ("max_dy", ctypes.c_double),
        ("max_rate_px_per_s", ctypes.c_double),
        ("deadzone_px", ctypes.c_double),
        ("movement_path", ctypes.c_int),
        ("movement_strength", ctypes.c_double),
        ("exponential_power", ctypes.c_double),
        ("adaptive_threshold_px", ctypes.c_double),
        ("ema_smoothing_enabled", ctypes.c_int),
        ("ema_alpha", ctypes.c_double),
    ]


class _NativeMotion(ctypes.Structure):
    _fields_ = [
        ("valid", ctypes.c_int),
        ("track_mode", ctypes.c_int),
        ("dx", ctypes.c_double),
        ("dy", ctypes.c_double),
        ("scale", ctypes.c_double),
    ]


class CxxExecutor:
    """Steers the macOS cursor toward the detected head via `C++_executor`.

    CLOSED-LOOP on the absolute head position — identical in spirit to
    win-app's `WindowsSendInputExecutor`. The server's open-loop `dx/dy`
    (≈ `Kp·(head − ROI_center)`) is deliberately NOT used: the ROI is a fixed
    center grab, so on the desktop that delta is constant while a static target
    is visible and applying it relatively every frame drifts the cursor forever
    without ever locking. Instead we resolve the target's absolute screen
    position from `head_x/head_y` (with the Kalman `predicted_x/y` fallback and
    freshness gate), read the live cursor, and hand the *per-frame error*
    (target − cursor) to the native mover. When the cursor reaches the head the
    error → 0 and the deadzone halts it: the cursor locks.

    Python owns capture, encode, transport, target resolution, freshness, and
    watchdog. The native side keeps the per-frame clamp, deadzone, rate limit,
    pixel-to-point conversion, and `CGEventPost` ("使用c++移动").
    """

    def __init__(self, limits: ExecutorLimits | None = None) -> None:
        self.limits = limits or ExecutorLimits()
        self._lib = _load_native_executor()
        self._configure_signatures()
        native_limits = _NativeLimits(
            self.limits.max_dx,
            self.limits.max_dy,
            self.limits.max_rate_px_per_s,
            self.limits.deadzone_px,
            _movement_path_id(self.limits.movement_path),
            self.limits.movement_strength,
            self.limits.exponential_power,
            self.limits.adaptive_threshold_px,
            int(self.limits.ema_smoothing),
            self.limits.ema_alpha,
        )
        self._handle = self._lib.yolo_executor_create(native_limits)
        if not self._handle:
            raise RuntimeError("failed to create C++ mouse executor")
        # Aim context (ROI origin + display scale) and the freshness anchor for
        # the predicted-point fallback. Both mirror the win-app executor.
        self._ctx: Optional[AimContext] = None
        self._last_keypoint_ts_s: Optional[float] = None

    def _configure_signatures(self) -> None:
        self._lib.yolo_executor_create.argtypes = [_NativeLimits]
        self._lib.yolo_executor_create.restype = ctypes.c_void_p
        self._lib.yolo_executor_destroy.argtypes = [ctypes.c_void_p]
        self._lib.yolo_executor_destroy.restype = None
        self._lib.yolo_executor_apply_delta.argtypes = [
            ctypes.c_void_p,
            _NativeMotion,
        ]
        self._lib.yolo_executor_apply_delta.restype = ctypes.c_int
        self._lib.yolo_executor_stop.argtypes = [ctypes.c_void_p]
        self._lib.yolo_executor_stop.restype = None
        self._lib.yolo_executor_last_error.argtypes = [ctypes.c_void_p]
        self._lib.yolo_executor_last_error.restype = ctypes.c_char_p

    def set_aim_context(self, ctx: AimContext) -> None:
        self._ctx = ctx

    def apply(self, control: ControlPacket) -> None:
        ctx = self._ctx
        if ctx is None or ctx.scale <= 0:
            return

        now = time.perf_counter()
        resolved, self._last_keypoint_ts_s = _resolve_target_px(
            control, ctx, now, self._last_keypoint_ts_s, self.limits.max_predict_age_ms
        )
        if resolved is None:
            # Keypoint missing and the last real one is older than
            # max_predict_age_ms (or never seen) — halt rather than coast on a
            # stale Kalman prediction. Mirrors win-app `_resolve_target_point`.
            return
        target_x_px, target_y_px = resolved

        # Close the loop in capture-pixel space — the same units as head/roi and
        # the executor limits (max_dx/deadzone_px/max_rate). Read the live cursor
        # (display points), convert to pixels, and pass the per-frame error to
        # the native mover. The native re-reads the cursor and applies
        # delta/scale, so the cursor lands on the target and the deadzone holds
        # the lock once the error falls below it.
        cursor_x_pt, cursor_y_pt = _read_cursor_point()
        delta_x_px = target_x_px - cursor_x_pt * ctx.scale
        delta_y_px = target_y_px - cursor_y_pt * ctx.scale

        motion = _NativeMotion(
            int(control.valid),
            int(control.mode == "track"),
            float(delta_x_px),
            float(delta_y_px),
            float(ctx.scale),
        )
        result = self._lib.yolo_executor_apply_delta(self._handle, motion)
        if result < 0:
            raw_error = self._lib.yolo_executor_last_error(self._handle)
            message = (
                raw_error.decode("utf-8", errors="replace")
                if raw_error
                else "unknown native error"
            )
            raise RuntimeError(f"C++ mouse executor failed: {message}")

    def stop(self) -> None:
        self._last_keypoint_ts_s = None
        self._lib.yolo_executor_stop(self._handle)

    def close(self) -> None:
        handle = getattr(self, "_handle", None)
        if handle:
            self._lib.yolo_executor_destroy(handle)
            self._handle = None

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


def _resolve_target_px(
    control: ControlPacket,
    ctx: AimContext,
    now_s: float,
    last_keypoint_ts_s: Optional[float],
    max_predict_age_ms: float,
) -> tuple[Optional[tuple[float, float]], Optional[float]]:
    """Pick the control point in capture-pixel space and update the freshness anchor.

    Mirrors win-app `WindowsSendInputExecutor._resolve_target_point` so both
    clients lock onto the same point. The ONLY difference: this returns the
    target in capture pixels (``roi`` origin + head offset) and leaves the
    points conversion (``/scale``) to the native mover, whereas win-app folds
    it in here (``scale == 1`` on Windows makes that a no-op).

    Priority is deliberate: a fresh ``keypoint_valid`` measurement ALWAYS beats
    any prediction. Predictions are accepted only when the keypoint is missing
    AND the last accepted measurement is within ``max_predict_age_ms``; older
    than that we return ``None`` so the caller halts the cursor instead of
    dragging it along stale Kalman velocity. Reading ``head_x/head_y`` on a
    ``keypoint_valid=False`` frame would be a bug — the server zeroes them and
    fills ``predicted_x/y`` instead, so blind use would snap the cursor to the
    ROI corner on every dropout.

    Returns ``(target_px_or_None, updated_last_keypoint_ts_s)``.
    """
    if control.keypoint_valid:
        return (ctx.roi_x + control.head_x, ctx.roi_y + control.head_y), now_s
    if (
        control.prediction_valid
        and last_keypoint_ts_s is not None
        and (now_s - last_keypoint_ts_s) * 1000.0 <= max_predict_age_ms
    ):
        return (
            ctx.roi_x + control.predicted_x,
            ctx.roi_y + control.predicted_y,
        ), last_keypoint_ts_s
    return None, last_keypoint_ts_s


_QUARTZ = None


def _read_cursor_point() -> tuple[float, float]:
    """Current cursor location in display POINTS (top-left origin), via Quartz.

    This is the exact `CGEventGetLocation` space the native mover reads, so the
    Python-side error we compute against it lands the cursor on the target.
    """
    global _QUARTZ
    if _QUARTZ is None:
        import Quartz as _q

        _QUARTZ = _q
    loc = _QUARTZ.CGEventGetLocation(_QUARTZ.CGEventCreate(None))
    return float(loc.x), float(loc.y)


def _load_native_executor() -> ctypes.CDLL:
    if platform.system() != "Darwin":
        raise RuntimeError("C++ mouse executor is only available on macOS")

    candidates = _native_library_candidates()
    for path in candidates:
        if path.exists():
            return ctypes.CDLL(str(path))

    candidate_lines = "\n  ".join(str(path) for path in candidates)
    build_dir = _executor_dir() / "build"
    raise RuntimeError(
        "C++ mouse executor library was not found. Build it with:\n"
        f"  cmake -S {_executor_dir()} -B {build_dir}\n"
        f"  cmake --build {build_dir}\n"
        "Or without CMake:\n"
        "  clang++ -std=c++17 -dynamiclib "
        f"{_executor_dir() / 'library.cpp'} -framework ApplicationServices "
        f"-o {build_dir / 'libyolo_mac_cpp_executor.dylib'}\n"
        "Searched:\n"
        f"  {candidate_lines}"
    )


def _native_library_candidates() -> list[Path]:
    root = _executor_dir()
    names = (
        "libyolo_mac_cpp_executor.dylib",
        "libyolo_mac_cpp_executor.so",
        "yolo_mac_cpp_executor.dll",
    )
    dirs = (
        root / "build",
        root / "build" / "Release",
        root / "build" / "Debug",
        root / "cmake-build-debug",
        root,
    )
    return [directory / name for directory in dirs for name in names]


def _executor_dir() -> Path:
    return Path(__file__).resolve().parents[1] / "C++_executor"


_MOVEMENT_PATHS = {
    "direct": 0,
    "linear": 1,
    "exponential": 2,
    "adaptive": 3,
}


def _movement_path_id(value: str) -> int:
    return _MOVEMENT_PATHS.get(value.strip().lower(), 0)


# Backwards-compatible name for any local scripts that still import it.
QuartzExecutor = CxxExecutor
