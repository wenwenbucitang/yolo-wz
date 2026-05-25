from __future__ import annotations

import ctypes
import platform
from dataclasses import dataclass
from pathlib import Path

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
    """Moves the macOS cursor through `C++_executor/libyolo_mac_cpp_executor`.

    Python still owns capture, encode, transport, freshness checks, and
    watchdog behavior. Once a fresh `ControlPacket` is accepted, its server
    supplied `dx/dy` and display scale are handed to the native executor,
    where optional movement shaping / EMA smoothing, clamp, deadzone, rate
    limit, current cursor lookup, pixel-to-point conversion, and `CGEventPost`
    happen in C++.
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
        self._scale = 1.0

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
        self._scale = ctx.scale if ctx.scale > 0 else 1.0

    def apply(self, control: ControlPacket) -> None:
        motion = _NativeMotion(
            int(control.valid),
            int(control.mode == "track"),
            float(control.dx),
            float(control.dy),
            float(self._scale),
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
