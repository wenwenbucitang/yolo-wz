"""ctypes bridge to the native DXGI Desktop Duplication capture backend.

This module follows the project's native-integration convention: a flat C ABI
shared library loaded with `ctypes.CDLL`, NOT pybind11. It is import-safe on every platform — importing
this module never touches the DLL. The library is loaded lazily when
`NativeDxgiCapture(...)` is constructed, and any failure (non-Windows host,
missing DLL, unsupported output) raises `NativeCaptureError`, which the caller
in `capture.py` catches to fall back to the bettercam -> mss -> PIL chain.

The native side hands back a BGRA, top-down, tight-packed buffer. The caller
decodes it as "BGRX" (see capture.py), matching the existing mss color order.
"""

from __future__ import annotations

import ctypes
import os
import sys
from pathlib import Path

# Status codes — keep in lockstep with native/dxgi_capture.h.
_DXGI_CAP_OK = 0
_DXGI_CAP_NODATA = 2

_DLL_NAME = "yolo_win_dxgi_capture.dll"


class NativeCaptureError(RuntimeError):
    """Raised when the native backend is unavailable or hits a fatal error."""


def _candidate_paths() -> list[Path]:
    here = Path(__file__).resolve().parent
    build = here.parent / "native" / "build"
    paths = [here / _DLL_NAME, build / "Release" / _DLL_NAME, build / _DLL_NAME]
    if override := os.environ.get("YOLO_DXGI_CAPTURE_DLL"):
        paths.insert(0, Path(override))
    return paths


def _load_library() -> ctypes.CDLL:
    if sys.platform != "win32":
        raise NativeCaptureError(f"native DXGI capture is Windows-only (host is {sys.platform})")
    tried: list[str] = []
    for path in _candidate_paths():
        tried.append(str(path))
        if path.is_file():
            try:
                return ctypes.CDLL(str(path))
            except OSError as exc:  # missing VC runtime, wrong arch, etc.
                raise NativeCaptureError(f"failed to load {path}: {exc}") from exc
    raise NativeCaptureError(
        "yolo_win_dxgi_capture.dll not found; run native/build.ps1. Looked in: " + ", ".join(tried)
    )


class NativeDxgiCapture:
    """Owns one native capture handle for one DXGI output.

    Not thread-safe — construct and `grab()` from the capture thread only.
    """

    def __init__(self, output_index: int = 0) -> None:
        self._lib = _load_library()
        self._configure_signatures()
        self._handle = self._lib.dxgi_capture_create(int(output_index))
        if not self._handle:
            # create() logs its own reason to stderr; there is no per-handle
            # error string for a NULL handle.
            raise NativeCaptureError(f"dxgi_capture_create(output_index={output_index}) returned NULL")

    def _configure_signatures(self) -> None:
        self._lib.dxgi_capture_create.argtypes = [ctypes.c_int]
        self._lib.dxgi_capture_create.restype = ctypes.c_void_p
        self._lib.dxgi_capture_grab_into.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_size_t,
        ]
        self._lib.dxgi_capture_grab_into.restype = ctypes.c_int
        self._lib.dxgi_capture_destroy.argtypes = [ctypes.c_void_p]
        self._lib.dxgi_capture_destroy.restype = None
        self._lib.dxgi_capture_last_error.argtypes = [ctypes.c_void_p]
        self._lib.dxgi_capture_last_error.restype = ctypes.c_char_p

    def last_error(self) -> str:
        if not getattr(self, "_handle", None):
            return ""
        msg = self._lib.dxgi_capture_last_error(self._handle)
        return msg.decode("utf-8", "replace") if msg else ""

    def grab(
        self, x: int, y: int, w: int, h: int, timeout_ms: int = 4
    ) -> tuple[memoryview, int, int] | None:
        """Pass an uninitialized, independently owned destination to the native copy."""
        import numpy as np

        if not self._handle or not (0 < w <= 8192 and 0 < h <= 8192):
            raise NativeCaptureError("Invalid capture handle or dimensions")
        pixels = np.empty(w * h * 4, dtype=np.uint8)
        rc = self._lib.dxgi_capture_grab_into(
            self._handle, x, y, w, h, timeout_ms, pixels.ctypes.data, pixels.nbytes
        )
        if rc == _DXGI_CAP_NODATA:
            return None
        if rc != _DXGI_CAP_OK:
            raise NativeCaptureError(self.last_error() or "native grab failed")
        return memoryview(pixels), w, h

    def close(self) -> None:
        handle = getattr(self, "_handle", None)
        if handle:
            self._lib.dxgi_capture_destroy(handle)
            self._handle = None

    def __del__(self) -> None:  # best-effort; explicit close() is preferred
        try:
            self.close()
        except Exception:
            pass
