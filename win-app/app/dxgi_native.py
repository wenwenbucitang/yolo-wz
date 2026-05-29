"""ctypes bridge to the native DXGI Desktop Duplication capture backend.

This module mirrors the project's existing native-integration convention
(`mac-app-C++/app/executor.py`): a flat C ABI shared library loaded with
`ctypes.CDLL`, NOT pybind11. It is import-safe on every platform — importing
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
from typing import Optional

# Status codes — keep in lockstep with native/dxgi_capture/dxgi_capture.h.
_DXGI_CAP_OK = 0
_DXGI_CAP_REUSE = 1
_DXGI_CAP_NODATA = 2
_DXGI_CAP_ERROR = -1

_DLL_NAME = "yolo_win_dxgi_capture.dll"


class NativeCaptureError(RuntimeError):
    """Raised when the native backend is unavailable or hits a fatal error."""


class _DxgiFrame(ctypes.Structure):
    _fields_ = [
        ("data", ctypes.POINTER(ctypes.c_uint8)),
        ("width", ctypes.c_int32),
        ("height", ctypes.c_int32),
        ("stride", ctypes.c_int32),
        ("is_new", ctypes.c_int32),
    ]


def _candidate_paths() -> list[Path]:
    """DLL search order: explicit env override, next to this package (where
    build_native.ps1 stages it and PyInstaller bundles it), the PyInstaller
    temp-extract dir, then the in-tree CMake build output dirs."""
    here = Path(__file__).resolve().parent
    candidates: list[Path] = []

    override = os.environ.get("YOLO_DXGI_CAPTURE_DLL")
    if override:
        candidates.append(Path(override))

    candidates.append(here / _DLL_NAME)

    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        candidates.append(Path(meipass) / _DLL_NAME)

    native_build = here.parent / "native" / "dxgi_capture" / "build"
    candidates.append(native_build / _DLL_NAME)
    candidates.append(native_build / "Release" / _DLL_NAME)
    return candidates


def _load_library() -> ctypes.CDLL:
    if sys.platform != "win32":
        raise NativeCaptureError(
            f"native DXGI capture is Windows-only (host is {sys.platform})"
        )
    tried: list[str] = []
    for path in _candidate_paths():
        tried.append(str(path))
        if path.is_file():
            try:
                return ctypes.CDLL(str(path))
            except OSError as exc:  # missing VC runtime, wrong arch, etc.
                raise NativeCaptureError(f"failed to load {path}: {exc}") from exc
    raise NativeCaptureError(
        "yolo_win_dxgi_capture.dll not found; run build_native.ps1. Looked in: "
        + ", ".join(tried)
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
            raise NativeCaptureError(
                f"dxgi_capture_create(output_index={output_index}) returned NULL"
            )

    def _configure_signatures(self) -> None:
        self._lib.dxgi_capture_create.argtypes = [ctypes.c_int]
        self._lib.dxgi_capture_create.restype = ctypes.c_void_p
        self._lib.dxgi_capture_grab.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int,
            ctypes.POINTER(_DxgiFrame),
        ]
        self._lib.dxgi_capture_grab.restype = ctypes.c_int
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
    ) -> Optional[tuple[bytes, int, int]]:
        """Grab a w x h ROI at virtual-desktop (x, y).

        Returns (bgra_bytes, width, height) on a fresh or reused frame, or None
        when there is no frame yet (the caller reuses its own last frame or
        skips). Raises NativeCaptureError on an unrecoverable native error so
        the caller can disable the native path and fall back.
        """
        frame = _DxgiFrame()
        rc = self._lib.dxgi_capture_grab(
            self._handle, int(x), int(y), int(w), int(h), int(timeout_ms),
            ctypes.byref(frame),
        )
        if rc == _DXGI_CAP_ERROR:
            raise NativeCaptureError(self.last_error() or "native grab failed")
        if rc == _DXGI_CAP_NODATA or not frame.data:
            return None
        # OK or REUSE: the native buffer is reused on the next call, so copy now.
        size = int(frame.height) * int(frame.stride)
        buf = ctypes.string_at(frame.data, size)
        return buf, int(frame.width), int(frame.height)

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
