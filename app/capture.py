"""One capture owner per session. Local packets own their pixels until consumed."""

from __future__ import annotations

import ctypes
import sys
from contextlib import suppress
from dataclasses import dataclass
from io import BytesIO

from server.protocol import VideoPacket, now_ns


@dataclass(frozen=True, slots=True)
class Roi:
    x: int
    y: int
    w: int
    h: int

    def __post_init__(self):
        if not (0 < self.w <= 8192 and 0 < self.h <= 8192):
            raise ValueError("ROI width/height must be 1..8192")
        if not all(-(2**31) <= v < 2**31 for v in self.region):
            raise ValueError("ROI exceeds native coordinate range")

    @property
    def region(self):
        return self.x, self.y, self.x + self.w, self.y + self.h

    def contains(self, x, y):
        return self.x <= x < self.x + self.w and self.y <= y < self.y + self.h

    def centered(self, size=640):
        w, h = min(size, self.w), min(size, self.h)
        return Roi(self.x + (self.w - w) // 2, self.y + (self.h - h) // 2, w, h)


class ScreenCapture:
    """DXGI on Windows, MSS on either platform, Pillow as an explicit last resort."""

    def __init__(
        self,
        roi=None,
        jpeg_quality=72,
        use_native=False,
        native_output_index=0,
        codec="jpeg",
        log=print,
        method="dxgi",
    ):
        self.roi = roi
        self.codec = codec
        self.jpeg_quality = jpeg_quality
        self.log = log
        self.frame_id = 0
        self.last_grab_ms = self.last_encode_ms = 0.0
        self._native_output_index = native_output_index
        self._native = self._mss = self._camera = None
        self._native_initialized = False
        self._native_ok = False
        self._use_native = use_native
        self._dxgi = sys.platform == "win32" and method != "mss"
        self._mss_enabled = True
        self._initialized = False

    def _init_native(self):
        from .dxgi_native import NativeDxgiCapture

        self._native_initialized = True
        try:
            self._native = NativeDxgiCapture(output_index=self._native_output_index)
            self._native_ok = True
            self.log("[capture] native DXGI")
        except Exception as exc:
            self.log(f"[capture] native DXGI unavailable: {exc}")

    def prepare(self):
        if sys.platform == "win32":
            ctypes.windll.user32.SetProcessDPIAware()
        if sys.platform == "darwin":
            from .platform_io import check_screen_permission

            check_screen_permission()
        if self.roi is None:
            if sys.platform == "win32":
                metrics = ctypes.windll.user32.GetSystemMetrics
                self.roi = Roi(0, 0, metrics(0), metrics(1)).centered()
            else:
                from .platform_io import primary_size

                self.roi = Roi(0, 0, *primary_size()).centered()
        self._initialized = True

    def capture(self) -> VideoPacket | None:
        if not self._initialized:
            self.prepare()
        if self._use_native:
            if not self._native_initialized:
                self._init_native()
            if self._native_ok:
                packet = self._capture_native()
                if self._native_ok:
                    return packet
            if self._native_output_index:
                raise RuntimeError("Selected DXGI output unavailable, refusing to switch displays")
        if self._dxgi:
            try:
                if self._camera is None:
                    import bettercam

                    self._camera = bettercam.create(output_color="BGR")
                    self.log("[capture] bettercam")
                start = now_ns()
                frame = self._camera.grab(region=self.roi.region)
                if frame is None:
                    return None
                # A DXGI staging surface can be mapped again while inference is running.
                return self._packet(start, frame.tobytes(), "bgr", frame.shape[1], frame.shape[0])
            except Exception as exc:
                self._dxgi = False
                self._release("_camera")
                self.log(f"[capture] DXGI unavailable: {exc}")
        if self._mss_enabled:
            try:
                if self._mss is None:
                    from mss import MSS

                    self._mss = MSS()
                    self.log("[capture] MSS")
                return self._capture_mss()
            except Exception as exc:
                self._mss_enabled = False
                self._release("_mss")
                self.log(f"[capture] MSS unavailable: {exc}. Using ImageGrab")
        from PIL import ImageGrab

        start = now_ns()
        image = ImageGrab.grab(bbox=self.roi.region).convert("RGB")
        return self._packet(start, image.tobytes(), "raw", *image.size)

    def _capture_native(self):
        start = now_ns()
        r = self.roi
        try:
            result = self._native.grab(r.x, r.y, r.w, r.h, timeout_ms=8)
        except Exception as exc:
            self._native_ok = False
            self._release("_native")
            self.log(f"[capture] native DXGI failed: {exc}")
            return None
        if result is None:
            return None
        pixels, w, h = result
        return self._packet(start, pixels, "bgra", w, h)

    def _capture_mss(self):
        r = self.roi
        start = now_ns()
        shot = self._mss.grab(dict(left=r.x, top=r.y, width=r.w, height=r.h))
        # MSS allocates an independent bytearray for each grab. .bgra would copy it.
        return self._packet(start, shot.raw, "bgra", *shot.size)

    def _packet(self, start, pixels, fmt, w, h):
        r = self.roi
        grabbed = now_ns()
        # macOS may return backing pixels. Keep model coordinates in display points.
        if self.codec != "jpeg" and (w, h) != (r.w, r.h):
            # Keep native channel order and let the usual decoder convert once.
            # resize allocates an owned buffer. A byte view keeps it alive across threads.
            import cv2
            import numpy as np

            channels = 4 if fmt == "bgra" else 3
            src = np.frombuffer(pixels, dtype=np.uint8).reshape(h, w, channels)
            method = cv2.INTER_AREA if w >= r.w and h >= r.h else cv2.INTER_LINEAR
            resized = cv2.resize(src, (r.w, r.h), interpolation=method)
            pixels = memoryview(resized).cast("B")
        elif self.codec == "jpeg":
            from PIL import Image

            image = Image.frombytes(
                "RGB", (w, h), pixels, "raw", {"bgra": "BGRX", "bgr": "BGR", "raw": "RGB"}[fmt]
            )
            if (w, h) != (r.w, r.h):
                image = image.resize((r.w, r.h), Image.Resampling.BILINEAR)
            out = BytesIO()
            image.save(out, format="JPEG", quality=self.jpeg_quality)
            pixels, fmt = out.getvalue(), "jpeg"
        end = now_ns()
        self.last_grab_ms = (grabbed - start) / 1e6
        self.last_encode_ms = (end - grabbed) / 1e6
        self.frame_id += 1
        return VideoPacket(self.frame_id, start, end, 0, r.w, r.h, r.x, r.y, r.w, r.h, fmt, pixels)

    def _release(self, name):
        backend = getattr(self, name)
        setattr(self, name, None)
        for action in ("close", "release", "stop"):
            close = getattr(backend, action, None)
            if close:
                with suppress(Exception):
                    close()
                break

    def close(self):
        for name in ("_camera", "_native", "_mss"):
            self._release(name)
