from __future__ import annotations

import time
from dataclasses import dataclass
from io import BytesIO
from typing import Any, Optional

from .protocol import VideoPacket, now_ns


@dataclass(slots=True)
class Roi:
    x: int
    y: int
    w: int
    h: int


class WindowsCapture:
    """ROI screen capture for Windows.

    Primary path: DXGI Desktop Duplication through `dxcam`, capturing only the
    ROI that will be encoded. This mirrors the macOS Quartz path: avoid a
    full-screen grab when the downstream packet only needs a small region.

    Fallback: `PIL.ImageGrab.grab(bbox=...)`, used only when dxcam is not
    available or fails. Capturing the bbox keeps the fallback much cheaper than
    grabbing the whole desktop and cropping in Python.

    PIL and dxcam are imported lazily inside `capture()` so `import app.main`
    succeeds without those packages installed (config-smoke tests, CI).
    """

    __slots__ = (
        "roi",
        "jpeg_quality",
        "frame_id",
        "last_grab_ms",
        "last_encode_ms",
        "_camera",
        "_dxcam_initialized",
        "_dxcam_ok",
        "_display_w",
        "_display_h",
        "_last_dx_frame",
        "_last_dx_region",
    )

    def __init__(self, roi: Optional[Roi], jpeg_quality: int = 72) -> None:
        self.roi = roi
        self.jpeg_quality = jpeg_quality
        self.frame_id = 0
        self.last_grab_ms: float = 0.0
        self.last_encode_ms: float = 0.0
        self._camera: Any = None
        self._dxcam_initialized = False
        self._dxcam_ok = False
        self._display_w = 0
        self._display_h = 0
        self._last_dx_frame: Any = None
        self._last_dx_region: Optional[tuple[int, int, int, int]] = None

    @property
    def scale(self) -> float:
        """Pixels-per-point. Windows uses physical pixels end-to-end (after
        SetProcessDPIAware), so this is always 1.0. Kept for API symmetry
        with MacCapture so the executor can be platform-agnostic."""
        return 1.0

    def _init_dxcam(self) -> None:
        self._dxcam_initialized = True
        self._display_w, self._display_h = self._primary_display_size()

        try:
            import dxcam  # type: ignore
        except Exception as exc:
            print(f"[capture] dxcam unavailable ({exc}); falling back to PIL.ImageGrab")
            return

        try:
            self._camera = dxcam.create(output_color="RGB")
        except Exception as exc:
            print(f"[capture] dxcam init failed ({exc}); falling back to PIL.ImageGrab")
            return

        if self._camera is None:
            print("[capture] dxcam returned no camera; falling back to PIL.ImageGrab")
            return

        self._dxcam_ok = True
        if self._display_w > 0 and self._display_h > 0:
            print(f"[capture] dxcam backend: display={self._display_w}x{self._display_h} px")
        else:
            print("[capture] dxcam backend")

    def capture(self) -> VideoPacket:
        if not self._dxcam_initialized:
            self._init_dxcam()
        if self._dxcam_ok:
            packet = self._capture_dxcam()
            if packet is not None:
                return packet
        return self._capture_pil()

    def _capture_dxcam(self) -> Optional[VideoPacket]:
        from PIL import Image

        capture_ns = now_ns()
        t0 = time.perf_counter()
        roi = self._resolve_roi()
        region = self._region_tuple(roi)

        try:
            frame = self._camera.grab(region=region)
        except Exception as exc:
            print(f"[capture] dxcam grab failed ({exc}); falling back to PIL.ImageGrab")
            self._dxcam_ok = False
            return None

        if frame is None:
            if self._last_dx_frame is None or self._last_dx_region != region:
                return None
            frame = self._last_dx_frame
        else:
            self._last_dx_frame = frame
            self._last_dx_region = region

        image = Image.fromarray(frame)
        if image.mode != "RGB":
            image = image.convert("RGB")
        t_grab = time.perf_counter()

        return self._encode_packet(image, roi, capture_ns, t0, t_grab)

    def _capture_pil(self) -> VideoPacket:
        from PIL import ImageGrab

        capture_ns = now_ns()
        t0 = time.perf_counter()
        roi = self._resolve_roi()

        if self.roi is None and (self._display_w <= 0 or self._display_h <= 0):
            image = ImageGrab.grab()
            roi = self._resolve_roi((image.width, image.height))
            image = image.crop(self._region_tuple(roi))
        else:
            image = ImageGrab.grab(bbox=self._region_tuple(roi))

        if image.mode != "RGB":
            image = image.convert("RGB")
        t_grab = time.perf_counter()

        return self._encode_packet(image, roi, capture_ns, t0, t_grab)

    def _encode_packet(
        self,
        image: Any,
        roi: Roi,
        capture_ns: int,
        t0: float,
        t_grab: float,
    ) -> VideoPacket:
        buffer = BytesIO()
        image.save(buffer, format="JPEG", quality=self.jpeg_quality, optimize=False)
        encode_ns = now_ns()
        t_encode = time.perf_counter()

        self.last_grab_ms = (t_grab - t0) * 1000.0
        self.last_encode_ms = (t_encode - t_grab) * 1000.0
        self.frame_id += 1
        return VideoPacket(
            frame_id=self.frame_id,
            timestamp_capture_ns=capture_ns,
            timestamp_encode_ns=encode_ns,
            timestamp_client_send_ns=0,
            width=image.width,
            height=image.height,
            roi_x=roi.x,
            roi_y=roi.y,
            roi_w=roi.w,
            roi_h=roi.h,
            codec="jpeg",
            payload=buffer.getvalue(),
        )

    @staticmethod
    def _region_tuple(roi: Roi) -> tuple[int, int, int, int]:
        return (roi.x, roi.y, roi.x + roi.w, roi.y + roi.h)

    def _resolve_roi(self, image_size: Optional[tuple[int, int]] = None) -> Roi:
        if self.roi is not None:
            return self.roi

        if image_size is None:
            width, height = self._display_w, self._display_h
            if width <= 0 or height <= 0:
                width, height = self._primary_display_size()
                self._display_w, self._display_h = width, height
        else:
            width, height = image_size

        width = max(1, width)
        height = max(1, height)
        roi_w = min(512, width)
        roi_h = min(512, height)
        return Roi((width - roi_w) // 2, (height - roi_h) // 2, roi_w, roi_h)

    @staticmethod
    def _primary_display_size() -> tuple[int, int]:
        try:
            import ctypes

            user32 = ctypes.windll.user32
            try:
                user32.SetProcessDPIAware()
            except Exception:
                pass
            return int(user32.GetSystemMetrics(0)), int(user32.GetSystemMetrics(1))
        except Exception:
            return 0, 0
