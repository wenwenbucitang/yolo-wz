from __future__ import annotations

import time
from dataclasses import dataclass
from io import BytesIO
from typing import Optional

from .protocol import VideoPacket, now_ns

# Side length (native pixels) of the centered ROI used when no explicit
# `capture.roi` is configured. 640 matches the server's pose model input
# (configs/server.yaml model.input_size [640,640]) so a centered grab maps
# 1:1 onto the network with no client- or server-side rescale. Larger than
# this widens the FOV (see targets sooner laterally) but costs encode +
# network + a little infer time — and on a latency-dominated loop that cost
# is real, so 640 is the deliberate ceiling, not a floor to grow past.
DEFAULT_CENTER_ROI_PX = 640


@dataclass(slots=True)
class Roi:
    x: int
    y: int
    w: int
    h: int


class MacCapture:
    """ROI screen capture for macOS.

    Primary path: Quartz `CGDisplayCreateImageForRect` — captures just the ROI
    via CoreGraphics, no subprocess. Typical cost on a Retina MacBook for a
    640x640 ROI is single-digit milliseconds.

    Fallback: `PIL.ImageGrab.grab()` — used only when Quartz import fails.
    PIL on macOS shells out to `/usr/sbin/screencapture` (≈80–100ms per call),
    so the fallback exists purely so the module still imports without PyObjC.

    ROI coordinates are in *native pixels* (top-left origin), matching the
    legacy PIL output dimensions. The Quartz path internally converts to
    display points using the main display's backing scale.
    """

    __slots__ = (
        "roi",
        "jpeg_quality",
        "frame_id",
        "last_grab_ms",
        "last_encode_ms",
        "_quartz_initialized",
        "_quartz_ok",
        "_display_id",
        "_scale",
        "_display_pixel_w",
        "_display_pixel_h",
    )

    def __init__(self, roi: Optional[Roi], jpeg_quality: int = 72) -> None:
        self.roi = roi
        self.jpeg_quality = jpeg_quality
        self.frame_id = 0
        self.last_grab_ms: float = 0.0
        self.last_encode_ms: float = 0.0
        self._quartz_initialized = False
        self._quartz_ok = False
        self._display_id = 0
        self._scale = 1.0
        self._display_pixel_w = 0
        self._display_pixel_h = 0

    @property
    def scale(self) -> float:
        """Backing-scale factor (pixels per point). Defaults to 1.0 until the
        Quartz backend has run at least once; on Retina it is typically 2.0."""
        return self._scale

    def _init_quartz(self) -> None:
        self._quartz_initialized = True
        try:
            import Quartz as Q
        except Exception as exc:
            print(f"[capture] Quartz unavailable ({exc}); falling back to PIL.ImageGrab")
            return
        self._display_id = Q.CGMainDisplayID()
        # CGDisplayPixelsWide/Bounds both return *points* on Retina (e.g. 1512).
        # The true backing-pixel count comes from the active display mode.
        mode = Q.CGDisplayCopyDisplayMode(self._display_id)
        try:
            point_w = float(Q.CGDisplayModeGetWidth(mode))
            point_h = float(Q.CGDisplayModeGetHeight(mode))
            try:
                pixel_w = float(Q.CGDisplayModeGetPixelWidth(mode))
                pixel_h = float(Q.CGDisplayModeGetPixelHeight(mode))
            except AttributeError:
                pixel_w, pixel_h = point_w, point_h
        finally:
            # CGDisplayCopyDisplayMode is a Copy → caller owns; PyObjC autoreleases.
            del mode
        self._display_pixel_w = int(pixel_w)
        self._display_pixel_h = int(pixel_h)
        self._scale = (pixel_w / point_w) if point_w else 1.0
        self._quartz_ok = True
        print(
            f"[capture] Quartz backend: display={self._display_pixel_w}x"
            f"{self._display_pixel_h} px ({int(point_w)}x{int(point_h)} pt) "
            f"scale={self._scale:.2f}"
        )

    def capture(self) -> VideoPacket:
        if not self._quartz_initialized:
            self._init_quartz()
        if self._quartz_ok:
            return self._capture_quartz()
        return self._capture_pil()

    def _capture_quartz(self) -> VideoPacket:
        import Quartz as Q
        from PIL import Image

        capture_ns = now_ns()
        t0 = time.perf_counter()

        if self.roi is None:
            roi_x = (self._display_pixel_w - DEFAULT_CENTER_ROI_PX) // 2
            roi_y = (self._display_pixel_h - DEFAULT_CENTER_ROI_PX) // 2
            roi_w = roi_h = DEFAULT_CENTER_ROI_PX
        else:
            roi_x, roi_y, roi_w, roi_h = self.roi.x, self.roi.y, self.roi.w, self.roi.h

        scale = self._scale
        rect = Q.CGRectMake(roi_x / scale, roi_y / scale, roi_w / scale, roi_h / scale)
        img_ref = Q.CGDisplayCreateImageForRect(self._display_id, rect)
        if img_ref is None:
            raise OSError(
                "CGDisplayCreateImageForRect returned NULL "
                "(Screen Recording permission missing for this terminal?)"
            )

        width = int(Q.CGImageGetWidth(img_ref))
        height = int(Q.CGImageGetHeight(img_ref))
        bytes_per_row = int(Q.CGImageGetBytesPerRow(img_ref))
        data_provider = Q.CGImageGetDataProvider(img_ref)
        data = Q.CGDataProviderCopyData(data_provider)
        buf = bytes(data)
        img = Image.frombuffer(
            "RGBA", (width, height), buf, "raw", "BGRA", bytes_per_row, 1
        ).convert("RGB")
        t_grab = time.perf_counter()

        buffer = BytesIO()
        img.save(buffer, format="JPEG", quality=self.jpeg_quality, optimize=False)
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
            width=img.width,
            height=img.height,
            roi_x=roi_x,
            roi_y=roi_y,
            roi_w=roi_w,
            roi_h=roi_h,
            codec="jpeg",
            payload=buffer.getvalue(),
        )

    def _capture_pil(self) -> VideoPacket:
        from PIL import ImageGrab

        capture_ns = now_ns()
        t0 = time.perf_counter()
        image = ImageGrab.grab()
        roi = self.roi or Roi(
            (image.width - DEFAULT_CENTER_ROI_PX) // 2,
            (image.height - DEFAULT_CENTER_ROI_PX) // 2,
            DEFAULT_CENTER_ROI_PX,
            DEFAULT_CENTER_ROI_PX,
        )
        cropped = image.crop((roi.x, roi.y, roi.x + roi.w, roi.y + roi.h)).convert("RGB")
        t_grab = time.perf_counter()

        buffer = BytesIO()
        cropped.save(buffer, format="JPEG", quality=self.jpeg_quality, optimize=False)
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
            width=cropped.width,
            height=cropped.height,
            roi_x=roi.x,
            roi_y=roi.y,
            roi_w=roi.w,
            roi_h=roi.h,
            codec="jpeg",
            payload=buffer.getvalue(),
        )
