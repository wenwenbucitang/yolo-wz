from __future__ import annotations

import time
from dataclasses import dataclass
from io import BytesIO
from typing import Any, Optional

from .protocol import VideoPacket, now_ns

# Side length (pixels) of the centered ROI used when no explicit `capture.roi`
# is configured. 640 matches the server's pose model input (configs/server.yaml
# model.input_size [640,640]) so a centered grab maps 1:1 onto the network with
# no rescale. Larger widens the FOV but costs encode + network + infer on a
# latency-dominated loop, so 640 is the deliberate ceiling.
DEFAULT_CENTER_ROI_PX = 640


@dataclass(slots=True)
class Roi:
    x: int
    y: int
    w: int
    h: int


class WindowsCapture:
    """ROI screen capture for Windows: an optional native Tier 0 plus a
    three-tier fallback chain.

    Tier 0 — self-controlled DXGI Desktop Duplication (`app.dxgi_native`,
    backed by native/dxgi_capture/*.dll). Used only when `use_native=True`
    (config `capture.method: native_dxgi`). Owns its own D3D11 device +
    IDXGIOutputDuplication + reusable staging texture, so a 640² ROI costs one
    GPU CopySubresourceRegion + one CPU map — no `PIL.fromarray`/numpy in the
    grab path. If the DLL is missing or init/grab fails it transparently drops
    to Tier 1. (Encode is still JPEG via PIL for now; NVENC is a later stage.)

    Tier 1 — DXGI Desktop Duplication via `bettercam` (preferred) or `dxcam`
    (fallback to the original unmaintained package). Both share the same
    `.create()` + `.grab(region=...)` API so a single code path handles either.
    Fastest path: 3–8 ms per 640² grab on a real GPU. bettercam ships wheels
    for Python 3.11+ while dxcam tops out at 3.10 — try bettercam first so
    newer interpreters still get GPU acceleration.

    Tier 2 — `mss` (pure Python ctypes → gdi32 BitBlt): no native wheels
    needed, works on ARM64. ~5–10 ms per 640² grab; sufficient for 60 fps.

    Tier 3 — `PIL.ImageGrab.grab(bbox=...)`: ~80–100 ms per grab inside a VM
    because it shells out to a screen-capture helper. Used only when both
    faster paths are unavailable.

    All backends are imported lazily inside `capture()` so `import app.main`
    succeeds without any of them installed (config-smoke tests, CI).
    """

    __slots__ = (
        "roi",
        "jpeg_quality",
        "codec",
        "frame_id",
        "last_grab_ms",
        "last_encode_ms",
        "_use_native",
        "_native_output_index",
        "_native_initialized",
        "_native",
        "_native_ok",
        "_last_native_frame",
        "_last_native_region",
        "_camera",
        "_dxcam_initialized",
        "_dxcam_ok",
        "_display_w",
        "_display_h",
        "_last_dx_frame",
        "_last_dx_region",
        "_dxgi_backend",
        "_mss_initialized",
        "_mss",
        "_mss_ok",
    )

    def __init__(
        self,
        roi: Optional[Roi],
        jpeg_quality: int = 72,
        use_native: bool = False,
        native_output_index: int = 0,
        codec: str = "jpeg",
    ) -> None:
        self.roi = roi
        self.jpeg_quality = jpeg_quality
        # "jpeg" (wire transports) or "raw" (local in-process pipeline).
        # raw skips the JPEG encode entirely — payload is tightly-packed RGB24
        # (h, w, 3) via Image.tobytes(), a single memcpy — and the detector
        # skips imdecode on the other side. On the latency-dominated local
        # loop that removes the single largest avoidable per-frame cost AND
        # the JPEG artifact noise that fed the keypoint jitter budget. Raw is
        # ~1.2 MB/frame at 640², so it is for the in-process hop only; the
        # caller (app.main) picks it exactly when the transport is local.
        self.codec = codec if codec in ("jpeg", "raw") else "jpeg"
        self.frame_id = 0
        self.last_grab_ms: float = 0.0
        self.last_encode_ms: float = 0.0
        self._use_native = use_native
        self._native_output_index = native_output_index
        self._native_initialized = False
        self._native: Any = None
        self._native_ok = False
        self._last_native_frame: Optional[tuple[bytes, int, int]] = None
        self._last_native_region: Optional[tuple[int, int, int, int]] = None
        self._camera: Any = None
        self._dxcam_initialized = False
        self._dxcam_ok = False
        self._display_w = 0
        self._display_h = 0
        self._last_dx_frame: Any = None
        self._last_dx_region: Optional[tuple[int, int, int, int]] = None
        self._dxgi_backend = ""
        self._mss_initialized = False
        self._mss: Any = None
        self._mss_ok = False

    @property
    def scale(self) -> float:
        """Pixels-per-point. Windows uses physical pixels end-to-end (after
        SetProcessDPIAware), so this is always 1.0. Kept so the executor's
        aim-context contract stays capture-backend-agnostic."""
        return 1.0

    def _init_dxcam(self) -> None:
        """Try bettercam first (Python 3.11+ wheels, active fork), then fall
        back to dxcam (Python ≤ 3.10 only). Both expose the same .create() +
        .grab(region=...) surface, so the capture path doesn't care which
        one we end up holding."""
        self._dxcam_initialized = True
        self._display_w, self._display_h = self._primary_display_size()

        backend = None
        backend_name = ""
        for candidate in ("bettercam", "dxcam"):
            try:
                backend = __import__(candidate)
                backend_name = candidate
                break
            except Exception as exc:
                print(f"[capture] {candidate} unavailable ({exc})")
        if backend is None:
            print("[capture] no DXGI backend installed; trying mss next")
            return

        try:
            self._camera = backend.create(output_color="RGB")
        except Exception as exc:
            print(f"[capture] {backend_name} init failed ({exc}); trying mss next")
            return

        if self._camera is None:
            print(f"[capture] {backend_name} returned no camera; trying mss next")
            return

        self._dxcam_ok = True
        self._dxgi_backend = backend_name
        if self._display_w > 0 and self._display_h > 0:
            print(f"[capture] {backend_name} backend: display={self._display_w}x{self._display_h} px")
        else:
            print(f"[capture] {backend_name} backend")

    def capture(self) -> VideoPacket:
        if self._use_native:
            if not self._native_initialized:
                self._init_native()
            if self._native_ok:
                packet = self._capture_native()
                if packet is not None:
                    return packet
        if not self._dxcam_initialized:
            self._init_dxcam()
        if self._dxcam_ok:
            packet = self._capture_dxcam()
            if packet is not None:
                return packet
        if not self._mss_initialized:
            self._init_mss()
        if self._mss_ok:
            packet = self._capture_mss()
            if packet is not None:
                return packet
        return self._capture_pil()

    def _init_native(self) -> None:
        """Load the native DXGI backend. Any failure leaves `_native_ok` False
        so `capture()` falls through to the bettercam -> mss -> PIL chain."""
        self._native_initialized = True
        if self._display_w <= 0 or self._display_h <= 0:
            self._display_w, self._display_h = self._primary_display_size()
        try:
            from .dxgi_native import NativeDxgiCapture

            self._native = NativeDxgiCapture(output_index=self._native_output_index)
        except Exception as exc:
            print(f"[capture] native dxgi unavailable ({exc}); trying bettercam next")
            self._native = None
            return
        self._native_ok = True
        print(
            f"[capture] native dxgi backend: output={self._native_output_index} "
            f"display={self._display_w}x{self._display_h} px"
        )

    def _capture_native(self) -> Optional[VideoPacket]:
        from PIL import Image

        capture_ns = now_ns()
        t0 = time.perf_counter()
        roi = self._resolve_roi()
        region = self._region_tuple(roi)

        # 8 ms gives Desktop Duplication room to deliver a fresh frame within a
        # 60 fps budget; on a static desktop AcquireNextFrame may time out (DDA
        # only emits on change), which we treat as "reuse last", same as dxcam.
        try:
            result = self._native.grab(roi.x, roi.y, roi.w, roi.h, timeout_ms=8)
        except Exception as exc:
            print(f"[capture] native dxgi grab failed ({exc}); trying bettercam next")
            self._native_ok = False
            self._native = None
            return None

        if result is None:
            if self._last_native_frame is None or self._last_native_region != region:
                return None
            result = self._last_native_frame
        else:
            self._last_native_frame = result
            self._last_native_region = region

        buf, w, h = result
        # Native hands back BGRA; decode as BGRX so the channel order matches
        # the mss path (and bettercam's RGB), giving the server consistent RGB.
        image = Image.frombytes("RGB", (w, h), buf, "raw", "BGRX")
        t_grab = time.perf_counter()
        return self._encode_packet(image, roi, capture_ns, t0, t_grab)

    def _capture_dxcam(self) -> Optional[VideoPacket]:
        from PIL import Image

        capture_ns = now_ns()
        t0 = time.perf_counter()
        roi = self._resolve_roi()
        region = self._region_tuple(roi)

        try:
            frame = self._camera.grab(region=region)
        except Exception as exc:
            print(f"[capture] {self._dxgi_backend or 'dxgi'} grab failed ({exc}); trying mss next")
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

    def _init_mss(self) -> None:
        self._mss_initialized = True
        if self._display_w <= 0 or self._display_h <= 0:
            self._display_w, self._display_h = self._primary_display_size()
        try:
            import mss  # type: ignore
        except Exception as exc:
            print(f"[capture] mss unavailable ({exc}); falling back to PIL.ImageGrab")
            return
        try:
            self._mss = mss.mss()
        except Exception as exc:
            print(f"[capture] mss init failed ({exc}); falling back to PIL.ImageGrab")
            return
        self._mss_ok = True
        if self._display_w > 0 and self._display_h > 0:
            print(f"[capture] mss backend: display={self._display_w}x{self._display_h} px")
        else:
            print("[capture] mss backend")

    def _capture_mss(self) -> Optional[VideoPacket]:
        from PIL import Image

        capture_ns = now_ns()
        t0 = time.perf_counter()
        roi = self._resolve_roi()

        try:
            raw = self._mss.grab(
                {"left": roi.x, "top": roi.y, "width": roi.w, "height": roi.h}
            )
        except Exception as exc:
            print(f"[capture] mss grab failed ({exc}); falling back to PIL.ImageGrab")
            self._mss_ok = False
            return None

        # mss exposes a BGRA buffer. Letting PIL's "raw"/"BGRX" decoder swap to
        # RGB runs as a single C-level loop — noticeably cheaper than mss's
        # Python-side `.rgb` conversion.
        image = Image.frombytes("RGB", raw.size, raw.bgra, "raw", "BGRX")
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
        if self.codec == "raw":
            # Local in-process hop: hand the pipeline tightly-packed RGB24
            # bytes (one memcpy). No JPEG encode here, no imdecode in the
            # detector, no compression artifacts on the keypoints.
            payload = image.tobytes()
            codec = "raw"
        else:
            buffer = BytesIO()
            image.save(buffer, format="JPEG", quality=self.jpeg_quality, optimize=False)
            payload = buffer.getvalue()
            codec = "jpeg"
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
            codec=codec,
            payload=payload,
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
        roi_w = min(DEFAULT_CENTER_ROI_PX, width)
        roi_h = min(DEFAULT_CENTER_ROI_PX, height)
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
