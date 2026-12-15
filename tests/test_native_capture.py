"""Mocked DXGI ABI, fallback, ownership, color and configuration checks."""

from __future__ import annotations

import ctypes
import os
import tempfile
import unittest
from unittest.mock import patch

from app.capture import Roi, ScreenCapture
from app.dxgi_native import NativeCaptureError, NativeDxgiCapture
from app.main import build_run_config, parse_args


class _FakeNative:
    """Stand-in for NativeDxgiCapture with scripted grab() behaviour."""

    def __init__(self, result=None, raises=None):
        self._result = result
        self._raises = raises
        self.calls = 0

    def grab(self, x, y, w, h, timeout_ms=8):
        self.calls += 1
        if self._raises is not None:
            raise self._raises
        return self._result


def _solid_bgra(w: int, h: int, b: int, g: int, r: int) -> bytes:
    """A w*h tight-packed BGRA buffer of one color (alpha 255)."""
    return bytes([b, g, r, 255]) * (w * h)


class TestNativeWrapper(unittest.TestCase):
    @patch("app.dxgi_native._load_library", side_effect=NativeCaptureError("missing DLL"))
    def test_construct_raises_when_unavailable(self, _load):
        # On this (non-Windows) host the Windows-only guard fires; on a Windows
        # host without the built DLL the not-found guard fires. Either way the
        # caller gets a NativeCaptureError to fall back on — never a crash.
        with self.assertRaises(NativeCaptureError):
            NativeDxgiCapture()

    @patch("app.dxgi_native._load_library")
    def test_destination_ownership(self, load):
        lib = load.return_value
        lib.dxgi_capture_create.return_value = 1

        def write(handle, x, y, w, h, timeout, dst, size):
            self.assertEqual(size, w * h * 4)
            ctypes.memset(dst, x, size)
            return 0

        lib.dxgi_capture_grab_into.side_effect = write
        backend = NativeDxgiCapture()
        first = backend.grab(42, 0, 1, 2)[0]
        second = backend.grab(77, 0, 1, 2)[0]
        backend.close()
        backend.close()
        lib.dxgi_capture_destroy.assert_called_once()
        self.assertEqual(bytes(first), bytes([42]) * 8)
        self.assertEqual(bytes(second), bytes([77]) * 8)


class TestCaptureFallback(unittest.TestCase):
    @patch("app.dxgi_native._load_library", side_effect=NativeCaptureError("missing DLL"))
    def test_init_native_degrades_cleanly(self, _load):
        cap = ScreenCapture(roi=Roi(0, 0, 8, 8), use_native=True)
        cap._init_native()  # real loader; unavailable here -> must not raise
        self.assertTrue(cap._native_initialized)
        self.assertFalse(cap._native_ok)
        self.assertIsNone(cap._native)

    def test_capture_native_color_order_red(self):
        import io

        from PIL import Image

        w, h = 8, 8
        cap = ScreenCapture(roi=Roi(0, 0, w, h), use_native=True)
        # Pure red in BGRA byte order is [B=0, G=0, R=255, A=255].
        cap._native = _FakeNative(result=(_solid_bgra(w, h, 0, 0, 255), w, h))
        cap._native_ok = True
        cap._native_initialized = True
        cap._initialized = True

        packet = cap._capture_native()
        self.assertIsNotNone(packet)
        self.assertEqual(packet.codec, "jpeg")
        self.assertEqual((packet.width, packet.height), (w, h))
        self.assertEqual((packet.roi_w, packet.roi_h), (w, h))
        self.assertGreater(cap.last_grab_ms, 0.0)
        self.assertGreater(cap.last_encode_ms, 0.0)
        self.assertEqual(cap.frame_id, 1)

        # Decode the JPEG back: a correct BGRX decode yields red, a swapped one
        # yields blue. JPEG is lossy, so assert with generous channel margins.
        r, g, b = Image.open(io.BytesIO(packet.payload)).convert("RGB").getpixel((w // 2, h // 2))
        self.assertGreater(r, 200, "red channel lost -> BGRA/RGB order is wrong")
        self.assertLess(b, 60, "blue channel high -> channels are swapped")
        self.assertLess(g, 60)

    def test_capture_native_timeout_does_not_refresh_old_pixels(self):
        w, h = 4, 4
        cap = ScreenCapture(roi=Roi(0, 0, w, h), use_native=True)
        cap._native_ok = True
        cap._native_initialized = True
        cap._initialized = True

        # No frame yet and nothing cached -> None (caller falls through once).
        cap._native = _FakeNative(result=None)
        self.assertIsNone(cap._capture_native())

        # Prime the cache with one real frame...
        cap._native = _FakeNative(result=(_solid_bgra(w, h, 255, 0, 0), w, h))
        self.assertIsNotNone(cap._capture_native())

        # A timeout must not stamp an old frame with a new capture time.
        cap._native = _FakeNative(result=None)
        self.assertIsNone(cap.capture())
        self.assertEqual(cap.frame_id, 1)

    def test_capture_dispatches_to_native_first(self):
        # The public capture() entry point must take the native branch (not the
        # bettercam chain) when use_native is on and the backend is healthy.
        w, h = 4, 4
        cap = ScreenCapture(roi=Roi(0, 0, w, h), use_native=True)
        cap._native = _FakeNative(result=(_solid_bgra(w, h, 0, 0, 255), w, h))
        cap._native_ok = True
        cap._native_initialized = True
        cap._initialized = True  # skip real _init_native (unavailable here)

        packet = cap.capture()
        self.assertEqual((packet.width, packet.height), (w, h))
        self.assertEqual(cap._native.calls, 1)  # served by native, no fallthrough

    def test_capture_native_error_disables_backend(self):
        cap = ScreenCapture(roi=Roi(0, 0, 4, 4), use_native=True)
        cap._native = _FakeNative(raises=NativeCaptureError("device removed"))
        cap._native_ok = True
        cap._native_initialized = True
        cap._initialized = True

        self.assertIsNone(cap._capture_native())
        self.assertFalse(cap._native_ok)  # one fatal grab disables the tier
        self.assertIsNone(cap._native)


class TestConfigPlumbing(unittest.TestCase):
    def _cfg_from_yaml(self, body: str, argv=None):
        with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as f:
            f.write(body)
            path = f.name
        try:
            return build_run_config(parse_args(["--config", path, *(argv or [])]))
        finally:
            os.unlink(path)

    def test_method_native_from_yaml(self):
        cfg = self._cfg_from_yaml("capture:\n  method: native_dxgi\n  output_index: 2\n")
        self.assertEqual(cfg.capture_method, "native_dxgi")
        self.assertEqual(cfg.capture_output_index, 2)

    def test_method_defaults_to_dxgi(self):
        cfg = self._cfg_from_yaml("capture:\n  fps: 60\n")
        self.assertEqual(cfg.capture_method, "dxgi")
        self.assertEqual(cfg.capture_output_index, 0)

    def test_unknown_method_falls_back_to_dxgi(self):
        cfg = self._cfg_from_yaml("capture:\n  method: vulkan_magic\n")
        self.assertEqual(cfg.capture_method, "dxgi")

    def test_cli_overrides_yaml(self):
        cfg = self._cfg_from_yaml(
            "capture:\n  method: dxgi\n",
            argv=["--capture-method", "native_dxgi", "--capture-output-index", "1"],
        )
        self.assertEqual(cfg.capture_method, "native_dxgi")
        self.assertEqual(cfg.capture_output_index, 1)
