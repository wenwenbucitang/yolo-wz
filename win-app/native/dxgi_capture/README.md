# Native DXGI capture backend (`yolo_win_dxgi_capture`)

Self-controlled **IDXGIOutputDuplication** ROI capture for win-app. This is the
optional Tier-0 capture backend: it owns its own D3D11 device, duplication
object, and a reusable STAGING texture, so one 640² ROI grab is a GPU
`CopySubresourceRegion` + one CPU `Map` — no `PIL.fromarray`/numpy in the grab
path. It plugs in behind the existing `bettercam → mss → PIL` chain, which stays
the fallback.

This is an *upgrade from the Python wrapper layer to a self-controlled native
DXGI module*, not a from-scratch "switch to DXGI": bettercam/dxcam already go
through Desktop Duplication. The win here is fewer copies and a GPU-side ROI
crop, so benchmark `grab` against the **bettercam baseline**, not against "no
DXGI".

## ABI

Flat C ABI (`dxgi_capture.h`), loaded from Python with `ctypes.CDLL` — matching
the project convention in `mac-app-C++/C++_executor` (not pybind11). Surface:
`dxgi_capture_create / _grab / _destroy / _last_error`. The grab returns
`DXGI_CAP_OK` (fresh), `DXGI_CAP_REUSE` (no new frame — DDA only emits on desktop
change), `DXGI_CAP_NODATA` (nothing yet), or `DXGI_CAP_ERROR` (caller falls back).
Surface is BGRA, `DXGI_FORMAT_B8G8R8A8_UNORM`; Python decodes it as `"BGRX"`.

## Build (Windows only)

Requires CMake ≥ 3.20 and an MSVC toolchain (Build Tools for Visual Studio or
the full IDE). From `win-app\` in a *Developer PowerShell for VS*:

```powershell
.\build_native.ps1
```

This configures + builds Release and stages the DLL at
`app\yolo_win_dxgi_capture.dll`, where `app/dxgi_native.py` finds it (also via
`%YOLO_DXGI_CAPTURE_DLL%`, the PyInstaller bundle, or the CMake build dir).
`build_exe.ps1` calls it automatically; both no-op cleanly if CMake/MSVC are
absent (the client just uses bettercam).

Then enable it in `configs/client_windows.yaml`:

```yaml
capture:
  method: native_dxgi
  output_index: 0   # which monitor to duplicate; 0 = primary
```

or per-run: `python -m app.main --config ... --capture-method native_dxgi`.

## What is verified where

- **Verified on macOS (CI-able, no DLL):** the ctypes loader degrades to a clean
  `NativeCaptureError` when the DLL/host is unavailable; `WindowsCapture` falls
  back to bettercam; the BGRA→RGB (`BGRX`) decode keeps channel order; the
  `capture.method` / `--capture-method` plumbing selects the backend. See
  `tests/test_native_capture.py`.
- **Must be verified on Windows (this module cannot be compiled on the dev Mac):**
  everything below.

## Windows verification checklist

These map to the original acceptance criteria. They are NOT yet checked off —
run them on the target Windows box after `build_native.ps1`.

- [ ] **Builds** with `build_native.ps1`; `app\yolo_win_dxgi_capture.dll` exists.
- [ ] **DLL actually loads (the silent-fallback trap):** with `method:
      native_dxgi`, the log shows `[capture] native dxgi backend: output=0 ...`,
      NOT `[capture] native dxgi unavailable (...)`. The most common reason for
      the latter despite a clean build is a missing VC++ runtime on the target —
      `/MT` static-linking (set in CMakeLists.txt) should prevent it, but
      confirm on a clean box, not just the build machine.
- [ ] **grab latency:** `grab_p95` is ≤ the bettercam baseline, or at least
      `grab_p99` is more stable. Compare `[client metrics]` lines for
      `method: dxgi` vs `native_dxgi` on the same machine/ROI.
- [ ] **encode not regressed:** `encode_p95` is unchanged (encode is still PIL
      JPEG; only the grab path changed).
- [ ] **Color sanity:** the server's detections are normal (no blue/red swap),
      confirming the `BGRX` decode is right end-to-end.
- [ ] **ACCESS_LOST recovery:** trigger a mode change / UAC secure desktop /
      fullscreen toggle; the loop keeps running and resumes capturing (no crash,
      no permanent fallback). Internally `DXGI_ERROR_ACCESS_LOST` rebuilds the
      duplication; device-removed rebuilds the device.
- [ ] **No leak over 2 h:** run continuously; handle count and GPU memory stay
      flat (the device, duplication, and staging texture are reused; staging is
      recreated only when the ROI size changes).

## Phase-1 limitations (documented, not bugs)

- **Single non-rotated output.** A rotated output fails `create` on purpose so
  Python falls back to bettercam (which handles rotation). The ROI must lie
  fully within the chosen output; out-of-bounds returns `DXGI_CAP_ERROR` →
  fallback.
- **Hybrid GPU.** `DuplicateOutput` returning `DXGI_ERROR_UNSUPPORTED` (wrong
  adapter on an Optimus/hybrid laptop) fails create → fallback. Pick the output
  whose adapter actually drives it via `output_index`.
- **Static desktop.** Desktop Duplication only emits a frame when the desktop
  changes; on a frozen screen `AcquireNextFrame` times out and we reuse the last
  frame. The grab retries the *first* acquire a few times so startup yields a
  frame (and the loop doesn't fall through and open a second bettercam
  duplication on the same output); steady-state timeouts are not retried. Under
  a moving game this is a non-issue.
- **GUI.** The Tkinter GUI does not expose this toggle yet — it is config/CLI
  only for Phase 1.

## Not in this phase

Overlay with `WDA_EXCLUDEFROMCAPTURE` + DirectComposition flip-model (no overlay
exists in win-app today), and NVENC (would change the wire protocol and the
server's JPEG decode). Both are deliberately deferred.
