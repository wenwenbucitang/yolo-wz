# win-app

Windows client for the low-latency vision control loop.

Two inference modes, one client:

- **Local (default, `local.enabled: true`)** — builds yolo-server's
  `detector → tracker → Kalman → PID` pipeline **in-process**
  (`app/local_pipeline.py`, importing the sibling `../yolo-server` package).
  Frames never leave the machine: capture → inference → cursor, zero network
  round-trip. Tuning comes from the same `configs/server.yaml` the remote
  server reads, so local and remote share one source of truth.
- **Remote (fallback / `--mode remote`)** — classic split: JPEG frames over
  QUIC/TCP/UDP to a `yolo-server` instance, control packets back. If local
  startup fails for any reason (no torch/ultralytics, no weights, no
  yolo-server checkout), the client logs why and falls back to remote
  automatically.

Responsibilities:
- Capture a centered ROI with the native DXGI module, `bettercam`/`dxcam`, `mss`, or Pillow ImageGrab (tiered fallback).
- Encode frames as JPEG.
- Feed frames to the in-process pipeline (local) or send them to `yolo-server` (remote).
- Apply control packets; dry-run prints by default.
- Optionally execute relative mouse movement with SendInput using `--execute`.

Optional native capture backend (Tier 0): a self-controlled
`IDXGIOutputDuplication` module (`native/dxgi_capture/`) that does the ROI crop
on the GPU and skips `PIL.fromarray`. Build it with `.\build_native.ps1` and
enable via `capture.method: native_dxgi` (or `--capture-method native_dxgi`); it
falls back to the chain above if the DLL is missing or fails. See
[`native/dxgi_capture/README.md`](native/dxgi_capture/README.md).

Run (local mode — needs the inference stack):

```powershell
# CUDA torch first on NVIDIA boxes (CPU wheels can't hold 60 FPS):
#   py -m pip install torch --index-url https://download.pytorch.org/whl/cu128
py -m pip install -r requirements-local.txt
py -m app.main --config ..\configs\client_windows.yaml
```

Run (remote only — lightweight install):

```powershell
py -m pip install -r requirements.txt
py -m app.main --config ..\configs\client_windows.yaml --mode remote --server 127.0.0.1
```

`--mode local|remote` overrides the config's `local.enabled`. The GUI
(`py -m app.gui`) exposes the same switch; the packaged exe (yolo-aim.spec)
excludes torch/ultralytics by design, so it always ends up in remote mode.

Use `--roi X Y W H` to target a specific native-pixel region. With no ROI, the client captures a centered 640x640 region (matches the pose model input).

Execution is dry-run by default. Add `--execute` only after confirming the control output is safe.
