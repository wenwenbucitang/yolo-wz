# win-app

Windows client for the low-latency vision control MVP.

Responsibilities:
- Capture a centered ROI with `bettercam`/`dxcam` (DXGI Desktop Duplication) when available, falling back to `mss` then Pillow ImageGrab bbox capture.
- Encode frames as JPEG for the first UDP MVP.
- Send video packets to `yolo-server`.
- Receive control packets and print them by default.
- Optionally execute relative mouse movement with SendInput using `--execute`.

Optional native capture backend (Tier 0): a self-controlled
`IDXGIOutputDuplication` module (`native/dxgi_capture/`) that does the ROI crop
on the GPU and skips `PIL.fromarray`. Build it with `.\build_native.ps1` and
enable via `capture.method: native_dxgi` (or `--capture-method native_dxgi`); it
falls back to the chain above if the DLL is missing or fails. See
[`native/dxgi_capture/README.md`](native/dxgi_capture/README.md).

Run:

```powershell
py -m pip install -r requirements.txt
py -m app.main --server 127.0.0.1 --fps 30
```

Use `--roi X Y W H` to target a specific native-pixel region. With no ROI, the client captures a centered 640x640 region (matches the server's pose model input).

Execution is dry-run by default. Add `--execute` only after confirming the server output is safe.
