# win-app

Windows client for the low-latency vision control MVP.

Responsibilities:
- Capture a centered ROI with `dxcam`/DXGI when available, falling back to Pillow ImageGrab bbox capture.
- Encode frames as JPEG for the first UDP MVP.
- Send video packets to `yolo-server`.
- Receive control packets and print them by default.
- Optionally execute relative mouse movement with SendInput using `--execute`.

Run:

```powershell
py -m pip install -r requirements.txt
py -m app.main --server 127.0.0.1 --fps 30
```

Use `--roi X Y W H` to target a specific native-pixel region. With no ROI, the client captures a centered 512x512 region.

Execution is dry-run by default. Add `--execute` only after confirming the server output is safe.
