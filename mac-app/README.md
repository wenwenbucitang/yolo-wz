# mac-app

Mac client for the low-latency vision control MVP.

Responsibilities:
- Capture screen frames with Pillow ImageGrab as the first runnable MVP path.
- Encode frames as low-latency JPEG packets.
- Send video packets to `yolo-server` over UDP.
- Receive control packets and print them by default.
- Optionally execute mouse movement through Quartz with `--execute`.

Run:

```bash
python3 -m pip install -r requirements.txt
python3 -m app.main --server 127.0.0.1 --fps 30
```

Execution is dry-run by default. Add `--execute` only after confirming the server output is safe.
