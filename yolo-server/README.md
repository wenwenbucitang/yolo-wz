# yolo-server

NVIDIA-side server for the first low-latency vision-control MVP.

Responsibilities:
- Receive UDP video packets from `mac-app` or `win-app`.
- Decode JPEG metadata and payload.
- Run a detector adapter.
- Keep target identity stable with the in-repo ByteTrack-style tracker.
- Convert target error into `dx` / `dy` with a bounded PID-style controller.
- Send control packets back over UDP.

The detector uses Ultralytics **YOLO26 pose** (`yolo26s-pose.pt` by default; configurable via `configs/server.yaml` → `model.model_path` or `--model-path`). `tracker.type` defaults to `bytetrack` and can be set to `iou` for the older fallback tracker. A `NullDetector` is used as a fallback for transport testing when the model path is explicitly set to `null`.

Run:

```bash
python3 -m pip install -r requirements.txt
python3 -m server.main --host 0.0.0.0 --video-port 5000 --control-port 5001
```
