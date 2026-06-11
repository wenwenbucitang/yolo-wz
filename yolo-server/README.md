# yolo-server

NVIDIA-side server for the first low-latency vision-control MVP.

Responsibilities:
- Receive video frames from `win-app` over **QUIC DATAGRAM** (default), or legacy TCP / UDP. The same `detector → tracker → estimator → PID` pipeline can also be embedded in-process by `win-app` (local mode, no network hop) via `server.main.build_pipeline_from_config`.
- Decode JPEG metadata and payload.
- Run a detector adapter.
- Keep target identity stable with the in-repo ByteTrack-style tracker.
- Convert target error into `dx` / `dy` with a bounded PID-style controller.
- Send control packets back over the same QUIC connection (or the configured legacy transport).

The detector uses Ultralytics **YOLO26 pose** (`yolo26s-pose.pt` by default; configurable via `configs/server.yaml` → `model.model_path` or `--model-path`). `tracker.type` defaults to `bytetrack` and can be set to `iou` for the older fallback tracker. A `NullDetector` is used as a fallback for transport testing when the model path is explicitly set to `null`.

## Run (QUIC, default)

```bash
python3 -m pip install -r requirements.txt

# One-time: generate a dev TLS cert (run from repo root)
python3 ../tools/generate_quic_cert.py --out-dir ../configs/certs --san <YOUR_SERVER_IP>

# Start — cert/key paths in configs/server.yaml resolve relative to the YAML
# file, so the same command works from anywhere.
python3 -m server.main --config ../configs/server.yaml --host 0.0.0.0 --video-port 6006
```

Successful startup prints:

```
server listening on 0.0.0.0:6006 QUIC alpn=yolo-quic/1 mtu=1100
```

QUIC runs over **UDP**, so cloud security groups must open **UDP/6006**.

## Legacy TCP / UDP

Use only when QUIC isn't an option (e.g., a proxy that strips UDP). Override at the CLI:

```bash
python3 -m server.main --config ../configs/server.yaml --protocol tcp
python3 -m server.main --config ../configs/server.yaml --protocol udp
```
