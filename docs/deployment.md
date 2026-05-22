# Vision Control Deployment Notes

This project is currently wired for the Stage-1/Stage-2 path in `zb1.txt`: UDP transport, JPEG frames, a testable server pipeline, in-repo IoU tracking, Kalman smoothing, PID control, watchdog handling, and dry-run clients by default.

## Config Files

Default configs live in:

- `configs/server.yaml`
- `configs/client_windows.yaml`
- `configs/client_mac.yaml`

Precedence is:

1. CLI arguments
2. YAML config
3. Code defaults

The old commands still work without `--config`.

## Run Server

```bash
cd yolo-server
python3 -m server.main --config ../configs/server.yaml
```

Useful overrides:

```bash
python3 -m server.main --config ../configs/server.yaml --video-port 25200 --control-port 25201 --metrics-interval-s 0
```

Without `model.model_path`, the server uses `NullDetector` so local UDP loopback tests can run without Ultralytics or a model file.

## Run Clients

Windows:

```bash
cd win-app
python3 -m app.main --config ../configs/client_windows.yaml
```

Mac:

```bash
cd mac-app
python3 -m app.main --config ../configs/client_mac.yaml
```

Both configs default to dry-run. Add `--execute` only when you intentionally want OS-level mouse movement. Verification commands must not use `--execute`.

## Verification

```bash
python3 -m compileall -q yolo-server/server win-app/app mac-app/app tools
python3 tools/config_smoke_test.py
python3 tools/bytetrack_smoke_test.py
python3 tools/loopback_test.py --frames 6
```

The smoke tests check config loading, CLI override behavior, ByteTrack two-stage ID retention, and that `app.main` imports do not require Pillow/ImageGrab/Quartz/dxcam.

## Stage 3/4 Gaps

These fields are documented placeholders, not active implementations yet:

- Full upstream YOLOX ByteTrack parity. `server/tracker.py` now has an in-repo
  ByteTrack-style two-stage IoU tracker, but it intentionally does not add a
  separate per-track Kalman model because downstream head tracking already
  owns Kalman smoothing.
- TensorRT export/runtime. `model.engine_path`, FP16, ONNX, and `trtexec` benchmarking are not wired.
- Windows NVENC and Mac VideoToolbox encoding. Clients still encode JPEG with Pillow.
- Server NVDEC and GPU-side postprocess/NMS.
- Native Mac ScreenCaptureKit capture. The Mac MVP still uses Pillow ImageGrab when capture is actually run.
- QUIC/WebRTC transports. UDP is the only active transport.
