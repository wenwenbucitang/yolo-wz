# Vision Control Deployment Notes

This project is currently wired for the Stage-1/Stage-2 path in `zb1.txt`: UDP transport, JPEG frames, a testable server pipeline, in-repo IoU tracking, Kalman smoothing, PID control, watchdog handling, and dry-run clients by default.

## Config Files

Default configs live in:

- `configs/server.yaml` — inference tuning (model/tracker/Kalman/PID). Read by
  the standalone server AND by win-app's local in-process mode, so both run
  the same numbers.
- `configs/client_windows.yaml` — capture/executor/transport + `local:` block.

Precedence is:

1. CLI arguments
2. YAML config
3. Code defaults

The old commands still work without `--config`.

## Local In-Process Mode (default on Windows)

`configs/client_windows.yaml` ships with `local.enabled: true`: the client
builds yolo-server's detector → tracker → Kalman → PID pipeline inside its own
process (`win-app/app/local_pipeline.py`) and skips the network entirely —
先跟得上、跟得死：本机闭环没有 WAN 往返。The remote path below stays fully
wired as the automatic fallback: if local startup fails (missing
torch/ultralytics, missing weights, no yolo-server checkout), the client logs
`[local] in-process pipeline unavailable (...); falling back to remote ...`
and connects out instead.

```powershell
# On the Windows box, from the repo checkout:
cd win-app
py -m pip install -r requirements-local.txt   # CUDA torch first on NVIDIA boxes
py -m app.main --config ..\configs\client_windows.yaml
```

Force a mode from the CLI regardless of YAML: `--mode local` / `--mode remote`.
Inference settings (model paths, ByteTrack, Kalman, PID, assist zone) come from
`local.server_config` — by default the same `configs/server.yaml` documented
below, so tuning carries over 1:1 between local and remote runs. The packaged
exe (yolo-aim.spec) excludes the inference stack on purpose and therefore
always runs remote.

## Run Server (remote mode / standalone)

```bash
cd yolo-server
python3 -m server.main --config ../configs/server.yaml
```

Useful overrides:

```bash
python3 -m server.main --config ../configs/server.yaml --video-port 25200 --control-port 25201 --metrics-interval-s 0
```

Without `model.model_path`, the server uses `NullDetector` so local UDP loopback tests can run without Ultralytics or a model file.

When `model.engine_path` points to a valid `.engine` file, the server prefers TensorRT and falls back to the PyTorch weights automatically — see [TensorRT Acceleration](#tensorrt-acceleration) below.

## Run Clients

Windows (add `--mode remote` to skip the local-mode attempt explicitly):

```bash
cd win-app
python3 -m app.main --config ../configs/client_windows.yaml --mode remote
```

The config defaults to dry-run. Add `--execute` only when you intentionally want OS-level mouse movement. Verification commands must not use `--execute`.

## Verification

```bash
python3 -m compileall -q yolo-server/server win-app/app tools
python3 tools/config_smoke_test.py
python3 win-app/tests/test_local_pipeline.py
python3 tools/bytetrack_smoke_test.py
python3 tools/quic_protocol_test.py
python3 tools/loopback_test.py --frames 6
# Requires aioquic + cryptography and a dev cert:
#   pip install aioquic cryptography
#   python3 tools/generate_quic_cert.py --out-dir configs/certs
python3 tools/quic_loopback_test.py --frames 4
```

The smoke tests check config loading, CLI override behavior, ByteTrack two-stage ID retention (including buffered disappearance → eviction → new id), empty-detector resilience, QUIC chunk framing / reassembly, and an end-to-end QUIC handshake-and-control round-trip preserving the head-keypoint contract. `app.main` imports do not require Pillow/ImageGrab/Quartz/dxcam.

## QUIC Transport

QUIC uses unreliable DATAGRAMs end to end — no HOL blocking, no per-frame retransmission. Each JPEG video frame is fragmented into chunks ≤ `quic.max_datagram_size` (default 1200 B) tagged with `frame_id`/`chunk_idx`/`chunk_count`; the server reassembles in order and drops older incomplete frames as soon as a newer frame finishes. Control packets are small enough to ride in a single DATAGRAM.

### One-time cert (dev)

```bash
pip install aioquic cryptography
python3 tools/generate_quic_cert.py --out-dir configs/certs
```

This writes `configs/certs/server.pem` / `server.key` covering `localhost`, `127.0.0.1`, `::1`. Pass `--san <host>` to add LAN names.

### Server startup

```bash
cd yolo-server
python3 -m server.main \
  --config ../configs/server.yaml \
  --protocol quic \
  --quic-cert ../configs/certs/server.pem \
  --quic-key  ../configs/certs/server.key \
  --quic-max-datagram-size 1200
```

Server expects the cert/key paths to exist; missing files fail loudly. `quic.idle_timeout_s` controls how long the QUIC connection survives without traffic before being closed.

### Client startup

```bash
# Loopback (accept self-signed cert):
python3 -m app.main \
  --config ../configs/client_windows.yaml \
  --mode remote \
  --protocol quic --server 127.0.0.1 --video-port 6006 \
  --quic-insecure

# LAN with a CA bundle:
python3 -m app.main \
  --config ../configs/client_windows.yaml \
  --protocol quic --server 192.168.1.10 --video-port 6006 \
  --quic-ca-file ../configs/certs/server.pem \
  --quic-server-name yolo-quic-dev
```

### Latency knobs

Most relevant settings, server and client:

| Knob | Default | Effect |
|------|---------|--------|
| `quic.max_datagram_size` | 1100 | Outbound DATAGRAM byte budget per chunk. Sits below QUIC's default 1280-byte MTU after packet/AEAD overhead so chunks are not silently deferred. Larger = fewer chunks per frame, but pushing past 1200 risks the QUIC layer dropping frames. |
| `service.max_frame_age_ms` | 200 | Stale-frame drop ceiling. Lower it to push P95 latency tighter at the cost of more drops under congestion. |
| `quic.idle_timeout_s` | 30 | How long the connection survives without traffic. Lower if you want faster reconnect cycles in flaky NAT. |
| `executor.watchdog_ms` | 100 | Client kills output if controls stop arriving for this long. Tune below `max_frame_age_ms`. |

### Explicit fallback policy

Transport selection is explicit. `protocol: quic` requires aioquic + the cert/key block; missing pieces raise on startup rather than silently downgrading to TCP or UDP. Old TCP and UDP paths keep working when `protocol: tcp` / `protocol: udp` is set — they are the same code paths as before and are unaffected by the QUIC additions.

## TensorRT Acceleration

The server can optionally run YOLO26-pose on a TensorRT FP16 engine instead of the eager PyTorch path. Startup picks the strongest available backend automatically:

1. `model.engine_path` — if the file exists and loads, the server uses `UltralyticsTrtDetector` (FP16). You'll see `[detector] using TensorRT engine: <path> (FP16)` in the startup log.
2. `model.model_path` — PyTorch `.pt` fallback if the engine is missing, mismatched, or fails its first frame.
3. `NullDetector` — synthetic head fallback so transport/loopback tests still work without weights.

The fallback chain is wired so a bad or stale `.engine` cannot bring the server down: engine construction errors and first-frame runtime errors both swap permanently to the `.pt` detector (or `NullDetector` if `.pt` is also missing) and the server keeps serving frames.

### Build the engine (target GPU only)

`.engine` files are GPU-/driver-/TRT-version-specific — they must be built on the GPU that will run them. Don't commit the `.engine` to git.

```bash
pip install -r yolo-server/requirements.txt   # pulls tensorrt + onnx + onnxslim on Linux/x86_64
python3 tools/export_trt.py
# Equivalent explicit form:
python3 tools/export_trt.py \
  --pt yolo-server/model/yolo26s-pose.pt \
  --out yolo-server/model/yolo26s-pose.engine \
  --imgsz 640 --workspace 4
```

Expect roughly 2–5 minutes of build time the first time (TensorRT autotunes kernels). `--no-half` builds an FP32 engine if you need to bisect a numerical difference. The exporter creates `yolo-server/model/` if it's not already there and prints the final `.engine` path.

### Run the server with TRT

No new CLI is required once the `.engine` exists in the path `model.engine_path` points at:

```bash
cd yolo-server
python3 -m server.main --config ../configs/server.yaml
```

CLI override is available for ad-hoc benchmarking:

```bash
python3 -m server.main --config ../configs/server.yaml \
  --engine-path ../yolo-server/model/yolo26s-pose.engine
```

Expected startup line on success:

```
[detector] using TensorRT engine: /…/yolo-server/model/yolo26s-pose.engine (FP16)
```

If you instead see one of:

```
[detector] engine_path not usable (...); falling back to PyTorch / NullDetector
[detector] engine construction failed (...); falling back to PyTorch / NullDetector
[detector] <engine> detect failed (...); permanently falling back to next detector
```

…the server is running on the `.pt` fallback. Re-export the engine on the target GPU (or delete the stale `.engine`) and restart. There is no client-side change in either case — the control protocol is identical.

### Expected latency

The deployment target is **RTX 5090 / TensorRT FP16**. On that class of hardware, with YOLO26s-pose at 640×640, expect roughly:

| Metric (periodic `[metrics]` line) | TensorRT FP16 (target) | PyTorch `.pt` (fallback) |
|------------------------------------|------------------------|---------------------------|
| `infer` p50                        | ~2–4 ms                | ~10–15 ms                 |
| `pose_infer_ms` p50                | ~2–4 ms                | ~10–15 ms                 |
| `server_total` p50                 | ~10 ms                 | ~20 ms                    |

These are hardware-dependent: lower-tier GPUs (A4000, 4060, A100 etc.) trade off accordingly, and CPU-only boxes will not run the engine at all — the server stays on the PT fallback there. Verify on your own hardware by comparing the `infer` p50/p95 in the periodic `[metrics]` log line before and after exporting the engine.

## Stage 3/4 Gaps

These fields are documented placeholders, not active implementations yet:

- Full upstream YOLOX ByteTrack parity. `server/tracker.py` now has an in-repo
  ByteTrack-style two-stage IoU tracker, but it intentionally does not add a
  separate per-track Kalman model because downstream head tracking already
  owns Kalman smoothing.
- Windows NVENC encoding. The client still encodes JPEG with Pillow (remote
  mode); local mode keeps the JPEG hop for now too — a raw-BGR fast path from
  capture into the in-process detector is the obvious next latency win.
- Server NVDEC and GPU-side postprocess/NMS.
- WebRTC transport. QUIC is now wired (see above); WebRTC remains out of scope.
