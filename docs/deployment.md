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
  --config ../configs/client_mac.yaml \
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
- WebRTC transport. QUIC is now wired (see above); WebRTC remains out of scope.
