# Architecture (Stage 2)

Distributed real-time vision-control loop, per `zb1.txt`. Three Python
packages share an identical wire format and minimal shared utilities.

```
┌──────────────┐  UDP / TCP / QUIC video  ┌──────────────────┐
│  Client      │ ───────────────────────▶│  yolo-server     │
│  (mac/win)   │                         │   receive thread │
│  capture     │                         │   ↓ LatestSlot   │
│  encode JPEG │                         │   inference loop │
│  send frame  │                         │     Detector     │
│  recv ctl    │◀──── control packet ────│     ByteTracker  │
│  watchdog    │                         │     Kalman       │
│  apply / log │                         │     PID          │
└──────────────┘                         │   send thread    │
                                         └──────────────────┘
```

Transport: `service.protocol` (server) and `network.protocol` (client) pick
between `udp`, `tcp`, and `quic`. QUIC fragments each video frame into
unreliable DATAGRAMs (≤ `quic.max_datagram_size`), eliminating TCP HOL
blocking without giving up congestion control. Control packets are small
enough to ride a single DATAGRAM in any of the three modes.

## Wire format (common to all three packages)

`VideoPacket` and `ControlPacket` are defined in `protocol.py` (byte-
identical copy in `yolo-server/server/`, `win-app/app/`, `mac-app/app/`).
Every stage timestamp the doc §9 requires is carried in the packet:

- VideoPacket: `frame_id`, `timestamp_capture_ns`, `timestamp_encode_ns`,
  `timestamp_client_send_ns`, ROI, codec, payload.
- ControlPacket: `frame_id`, `timestamp_capture_ns` (echoed),
  `timestamp_server_recv_ns`, `timestamp_infer_end_ns`,
  `timestamp_track_end_ns`, `timestamp_control_end_ns`,
  `timestamp_server_send_ns`, `valid`, `target_id`, `dx`, `dy`,
  `confidence`, `mode` (`track`/`lost`/`stop`), `latency_estimate_ms`.

## Server pipeline (`yolo-server/server/`)

- `detector.py` — `Detector` interface, `NullDetector` (synthetic moving
  target for transport tests), `UltralyticsDetector` (lazy import).
- `tracker.py` — `ByteTracker`: ByteTrack-style two-stage IoU association
  with high-confidence matching, low-confidence rescue matching, stable
  `track_id`, and `track_buffer` survival. `IouTracker` remains available
  behind `tracker.type: iou` for fallback and comparison.
- `estimator.py` — `KalmanEstimator2D`: hand-rolled constant-velocity 4D
  state, 2D measurement, FilterPy-shaped API. No numpy required.
- `controller.py` — `PidController`: per-axis PID with deadzone, output
  clamp, anti-windup on integral.
- `pipeline.py` — `InferencePipeline.run(packet, recv_ns)` chains
  detector → tracker → estimator → controller and records per-stage
  metrics. Synchronous and unit-testable.
- `service.py` — three threads:
  1. `recv` thread: UDP `recvfrom` → `decode_video` → `LatestSlot.put`.
  2. `inference` thread: `LatestSlot.get` → drop if older than
     `max_frame_age_ms` → `pipeline.run` → UDP send control.
  3. `metrics` thread: every `metrics_interval_s` log `dropped_stale`
     + per-stage P50/P95/P99.
- `main.py` — argparse + YAML (`--config configs/server.yaml`); precedence
  CLI > YAML > built-in default.

## Client pipeline (`mac-app/app/`, `win-app/app/`)

- `capture.py` — `MacCapture` / `WindowsCapture`. Pillow `ImageGrab` and
  `dxcam` are **lazy-imported** inside `capture()` so `import app.main`
  works without those packages installed.
- `transport.py` — `UdpClient`: video sender socket + control receive
  thread that pushes into a `LatestSlot`; exposes `pop_control()` and
  `last_control_ts_ns` for watchdog.
- `executor.py` — `DryRunExecutor` (logs the packet), `QuartzExecutor` /
  `WindowsSendInputExecutor` (lazy `import Quartz` / lazy ctypes.windll
  use). `ExecutorLimits` covers clamp, rate limit (px/s), deadzone.
- `main.py` — argparse + YAML (`--config configs/client_*.yaml`). The
  main loop:
  - capture → stamp `timestamp_client_send_ns` → UDP send.
  - read latest control packet (`pop_control`):
    - `frame_id <= last_applied_frame` → ignore (replay defense).
    - else advance `last_applied_frame`; compute `_why_stop(control)`.
      If reason is `None` → `executor.apply(control)` and mark
      `output_active`. Otherwise call `executor.stop()` and log once
      on transition.
  - No control received: if silence > `watchdog_ms`, stop.
  - Periodic client-side metrics line (capture→send, end-to-end, etc.).
- **win-app decoupling** — `win-app/app/main.py` splits the single loop into
  two threads to cut control→cursor latency on a lag-dominated link: a capture
  thread (capture → send, paced by `app/pacing.py:FramePacer` on an absolute
  schedule, so scheduling error doesn't accumulate into drift) and a
  `control-exec` thread that blocks on `transport.get_control(timeout)` and
  applies the latest packet the instant it arrives instead of waiting out the
  rest of the capture period. The executor is owned solely by the control-exec
  thread (its rate-limit/freshness state stays single-threaded); the capture
  thread only publishes the aim context (an atomic ref write; ROI is constant
  per session). The apply-once dedup, `_why_stop`, and watchdog logic live in
  `ControlLoop.tick`. mac-app still uses the single-threaded loop above.

## Common modules (byte-identical across the three packages)

`common.py`:
- `LatestSlot[T]` — queue depth 1 with overwrite-on-put semantics. Used
  in both server receive→infer hop and client control receive→apply hop
  to honor doc §4 "队列深度为 1 / 最新帧优先 / 过期帧丢弃".
- `LatencyStat` / `MetricsRegistry` — rolling window with P50/P95/P99
  and a compact one-line formatter.
- `load_yaml_config`, `cfg_get`, `cfg_resolve` — YAML loader + dotted
  lookup + CLI/YAML/default merge.

## Latency metrics surface

Server logs (every `metrics_interval_s` seconds, drop with 0):
- `uplink` (client_send → server_recv)
- `decode_to_recv`
- `infer`, `track`, `control`
- `server_total` (recv → server_send)
- `end_to_end_server` (capture → server_send)
- `dropped_stale` counter

Client logs (every `metrics.interval_s`):
- `capture_to_send`
- `rtt`, `control_age`, `end_to_end`
