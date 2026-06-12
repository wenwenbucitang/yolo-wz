# Architecture

Real-time vision-control loop, per `zb1.txt`. Two Python packages
(`win-app`, `yolo-server`) share an identical wire format and minimal shared
utilities, and support two deployment shapes off the same pipeline code.

**Local mode (default — `local.enabled: true` in client_windows.yaml).**
The client embeds yolo-server's pipeline in-process via
`win-app/app/local_pipeline.py`; frames never leave the machine:

```
┌───────────────────────── win-app process ─────────────────────────────┐
│ capture thread           local-infer thread           control-exec    │
│  capture → JPEG ─▶ LatestSlot ─▶ InferencePipeline ─▶ LatestSlot ─▶   │
│  (FramePacer)      (drop-stale)   Detector→ByteTrack    ControlLoop   │
│                                   →Kalman→PID           → executor    │
└────────────────────────────────────────────────────────────────────────┘
```

`LocalPipelineTransport` exposes the same surface as the socket transports
(`start / send_video / get_control / last_control_ts_ns / close`), so the
capture loop, ControlLoop, executor, and metrics code paths are identical in
both modes. The pipeline itself is imported from `yolo-server` (never copied)
and built by the same `server.main.build_pipeline` the remote server uses,
off the same `configs/server.yaml`. If local startup fails (missing torch /
ultralytics / weights / yolo-server checkout) the client logs the reason and
falls back to remote mode automatically.

**Remote mode (fallback, and the standalone server deployment):**

```
┌──────────────┐  UDP / TCP / QUIC video  ┌──────────────────┐
│  win-app     │ ───────────────────────▶│  yolo-server     │
│  capture     │                         │   receive thread │
│  encode JPEG │                         │   ↓ LatestSlot   │
│  send frame  │                         │   inference loop │
│  recv ctl    │◀──── control packet ────│     Detector     │
│  watchdog    │                         │     ByteTracker  │
│  apply / log │                         │     Kalman       │
└──────────────┘                         │     PID          │
                                         │   send thread    │
                                         └──────────────────┘
```


## Wire format (common to both packages)

`VideoPacket` and `ControlPacket` are defined in `protocol.py` (byte-
identical copy in `yolo-server/server/` and `win-app/app/`). Local mode
bypasses the wire encoding entirely — the same dataclasses are handed across
the in-process LatestSlots — but keeps every field/timestamp contract.
Every stage timestamp the doc §9 requires is carried in the packet:

- VideoPacket: `frame_id`, `timestamp_capture_ns`, `timestamp_encode_ns`,
  `timestamp_client_send_ns`, ROI, codec, payload. Codec is `jpeg` on every
  wire transport; `raw` (tightly-packed RGB24) is the local-mode fast path —
  capture skips the JPEG encode and the detector skips imdecode, removing
  the largest avoidable per-frame latency on the in-process loop.
- ControlPacket: `frame_id`, `timestamp_capture_ns` (echoed),
  `timestamp_server_recv_ns`, `timestamp_infer_end_ns`,
  `timestamp_track_end_ns`, `timestamp_control_end_ns`,
  `timestamp_server_send_ns`, `valid`, `target_id`, `dx`, `dy`,
  `confidence`, `mode` (`track`/`lost`/`stop`), `latency_estimate_ms`,
  the pose payload (`head_*`, `keypoint_valid`, `predicted_x/y/vx/vy`,
  `prediction_valid`), plus:
  - `pred_horizon_ms` — the predict-ahead horizon the server actually
    applied (latency compensation + dropout coast). The client extrapolates
    the RESIDUAL frame age beyond it along `predicted_v` (clock-safe:
    capture is stamped client-side in both modes), then keeps coasting
    between packets — control rate decouples from inference rate.
  - `aim_weight` — assist-zone authority in [0,1]. The live client follows
    `predicted_x/y` directly and never consumes `dx/dy`, so this field is
    what makes the assist zone act on the real cursor (the executor scales
    its planner step by it).
  Both fields decode with safe defaults; old/new client-server mixes work.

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
  CLI > YAML > built-in default. Pipeline assembly lives in
  `build_pipeline(args)` / `build_pipeline_from_config(path)` so win-app's
  local mode constructs the exact same pipeline the standalone server runs —
  add new pipeline wiring there, never inline in `main()`.

## Client pipeline (`win-app/app/`)

- `capture.py` — `WindowsCapture`. Capture backends (native DXGI, bettercam/
  dxcam, mss, Pillow `ImageGrab`) are **lazy-imported** inside `capture()` so
  `import app.main` works without those packages installed.
- `local_pipeline.py` — `LocalPipelineTransport` + `build_local_transport`:
  transport-shaped wrapper that runs `server.main.build_pipeline`'s
  InferencePipeline on a dedicated `local-infer` thread (depth-1 LatestSlot in,
  drop-stale like the server's inference loop, LatestSlot out). Selected by
  `local.enabled` / `--mode local`; any startup failure falls back to the
  remote transports below.
- `transport.py` — `UdpClient`: video sender socket + control receive
  thread that pushes into a `LatestSlot`; exposes `pop_control()` and
  `last_control_ts_ns` for watchdog.
- `executor.py` — `DryRunExecutor` (logs the packet) and
  `WindowsSendInputExecutor` (lazy ctypes.windll use). `ExecutorLimits`
  covers clamp, rate limit (px/s), deadzone, and the follow planner.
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
  `ControlLoop.tick`. The same two-thread split applies unchanged in local
  mode — only the transport object differs.

## Common modules (byte-identical across both packages)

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
