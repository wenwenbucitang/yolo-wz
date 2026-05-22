# 实时视觉控制项目落地方案

本文档是当前项目的唯一落地需求说明。任何开发者在没有聊天记忆、没有额外背景的情况下，应只按本文档推进，不扩展到无关方向。

## 0. 项目边界

项目目标：实现一个稳定、响应及时的分布式实时视觉控制系统。

固定链路：

```text
Windows/Mac 客户端截图
-> 编码
-> 传输到 NVIDIA 服务器
-> YOLO26s-pose 推理
-> 提取头部关键点
-> ByteTrack 保持目标 ID
-> Kalman 预测/平滑
-> PID 生成 dx/dy
-> 回传客户端
-> 客户端执行（默认 dry-run，真实执行需显式开启）
```

## 1. 必须实现的需求

### 1.1 客户端必须实现

客户端只做薄客户端，职责固定为：

- 截图：Windows 用 DXGI 路线，当前可用 `bettercam/dxcam -> mss -> PIL` fallback；Mac 用 Quartz，后续需要时再换 ScreenCaptureKit。
- ROI：必须支持配置 ROI，默认不要全屏。第一版建议 512x512 或 640x360。
- 编码：第一版允许 JPEG，但必须控制大小；目标单帧 30KB 到 100KB。后续再做 VideoToolbox/NVENC。
- 传输：必须给每帧写入 `frame_id`、采集时间、编码时间、发送时间、宽高、ROI、codec。
- 接收控制量：必须丢弃旧 `frame_id` 和过期控制量。
- 执行保护：必须有限幅、死区、速率限制、watchdog、目标丢失停止、网络超时停止。
- 默认 dry-run，真实执行必须显式开启。

验收指标：

```text
capture_to_send p50 <= 20ms
capture_to_send p95 <= 40ms
encoded frame <= 100KB
无控制量超过 100ms 自动停止
收到 lost/stop/invalid 立即停止输出
```

### 1.2 服务器必须实现

服务器负责全部 AI 和控制逻辑：

- 模型：必须使用 `yolo26s-pose.pt` 作为目标模型。
- 开发阶段先用 PyTorch 跑通；最终低延迟部署再导出 TensorRT FP16 engine。
- 目标点：必须从 pose keypoints 里提取头部关键点，不再使用 bbox 中心作为控制点。
- 头部关键点：默认使用 COCO keypoints `[0,1,2,3,4]`，即 nose、left_eye、right_eye、left_ear、right_ear。
- Tracker：ByteTrack 负责稳定目标 ID；bbox 用于跟踪，head point 用于控制。
- Kalman：只做状态估计、平滑、预测，不直接输出控制量。
- PID：只负责把预测 head point 与 aim center 的误差转换成 dx/dy。
- 状态模式：必须输出 `track`、`lost`、`stop` 中的一种。
- 只处理最新帧，过期帧直接丢弃。

验收指标：

```text
服务端可用 NullDetector 跑通链路
PyTorch yolo26s-pose 能输出 bbox + keypoints
head_valid_rate 有统计
head_confidence 有统计
head_jump_px 有统计
track_id_switch_count 有统计
server_total / infer / track / control 均有 P50/P95/P99
```

### 1.3 传输层必须实现

第一版可以保留当前 TCP 模式用于 AutoDL/SeetaCloud 这类映射环境，但必须满足：

- TCP 必须使用长度前缀 frame，不允许粘包解析错误。
- 必须 `TCP_NODELAY`。
- 必须 latest-only，旧帧不能排队参与推理。
- `max_frame_age_ms` 超过阈值必须丢弃。

低延迟正式版必须升级为以下之一：

- 局域网/自控网络：UDP 分片与重组，单 chunk 不超过 1200 bytes。
- 公网/NAT：QUIC 或 WebRTC。

无论哪种传输，都必须遵守：

```text
视频帧可丢不可等
控制量小包优先
所有包带 frame_id 和 timestamp
持续记录 RTT、P95、P99
```

## 2. 暂不实现的需求

以下内容不是第一版落地必需，不能抢主线：

- OBS 链路。
- WebRTC/QUIC，在 TCP MVP 稳定前不做。
- NVENC/VideoToolbox，在 JPEG + ROI 稳定前不做。
- TensorRT，在 PyTorch + yolo26s-pose + head keypoint 全部正确前不做。
- 官方完整 ByteTrack 替换，在当前 tracker 验收前不做。
- FilterPy/simple-pid 替换，当前自写 Kalman/PID 可测可控，先保留。
- 本地全闭环版本，当前阶段先做分布式。

## 3. 开发阶段

### 阶段 A：冻结 MVP 闭环

目标：确认客户端、服务器、控制包完整跑通。

必须完成：

- `NullDetector` 跑通。
- Mac/Windows 客户端能发送帧。
- 服务器能返回控制包。
- 客户端能 dry-run 打印 dx/dy。
- 旧帧、过期帧、lost/stop 均能停。

验收命令：

```bash
python3 -m compileall -q yolo-server/server win-app/app mac-app/app tools
python3 tools/config_smoke_test.py
python3 tools/bytetrack_smoke_test.py
python3 tools/loopback_test.py --frames 6
```

### 阶段 B：接入真实 `yolo26s-pose.pt`

目标：从 synthetic head 切到真实 pose。

必须完成：

- `configs/server.yaml` 指向 `model/yolo26s-pose.pt`。
- `UltralyticsPoseDetector` 能解析 `result.boxes` 和 `result.keypoints.xy/conf`。
- `head_selector` 只输出头部目标点。
- `ControlPacket` 返回 `target_type=head`、`head_x`、`head_y`、`head_confidence`、`keypoint_valid`。

验收：

```text
画面有人时 mode=track
头部关键点置信度稳定
画面无人或低置信度时 mode=lost
PID 不再追 bbox center
```

### 阶段 C：稳定性和响应优化

目标：把系统变成可持续运行。

必须完成：

- 客户端拆分 metrics：grab、encode、capture_to_send。
- 服务端拆分 metrics：uplink、infer、track、control、server_total、end_to_end_server。
- P50/P95/P99 必须打印。
- ROI、JPEG quality、fps 可配置。
- `max_frame_age_ms` 默认 120 到 200ms。
- 控制量限幅和速率限制默认开启。

推荐初始参数：

```yaml
capture:
  fps: 60
  roi: null
encode:
  codec: jpeg
  jpeg_quality: 50
executor:
  max_dx: 20
  max_dy: 20
  max_rate_px_per_s: 4000
  watchdog_ms: 100
  max_control_age_ms: 120
```

### 阶段 D：TensorRT 部署

目标：降低 NVIDIA 服务器推理延迟和 P99 抖动。

执行顺序：

```text
PyTorch yolo26s-pose 正确
-> 固定 input_size
-> 导出 ONNX
-> 导出 TensorRT FP16 engine
-> 对比 PyTorch 输出 bbox/keypoints
-> 切换 server detector backend
```

验收：

```text
TensorRT 输出字段与 PyTorch 一致
head_x/head_y 偏差可接受
pose_infer_ms 明显下降
P95/P99 更稳定
失败时可一键回退 PyTorch
```

## 4. 推荐目录变化

```text
yolo-server/server/
  detector.py          # PyTorch detector + TensorRT detector backend
  tracker.py           # ByteTrack-style tracker
  estimator.py         # Kalman
  controller.py        # PID
  pipeline.py          # detector -> tracker -> kalman -> pid

mac-app/app/
  capture.py           # Quartz/ScreenCaptureKit
  transport.py         # TCP/UDP client
  executor.py          # dry_run/quartz

win-app/app/
  capture.py           # bettercam/dxcam/mss/PIL
  transport.py
  executor.py          # dry_run/sendinput
```

## 5. 最终上线标准

达到以下条件才算落地完成：

- Mac 或 Windows 客户端连续运行 30 分钟无崩溃。
- 服务器连续运行 30 分钟无崩溃。
- 无目标时不输出移动。
- 网络断开时 100ms 内停止。
- 控制量过期时不执行。
- `yolo26s-pose.pt` 真实模型可用。
- 头部关键点控制可用。
- 所有关键 metrics 有 P50/P95/P99。
- README 写明启动命令、配置文件、验收命令。

## 6. 本方案依据

- 用户提供的 ChatGPT 分享设计：`https://chatgpt.com/share/6a104f90-743c-83aa-9ade-5d8a545631fa`
- 当前仓库已有实现：`docs/architecture.md`、`docs/deployment.md`、`configs/*.yaml`、`yolo-server/server/*`、`mac-app/app/*`、`win-app/app/*`
