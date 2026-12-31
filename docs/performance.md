# 性能与准确性验收

**同一台 Mac、同一份 YOLO26L-Pose 权重，离线图像回放到决策的平均耗时从 181.26 ms 降至 12.83 ms，约 14.13 倍。** 首轮重构后强制使用 CPU 仍需 178.77 ms。主要收益来自自动选择 MPS 与 FP16。没有测得 100 倍整体提升，当前数据也无法代表真实屏幕变化到鼠标移动的延迟。

## 测量范围

- 修改项目代码前以原始版本 `101c8f166e4840c174af5c33ead2c22756f35497` 建立基线，原默认权重是 S，另测工作区已有的 L。机器为 Apple M5 Pro、48 GiB，macOS 26.7.3 arm64，Python 3.12.10，torch 2.15.0，torchvision 0.29.2，Ultralytics 8.4.231。实测进程中 torch CPU 线程设置为 1。
- 使用 [COCO8-Pose 验证集](https://raw.githubusercontent.com/ultralytics/ultralytics/main/ultralytics/cfg/datasets/coco8-pose.yaml) 的 4 张图。预先等比例缩放到 640 × 640，居中补灰色 114。按文件名顺序循环，12 帧预热后计时 160 帧。检测置信度 0.10，保留相同的 ByteTrack、滤波和控制流程。为比较 .pt 权重，不使用 TensorRT。
- [对照脚本](../tools/benchmark.py) 用内存中的 BGRA 数据替代 MSS 系统抓屏，每次只提交一帧。计时从采集适配器取数据前开始，经图像转换、真实模型、跟踪、位置更新和线程交接，到控制判断完成为止。执行器为空操作。推理通道在此测试中最多等待帧龄 10 秒，决策仍按 120 ms 判断，结果包括因超时而拒绝的帧。
- `detect_ms` 含解码、预处理、模型预测、后处理和提取关键点。单独的 GPU 内核执行时间没有测量。回放 FPS 为完成帧数除以墙钟时间。真实桌面帧率在 JSON 中记为 `null`。
- 所有时延单位为 ms。报告的是单次测量，未做多轮置信区间分析。点击每行名称可查看原始 JSON。

## 顺序回放

| 版本与设备 | 平均 | P50 | P95 | P99 | 检测平均 | 回放 FPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [旧 L · CPU](benchmarks/yolo-before-l.json) | 181.26 | 179.03 | 198.27 | 201.46 | 180.52 | 5.52 |
| [新 L · CPU FP32](benchmarks/yolo-after-l-cpu.json) | 178.77 | 175.44 | 193.38 | 197.17 | 178.59 | 5.59 |
| [新 L · MPS FP32](benchmarks/yolo-after-l-fp32.json) | 24.17 | 23.94 | 24.67 | 32.05 | 24.03 | 41.37 |
| [首轮 L · MPS FP16](benchmarks/yolo-after-l.json) | 13.66 | 13.38 | 14.91 | 22.09 | 13.53 | 73.18 |
| [本轮 L · MPS FP16](benchmarks/final-l.json) | 12.83 | 12.58 | 12.95 | 19.52 | 12.74 | 77.93 |
| [新 M · MPS FP16](benchmarks/yolo-after-m.json) | 10.87 | 10.64 | 11.34 | 18.46 | 10.76 | 91.98 |
| [旧默认 S · CPU](benchmarks/yolo-before-s.json) | 70.06 | 68.09 | 82.56 | 87.22 | 69.36 | 14.27 |
| [新 S · MPS FP16](benchmarks/yolo-after-s.json) | 6.69 | 6.43 | 7.04 | 15.59 | 6.59 | 149.42 |

由旧默认 S 切到本轮默认 L 的回放耗时比约 5.46 倍，模型和设备均有变化。同 L 限定 CPU 的两次均值只相差约 1.4%，不排除运行波动。BGRA 封包均值从 0.5069 ms 降至 0.0029 ms，部分颜色转换移至消费端，已计入检测耗时。封包时间的变化只能解释该环节。

## 模型前向推理

为分离 AI 推理成本，从上述 Git 版本导出原始源代码，以同一份脚本分别重跑原版和新版。每种配置预热 12 帧、测量 160 帧。记录 Ultralytics 预测器的三个方法，在 GPU 阶段前后加入同步屏障，检查实际输入精度并验证每阶段恰好调用 160 次。该轮包含额外同步开销，独立于上方的吞吐对照。

| 模式 | 预处理均值 | 前向均值 | 前向 P95 | 前向 P99 | 后处理均值 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [旧 L · CPU FP32](benchmarks/stages-before-l.json) | 0.46 | 169.95 | 189.94 | 196.71 | 0.34 |
| [新 L · MPS FP16](benchmarks/stages-after-l.json) | 0.53 | 11.48 | 11.65 | 19.23 | 1.08 |

以旧 L 平均时延为基准，100 倍目标要求整条回放链路在 1.81 ms 内完成。仅首轮 MPS 前向计算就需要 11.48 ms，仍是最大耗时项。MPS 上预处理和后处理的均值有所增加，后处理需要 1.08 ms。三项不包含采集适配器封包、预测器外部调度、框和关键点转成项目数据结构、跟踪与控制，不能直接相加作为全程时间。

## 资源占用

| 配置 | 进程 CPU % | 整机 GPU %（样本数） | 进程 RSS，首 / 峰 / 末，MiB |
| --- | ---: | ---: | ---: |
| 旧 L CPU | 260.65 | 18.84（55） | 903.5 / 940.8 / 931.5 |
| 新 L CPU FP32 | 264.23 | 17.87（54） | 911.0 / 942.0 / 942.0 |
| 新 L MPS FP32 | 38.58 | 92.00（8） | 834.7 / 836.4 / 836.4 |
| 首轮 L MPS FP16 | 69.03 | 75.60（5） | 839.3 / 846.6 / 846.6 |
| 本轮 L MPS FP16 | 65.93 | 75.25（4） | 832.8 / 833.1 / 833.1 |
| 新 M MPS FP16 | 62.80 | 79.25（4） | 799.3 / 801.2 / 801.2 |
| 旧 S CPU | 260.87 | 16.32（22） | 664.1 / 689.1 / 689.1 |
| 新 S MPS FP16 | 91.56 | 68.67（3） | 685.4 / 685.8 / 685.8 |

进程 CPU 时间除以墙钟时间，100% 对应一个逻辑核。GPU 为 macOS 的 ioreg 设备利用率，每约 0.5 秒采样，包含其他应用，短测试样本很少。GPU 加速将计算转移到 GPU，不能据此推算进程独占 GPU 利用率或能耗。RSS 每 10 帧取一次，峰值为采样最大值，未拆分统一内存中的 GPU 分配。

## 检测质量

每张验证图只计一次，共 14 个人体标注。预测按置信度降序，与同图中未匹配的最高 IoU 标注一对一配对，要求 IoU ≥ 0.50。只对匹配框中可标注的关键点（可见性标记大于 0）计分，误差容限为标注框长边的 10%。

| 权重与模式 | 真阳性 / 预测数 | 真阳性 / 标注数 | 容限内关键点 / 已匹配标注关键点 |
| --- | ---: | ---: | ---: |
| L，旧 CPU、新 CPU、新 MPS 两种精度 | 12/14 | 12/14 | 101/107 |
| M，新 MPS FP16 | 12/15 | 12/14 | 95/107 |
| S，旧 CPU、新 MPS FP16 | 13/18 | 13/14 | 95/113 |

L 在该样本上的精确率与召回率均为 85.71%，匹配框内关键点命中率为 94.39%。新旧计数一致。S 多找回一个标注，同时增加了误检。仅凭 4 张图或模型参数量无法确定真实场景表现，仍需要更大的独立标注集、姿态 mAP、遮挡和连续跟踪的 ID 切换评估。

## 持续输入与过载

[多线程脚本](../tools/stream_check.py) 通过实际的采集节拍、单槽通道、推理和观察线程运行。输入为内存回放，使用默认 L 自动后端和实际时效限制。从采集适配器时间戳计至决策线程处理完成。决策包括有效跟踪、丢失和停止。延迟统计只包含产生决策的帧。

| 回放场景 | 输入 / 决策帧 | 输入 / 决策 FPS | 平均 | P95 | P99 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [本轮 60 FPS · 15 秒](benchmarks/final-60.json) | 900 / 898 | 59.99 / 59.85 | 14.54 | 20.94 | 25.18 |
| [首轮 60 FPS · 15 秒](benchmarks/paced-60.json) | 900 / 900 | 59.98 / 59.98 | 14.06 | 14.81 | 15.03 |
| [首轮 120 FPS · 15 秒](benchmarks/paced-120.json) | 1,796 / 1,133 | 119.70 / 75.51 | 17.59 | 21.34 | 21.96 |
| [首轮 60 FPS · 180 秒](benchmarks/paced-soak.json) | 10,798 / 10,798 | 59.98 / 59.98 | 14.39 | 18.46 | 22.96 |

- 本轮 15 秒回放比首轮少 2 条决策，P99 从 15.03 ms 增至 25.18 ms。顺序回放均值改善未在这轮持续输入中复现。单次测量不足以区分系统波动与代码影响。
- 首轮 120 FPS 输入超过处理能力，663 帧未形成决策，差额可能包括被覆盖的待处理帧和终止时未完成的帧。测试检查了结果序号严格递增。该设备建议先用 60 FPS。180 秒测试的 P99 已超过单帧 16.67 ms 预算，仍有尾延迟。
- 首轮 180 秒回放记录进程 CPU 59.37%，整机 GPU 77.67%（338 次采样），RSS 按约 1 Hz 采样，首 / 峰 / 末为 848.1 / 859.2 / 859.2 MiB。
- [首轮顺序压力测试](benchmarks/soak-l.json) 连续完成 24,000 帧，历时 321.618 秒，平均 13.40 ms，P95 14.09 ms，P99 22.40 ms，74.62 FPS。RSS 从 849.4 增至 869.6 MiB。测试工具也保留计时样本，两轮测试都不足以判断是否存在慢性泄漏或数小时后的热降频。

## 跨平台观察自检

在仓库根目录使用已安装开发依赖的环境。以下命令重复提交一张 640 × 640 合成黑帧，不读桌面，不需要数据集，不启用输出。测试限时从第一帧开始，不含模型预热。

```sh
python tools/stream_check.py --black --model l --fps 15 --seconds 3 --device auto --precision auto --output smoke.json
python tools/stream_check.py --black --model l --fps 15 --seconds 3 --device cpu --precision fp32 --output smoke-cpu.json
```

[本轮 macOS 冒烟记录](benchmarks/observation-smoke-black.json) 使用 L 权重、MPS FP16，3.010 秒内输入 45 帧，产生 45 条决策。黑帧没有人体，丢失也计入决策。这一轮只验证软件链路和报告生成，不能用于判断检测质量、长时间稳定性或与上文顺序回放的速度差。

- 报告记录结束时使用的设备、精度、对应权重 SHA-256、版本、输入与决策数。发生降级时查阅运行日志，混用后端的一轮不要当作单一设备结果比较。
- `input_to_decision_ms` 对本次所有产生决策的帧做均值与线性插值分位数统计。零决策时该字段为 `null`，保存报告后以非零状态退出。窗口诊断另用最近最多 512 个有效时延样本。
- `frames_without_decision` 是输入数减决策数。`drops` 分列输入覆盖、结果覆盖、推理前后超时和失效。停止时仍可能有未处理的帧，不能把差额全部解释为超时。
- 跨机比较时固定输入、权重哈希、FPS、时效、设备和精度，重复运行并分别保存报告。本轮没有 Windows 实机数据。

## 复现

安装 `dev` 依赖，下载 [COCO8-Pose 测试集](https://github.com/ultralytics/assets/releases/download/v0.0.0/coco8-pose.zip)，解压到 `.venv/coco8-pose/`，或用 `--dataset` 指向包含 `images/val` 与 `labels/val` 的目录。输入文件 SHA-256 如下。

```text
468e06839e06eaf317594386967d238af4bdfde670e33d9a2a287412b6a37de5  coco8-pose.zip
ad33da8a29ea5772318c4c980844e47b56792d2b63815ad4e8e09c078c7d1abf  model/yolo26l-pose.pt
```

```sh
python tools/benchmark.py --model l --frames 160 --output result-l.json
python tools/benchmark.py --model l --frames 160 --profile-stages --output stages.json
python tools/benchmark.py --model l --device cpu --precision fp32 --frames 160 --output cpu-l.json
python tools/benchmark.py --model l --device mps --precision fp32 --frames 160 --output mps32-l.json
python tools/benchmark.py --model l --frames 24000 --output soak.json
python tools/stream_check.py --fps 60 --seconds 180 --output paced.json
python tools/stream_check.py --fps 120 --seconds 15 --output overload.json
```

还原旧版时，在独立的原始源码目录使用同一解释器、同一份 `model/yolo26l-pose.pt` 和数据集。把当前的 `tools/benchmark.py` 放在旧版根目录外，从旧版根目录调用其绝对路径，显式传入 `--dataset` 与 `--output`。脚本会识别旧目录布局。旧版按其原有逻辑选择设备，以报告中的 `device` 字段为准。

### 尚待实机验证

本机录屏预检未通过，未读取桌面、未发送指针事件。授权后可在获准的区域做只观察测试，不录制也不联网。此命令需要图形桌面，无需测试集。

```sh
python tools/stream_check.py --screen --fps 60 --seconds 30 --output screen.json
```

屏幕模式可测采集和软件决策延迟，不能测真实画面变化到系统指针响应的物理延迟。还需对 Windows x64 的构建、DXGI、CUDA、TensorRT、系统输入及 macOS Retina 坐标做真机验收，并用代表性视频进行多小时测试。
