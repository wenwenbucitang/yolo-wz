# 构建与运行

以下命令在仓库根目录执行。Python 要求为 3.11–3.13，推荐带 Tk 的 64 位 Python 3.12。模型放在 `model/`，默认使用 `yolo26l-pose.pt`，也可选同目录的 M、S。用 `python -m tkinter` 可单独验证窗口环境。安装方法任选一种。

## 使用锁文件

已有 uv 的环境可从根目录安装。下列命令同时安装开发、打包和可选网络依赖，Bettercam 限 Windows。若现有环境使用自定义 CUDA 软件包，建议用下面的 pip 步骤保持对应的 PyTorch 版本。

```sh
uv sync --locked --python 3.12 --extra dev --extra build --extra dxgi --extra quic
uv run --no-sync python launcher.py --check
uv run --no-sync python launcher.py
```

## 使用 pip

### macOS Apple Silicon

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev,build,quic]"
python -c "import platform, torch; print(platform.machine(), torch.backends.mps.is_available())"
python launcher.py --check
python launcher.py
```

- 确认运行的是 arm64 解释器。在本机实测中自动选择了 MPS FP16。
- 点击「启动」才会检查录屏许可。在「系统设置 → 隐私与安全性 → 屏幕与系统音频录制」中允许实际启动程序，完全退出并重新打开。用终端启动与双击应用启动时需要分别核实权限。
- 只有授权移动指针时才要求「辅助功能」权限。若系统拦截全局按键，需要检查「输入监控」。先在观察模式确认区域和检测结果。Retina 上的区域以逻辑点计。
- 打包命令为 `python tools/build_desktop.py`。双击 `dist/YoloWZ.app` 或在终端运行 `dist/YoloWZ.app/Contents/MacOS/YoloWZ --check`。当前产物供本机使用，未做发行签名和公证。

### Windows x86-64

在 PowerShell 中运行。使用 NVIDIA 加速时，在安装项目之前，按目标驱动和解释器安装相互匹配的 CUDA 版 torch 与 torchvision。没有 CUDA 也可以执行下列步骤。

```powershell
py -3.12 -m venv .venv
$python = ".\.venv\Scripts\python.exe"
& $python -m pip install -e ".[dev,build,quic,dxgi]"
& $python -c "import platform, torch; print(platform.machine(), torch.cuda.is_available())"
& $python launcher.py --check
& $python launcher.py
```

- 默认 `dxgi` 优先使用 Bettercam。需要原生采集时，进入 x64 开发者 PowerShell，运行 `.\native\build.ps1` 后在窗口选择 `native_dxgi`。详见 [DXGI 构建与验证](../native/README.md)。主屏采集失败可以选 `mss`。
- 可选的 TensorRT 路径需在目标 GPU 环境中另行准备 TensorRT 和导出依赖，然后执行 `& $python tools/export_trt.py`。保持 `.engine` 和 `.pt` 同源、同名、同输入尺寸。更换模型或设备后应重新导出。引擎无法加载时会尝试原始权重，显式 FP32 可跳过引擎。尚未在 Windows 真机验证。
- 打包前如需 DLL，先完成原生构建。运行 `& $python tools/build_desktop.py`，再运行 `Start-Process .\dist\YoloWZ\YoloWZ.exe -ArgumentList '--check' -Wait -PassThru` 并检查退出码。分发整个 `dist\YoloWZ\` 目录，入口是其中的 `YoloWZ.exe`。

两种系统均在目标系统本机打包。构建脚本在临时目录完成打包，成功后替换同名产物并清理中间文件。产物包含两个 YAML、现有 L/M/S 权重、TorchVision 动态扩展和已生成的 Windows DLL。不会打包开发证书、私钥或 TensorRT 引擎。源码安装请保留仓库内模型目录。

## 命令行与配置

以下命令假定虚拟环境已激活。Windows 也可把 `python` 换成 `& $python`。

```sh
python -m app.main --config configs/client.yaml --mode local --platform auto --fps 60
python -m app.main --config configs/client.yaml --model model/yolo26s-pose.pt --device cpu --precision fp32 --conf 0.10
python -m app.main --help
```

CLI 选项优先于 YAML。命令行路径相对当前目录，YAML 内部路径相对配置文件目录。命令行同样默认仅观察。仅在确需本地指针输出时显式添加 `--execute`，可用 `--roi x y w h`、`--hotkey right_mouse`、`--speed-x 0.5`、`--speed-y 0.5` 限定会话。按 Esc 或 Ctrl+C 结束。窗口中使用「急停」也可结束会话。

### 可选远程观察

仅在允许发送所选区域画面时使用。以下示例默认在同一台机器上用两个终端测试，需安装 `quic` 依赖。若已有证书和密钥，请跳过生成步骤，避免覆盖。

```sh
python tools/generate_quic_cert.py
python -m server.main --config configs/server.yaml
```

```sh
python -m app.main --config configs/client.yaml --mode remote --quic-ca-file configs/certs/server.pem
```

窗口连接自签名服务前可将 `configs/client.yaml` 中的 `quic.ca_file` 设为 `certs/server.pem`。跨机部署需显式绑定服务端地址、匹配证书名称并将公钥证书交给客户端。私钥仅留在服务端。服务没有应用层用户鉴权，使用受控网络。UDP 和 TCP 模式传输明文，仅供可信网络调试。UDP 在同机测试时请选择不同的视频与控制端口，例如两端均指定 `--video-port 6006 --control-port 6007`。远程模式禁止真实鼠标输出。

## 验收和排错

```sh
python -m unittest discover -s tests
python tools/loopback_test.py --protocol all
ruff check .
ruff format --check .
```

原先分散的冒烟检查已并入单元测试。回环测试只使用本机模拟输入。测试全部协议需要安装 quic 可选依赖，若没有证书，先运行 `python tools/generate_quic_cert.py`。单独指定 `--protocol udp` 或 `--protocol tcp` 无需证书。真实模型与持续压力测试见[性能报告](performance.md)。

| 现象 | 检查步骤 |
| --- | --- |
| 没有模型或日志提示加载失败 | 核对权重文件名、YAML 相对路径、torch 与 torchvision 是否配套。程序不会自动切到外部服务器 |
| FPS 正常但一直等待新结果 | 检查 `infer`、`stale` 和 `overwritten`。CPU 上先换 S 模型，或启用合适的 GPU。确认采集区包含可见目标 |
| 鼠标没有移动 | 检查本次授权、系统权限和所选区域。启动、恢复或改 conf 后先松开再按住启用键。若指针在区域外程序不会将它拉入 |
| 真实设备验收 | 先做黑帧自检与限时观察，再核查缩放、换屏、权限撤回、休眠恢复、暂停和关闭。手动授权时只在可控桌面上验证松键停止、Esc、区域边界和两轴归零 |
