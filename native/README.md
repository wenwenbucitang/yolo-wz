# Windows 原生采集

在仓库根目录用 Visual Studio x64 开发者 PowerShell 运行 `.\native\build.ps1`。需要 CMake 3.20 及以上、支持 C++17 的 MSVC 和 Windows SDK。脚本会把 Release DLL 复制到 `app\yolo_win_dxgi_capture.dll`。旧版 DLL 缺少 `dxgi_capture_grab_into`，升级后需重新编译。

在桌面窗口选择 `native_dxgi`，或运行以下命令。

```powershell
.\.venv\Scripts\python.exe -m app.main --config configs/client.yaml --capture-method native_dxgi
```

确认日志出现 `[capture] native DXGI`。默认输出初始化失败会改用 Bettercam、MSS 或 Pillow。显式指定非零输出时必须填写该屏虚拟桌面坐标内的完整 ROI，失败则停止。输出序号按 DXGI 适配器与输出枚举顺序排列。此实现只支持未旋转的单屏区域。

## 缓冲区约定

- 每个句柄只能由创建它的采集线程使用，通过 `dxgi_capture_destroy` 释放。
- Python 为每帧分配独立的连续目标缓冲区。宽高各为 1–8192，容量至少为 `width * height * 4` 字节。内存视图持有 NumPy 分配的底层内存。
- C++ 复用 D3D11 设备、桌面复制对象和固定大小的 staging 纹理。按 RowPitch 选择整块或逐行拷贝，输出自上而下、无行填充的 BGRA。返回后 DLL 不保留目标指针。
- 返回 0 表示新帧，2 表示暂无新数据，-1 表示错误。超时时不得读取目标或给旧帧换时间戳。设备丢失时释放相关资源，下一轮尝试重建。

[Python 测试](../tests/test_native_capture.py) 模拟 ABI、检查前后帧内存独立性和降级策略。Windows 真机仍需验证编译、颜色、混合 DPI、暂停恢复和显示器热插拔。
