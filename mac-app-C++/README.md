# mac-app

Python keeps the existing Mac client pipeline: capture frames, encode JPEG,
send video, receive `dx/dy` control packets, validate freshness, and run the
watchdog. Mouse movement is delegated to the native C++ executor in
`C++_executor/`.

The native executor also contains the useful Aimmy-inspired movement shaping:
`movement_path` (`direct`, `linear`, `exponential`, `adaptive`) and optional
`ema_smoothing`. Defaults in `../configs/client_mac_C++.yaml` keep raw
server `dx/dy` behavior unchanged.

Build the executor before using `--execute` or `executor.type: cxx`:

```bash
cmake -S C++_executor -B C++_executor/build
cmake --build C++_executor/build
```

If CMake is unavailable, the same dylib can be built directly with Apple
Clang:

```bash
mkdir -p C++_executor/build
clang++ -std=c++17 -dynamiclib C++_executor/library.cpp -framework ApplicationServices -o C++_executor/build/libyolo_mac_cpp_executor.dylib
```

Run from this directory:

```bash
python3 -m app.main --config ../configs/client_mac_C++.yaml
python3 -m app.main --config ../configs/client_mac_C++.yaml --execute
```
