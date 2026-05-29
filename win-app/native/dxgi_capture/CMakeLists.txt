cmake_minimum_required(VERSION 3.20)
project(yolo_win_dxgi_capture LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Static-link the MSVC runtime (/MT) so the DLL carries vcruntime/msvcp itself.
# Without this the DLL depends on the VC++ redist; on a target box that lacks it
# ctypes.CDLL throws and the client silently falls back to bettercam — the build
# "succeeds" but native never engages. CMP0091 (NEW since CMake 3.15) makes this
# the supported knob. Requires CMake >= 3.20 (set above).
set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")

add_library(yolo_win_dxgi_capture SHARED dxgi_capture.cpp)
set_target_properties(yolo_win_dxgi_capture PROPERTIES
    OUTPUT_NAME "yolo_win_dxgi_capture"
)

# Desktop Duplication lives in dxgi.dll / d3d11.dll; the WRL ComPtr header is
# header-only and ships with the Windows SDK.
target_link_libraries(yolo_win_dxgi_capture PRIVATE d3d11 dxgi)

# Match the win-app shipping target.
if (MSVC)
    target_compile_options(yolo_win_dxgi_capture PRIVATE /O2 /W4 /permissive-)
endif()
