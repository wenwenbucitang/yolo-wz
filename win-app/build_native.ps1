# Build the native DXGI Desktop Duplication capture backend
# (native/dxgi_capture -> yolo_win_dxgi_capture.dll) and stage the DLL next to
# the `app` package so app/dxgi_native.py can load it with ctypes.
#
# Run from win-app\ in a "Developer PowerShell for VS" (so cmake + MSVC are on
# PATH), or any shell where `cmake` and a Visual Studio toolchain are available:
#     .\build_native.ps1
#
# This is OPTIONAL. Without the DLL the client runs exactly as before: the
# native Tier-0 backend is only used when configs select capture.method:
# native_dxgi, and even then it falls back to bettercam -> mss -> PIL if the
# DLL is missing or fails to initialise.

$ErrorActionPreference = "Stop"
Set-Location -Path $PSScriptRoot

$src   = Join-Path $PSScriptRoot "native\dxgi_capture"
$build = Join-Path $src "build"

if (-not (Get-Command cmake -ErrorAction SilentlyContinue)) {
    Write-Host "[native] cmake not found on PATH; skipping native build." -ForegroundColor Yellow
    Write-Host "[native] the client will fall back to bettercam -> mss -> PIL."
    exit 0
}

Write-Host "[native] configuring (Release)..."
cmake -S $src -B $build -DCMAKE_BUILD_TYPE=Release
if ($LASTEXITCODE -ne 0) { Write-Host "[native] cmake configure FAILED" -ForegroundColor Red; exit 1 }

Write-Host "[native] building..."
cmake --build $build --config Release
if ($LASTEXITCODE -ne 0) { Write-Host "[native] cmake build FAILED" -ForegroundColor Red; exit 1 }

# Multi-config generators (Visual Studio) drop the DLL in build\Release\;
# single-config (Ninja) drops it in build\. Find whichever exists.
$dll = Get-ChildItem -Path $build -Recurse -Filter "yolo_win_dxgi_capture.dll" |
       Select-Object -First 1
if (-not $dll) {
    Write-Host "[native] build produced no DLL — check the toolchain." -ForegroundColor Red
    exit 1
}

$dest = Join-Path $PSScriptRoot "app\yolo_win_dxgi_capture.dll"
Copy-Item -LiteralPath $dll.FullName -Destination $dest -Force
Write-Host "[native] staged $($dll.FullName) -> $dest" -ForegroundColor Green
Write-Host "[native] done. Set capture.method: native_dxgi in configs/client_windows.yaml to use it."
