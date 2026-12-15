# In an x64 Developer PowerShell, run .\native\build.ps1 from the project root.
$ErrorActionPreference = "Stop"
$projectRoot = Split-Path -Parent $PSScriptRoot
$src = $PSScriptRoot
$build = Join-Path $src "build"

if (-not (Get-Command cmake -ErrorAction SilentlyContinue)) {
    throw "CMake 3.20 or newer is required to build native_dxgi."
}

cmake -S $src -B $build -DCMAKE_BUILD_TYPE=Release
if ($LASTEXITCODE -ne 0) { Write-Host "[native] cmake configure FAILED" -ForegroundColor Red; exit 1 }

Write-Host "[native] building..."
cmake --build $build --config Release
if ($LASTEXITCODE -ne 0) { Write-Host "[native] cmake build FAILED" -ForegroundColor Red; exit 1 }

$dll = Join-Path $build "Release\yolo_win_dxgi_capture.dll"
if (-not (Test-Path -LiteralPath $dll)) {
    $dll = Join-Path $build "yolo_win_dxgi_capture.dll"
}
$dest = Join-Path $projectRoot "app\yolo_win_dxgi_capture.dll"
Copy-Item -LiteralPath $dll -Destination $dest -Force
Write-Host "[native] Staged $dest. Choose native_dxgi in the desktop app."
