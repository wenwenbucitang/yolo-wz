# Build the YOLO Aim Assist GUI as a single windowed .exe.
#
# Run from win-app\ in a PowerShell prompt:
#     .\build_exe.ps1
#
# If you get an execution-policy error, either:
#   - run once with:   powershell -ExecutionPolicy Bypass -File .\build_exe.ps1
#   - or for the user: Set-ExecutionPolicy -Scope CurrentUser RemoteSigned

$ErrorActionPreference = "Stop"
Set-Location -Path $PSScriptRoot

Write-Host "[build] installing build dependencies..."
python -m pip install --upgrade pip pyinstaller pillow pyyaml mss
if ($LASTEXITCODE -ne 0) {
    Write-Host "[build] FAILED at pip install" -ForegroundColor Red
    exit 1
}

# Optional DXGI backends. bettercam works on Python 3.11+ (preferred); dxcam
# only has wheels up to 3.10. If install fails, capture.py falls through mss
# and finally PIL.ImageGrab — so we keep going either way.
Write-Host "[build] trying optional bettercam..."
python -m pip install bettercam
Write-Host "[build] trying optional dxcam..."
python -m pip install dxcam

# Optional native DXGI capture backend. build_native.ps1 no-ops (exit 0) when
# cmake/MSVC aren't on PATH, so a missing toolchain never fails the exe build —
# the client just falls back to bettercam -> mss -> PIL at runtime.
Write-Host "[build] building optional native DXGI capture backend..."
& (Join-Path $PSScriptRoot "build_native.ps1")

Write-Host "[build] cleaning previous build/dist..."
if (Test-Path -LiteralPath "build") { Remove-Item -Recurse -Force "build" }
if (Test-Path -LiteralPath "dist")  { Remove-Item -Recurse -Force "dist" }

Write-Host "[build] running pyinstaller..."
python -m PyInstaller --noconfirm yolo-aim.spec
if ($LASTEXITCODE -ne 0) {
    Write-Host "[build] FAILED at pyinstaller" -ForegroundColor Red
    exit 1
}

Write-Host ""
Write-Host "[build] done. binary: dist\yolo-aim.exe" -ForegroundColor Green
