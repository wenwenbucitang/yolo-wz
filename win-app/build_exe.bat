@echo off
cd /d "%~dp0"

python -m pip install --upgrade pip pyinstaller pillow pyyaml mss
if errorlevel 1 goto fail

REM Optional fast capture backends. bettercam works on Python 3.11+ (preferred);
REM dxcam only has wheels up to 3.10. Install failures are fine: capture.py
REM falls through mss and finally PIL.ImageGrab.
python -m pip install bettercam
python -m pip install dxcam

if exist build rmdir /s /q build
if exist dist  rmdir /s /q dist

python -m PyInstaller --noconfirm yolo-aim.spec
if errorlevel 1 goto fail

echo.
echo [build] done. binary: dist\yolo-aim.exe
exit /b 0

:fail
echo.
echo [build] FAILED -- see messages above.
exit /b 1
