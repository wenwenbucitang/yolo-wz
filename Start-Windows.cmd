@echo off
setlocal
cd /d "%~dp0"
set "PYTHONUTF8=1"
set "YOLO_OFFLINE=true"
set "YOLO_AUTOINSTALL=false"
set "PY=.venv\Scripts\python.exe"
if not exist "%PY%" (
    py -3.12 -m venv .venv
    if errorlevel 1 goto :failed
)
if not exist ".venv\yolowz-installed" (
    "%PY%" -c "import struct, tkinter, sys; assert struct.calcsize('P') == 8 and sys.version_info[:2] == (3, 12)"
    if errorlevel 1 goto :failed
    "%PY%" -m pip install -e ".[dxgi]"
    if errorlevel 1 goto :failed
    "%PY%" launcher.py --check
    if errorlevel 1 goto :failed
    echo ready>".venv\yolowz-installed"
)
"%PY%" launcher.py
if errorlevel 1 goto :failed
exit /b 0
:failed
echo Please check Python 3.12 x64 with Tk, the network connection and the error above.
pause
exit /b 1
