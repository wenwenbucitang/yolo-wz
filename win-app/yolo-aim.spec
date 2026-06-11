# PyInstaller spec for the Windows aim-assist GUI build.
#
# Build with:
#   pyinstaller --noconfirm yolo-aim.spec
#
# Or just use build_exe.bat which wraps this with sensible defaults.
#
# The resulting binary lives at  dist/yolo-aim.exe  — single-file, windowed
# (no console). To debug the frozen binary, flip `console=True` below.

# -*- mode: python ; coding: utf-8 -*-

from PyInstaller.utils.hooks import collect_submodules, collect_data_files

block_cipher = None


def _safe_collect(name):
    try:
        return collect_submodules(name), collect_data_files(name)
    except Exception as exc:
        print(f"[spec] skipping {name} ({exc})")
        return [], []


# dxcam pulls in comtypes / DXGI internals via dynamic imports — collect them
# explicitly so the frozen exe finds them at runtime. dxcam ships only x86_64
# wheels for older Pythons, so on ARM64 / 3.13 it may simply not be installed;
# the GUI falls back to PIL.ImageGrab in that case.
hidden = ["PIL._tkinter_finder"]
datas = []
for _name in ("bettercam", "dxcam", "comtypes", "mss"):
    _h, _d = _safe_collect(_name)
    hidden += _h
    datas += _d


# Bundle the native DXGI capture DLL when it has been built (build_native.ps1
# stages it at app\yolo_win_dxgi_capture.dll). Without it the frozen exe simply
# falls back to bettercam -> mss -> PIL — so the build never hard-fails on its
# absence, but if it IS present the packaged exe must carry it or capture.method
# native_dxgi would silently degrade to bettercam at runtime.
import os as _os
binaries = []
_dll = _os.path.join("app", "yolo_win_dxgi_capture.dll")
if _os.path.isfile(_dll):
    binaries.append((_dll, "."))
    print(f"[spec] bundling native capture DLL: {_dll}")
else:
    print(f"[spec] native capture DLL not found ({_dll}); exe will use bettercam fallback")


a = Analysis(
    ["launcher.py"],
    pathex=["."],
    binaries=binaries,
    datas=datas,
    hiddenimports=hidden,
    hookspath=[],
    runtime_hooks=[],
    excludes=[
        # Inference-stack deps deliberately kept OUT of the frozen exe:
        # bundling torch/ultralytics balloons the single file into the GB
        # range. Consequence: the packaged exe always runs in REMOTE mode --
        # local.enabled simply fails its in-process init and falls back with
        # a clear log line. For local (in-process) inference run from source
        # (`py -m app.gui` in the monorepo with requirements-local.txt).
        "ultralytics", "torch", "torchvision", "cv2",
        "matplotlib", "scipy", "pandas",
        "PyQt5", "PyQt6", "PySide2", "PySide6",
    ],
    cipher=block_cipher,
)

pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.zipfiles,
    a.datas,
    [],
    name="yolo-aim",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    upx_exclude=[],
    runtime_tmpdir=None,
    console=False,
    disable_windowed_traceback=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)
