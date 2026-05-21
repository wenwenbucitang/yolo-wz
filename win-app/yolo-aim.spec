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


a = Analysis(
    ["launcher.py"],
    pathex=["."],
    binaries=[],
    datas=datas,
    hiddenimports=hidden,
    hookspath=[],
    runtime_hooks=[],
    excludes=[
        # Server-side / dev-only deps that aren't needed by the client GUI.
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
