"""Build on the target machine. Keep weights and configs inside the app bundle."""

import os
import subprocess
import sys
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]


def main():
    if sys.platform not in ("win32", "darwin"):
        raise SystemExit("Build on Windows x64 or macOS ARM64")
    dist = ROOT / "dist"
    dist.mkdir(exist_ok=True)
    # Keep the duplicate macOS onedir tree, spec and cache inside the temporary workspace.
    with TemporaryDirectory(dir=dist, prefix=".build-") as stage:
        work = Path(stage)
        build(work)
        name = "YoloWZ.app" if sys.platform == "darwin" else "YoloWZ"
        target, product = dist / name, work / "out" / name
        executable = "Contents/MacOS/YoloWZ" if sys.platform == "darwin" else "YoloWZ.exe"
        if not (product / executable).is_file():
            raise RuntimeError(f"Missing executable in {product}")
        # Verify the candidate away from the source tree before touching the previous build.
        subprocess.run([str(product / executable), "--check"], cwd=work, check=True, timeout=180)
        if target.exists():
            target.rename(work / "previous")
        try:
            product.rename(target)
        except OSError:
            if (work / "previous").exists():
                (work / "previous").rename(target)
            raise
        print(f"Built {target}")


def build(work):
    cmd = [
        sys.executable,
        "-m",
        "PyInstaller",
        "--name",
        "YoloWZ",
        "--onedir",
        "--windowed",
        "--specpath",
        str(work),
        "--workpath",
        str(work / "work"),
        "--distpath",
        str(work / "out"),
        "--collect-data",
        "ultralytics",
        "--collect-submodules",
        "ultralytics.models.yolo.pose",
        "--hidden-import",
        "PIL._tkinter_finder",
        "--collect-submodules",
        "mss",
        "--exclude-module",
        "PyQt5",
        "--exclude-module",
        "PySide6",
        "--exclude-module",
        "IPython",
    ]
    # TorchVision loads these with torch.ops.load_library, outside normal Python imports.
    spec = find_spec("torchvision")
    if not spec or not spec.origin:
        raise RuntimeError("torchvision is required for desktop builds. Check the locked environment.")
    torchvision = Path(spec.origin).parent
    for pattern in ("_C*.so", "_C*.pyd", "image*.so", "image*.pyd"):
        for extension in torchvision.glob(pattern):
            cmd += ["--add-binary", f"{extension}{os.pathsep}torchvision"]
    for filename in ("client.yaml", "server.yaml", "pubg_ar.json"):
        cmd += ["--add-data", f"{ROOT / 'configs' / filename}{os.pathsep}configs"]
    for size in "lms":
        model = ROOT / "model" / f"yolo26{size}-pose.pt"
        if model.is_file():
            cmd += ["--add-data", f"{model}{os.pathsep}model"]
    if sys.platform == "win32":
        dll = ROOT / "app/yolo_win_dxgi_capture.dll"
        if dll.is_file():
            cmd += ["--add-binary", f"{dll}{os.pathsep}app"]
    else:
        cmd += ["--osx-bundle-identifier", "local.yolowz.desktop"]
    env = dict(os.environ, PYINSTALLER_CONFIG_DIR=str(work / "cache"))
    subprocess.run([*cmd, str(ROOT / "launcher.py")], cwd=ROOT, env=env, check=True)


if __name__ == "__main__":
    main()
