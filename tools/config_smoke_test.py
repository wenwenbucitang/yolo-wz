from __future__ import annotations

import importlib
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    server = _import_with_path(ROOT / "yolo-server", "server.main", "server")
    server_args = server.build_effective_args(
        server.parse_args(
            [
                "--config",
                str(ROOT / "configs/server.yaml"),
                "--video-port",
                "26000",
                "--metrics-interval-s",
                "0",
            ]
        )
    )
    _assert(server_args.video_port == 26000, "server CLI video-port should override YAML")
    _assert(server_args.protocol == "quic", "server YAML default protocol must be QUIC")
    # When QUIC is the default, cert/key paths from YAML must resolve to absolute
    # paths under the YAML file's directory regardless of where we ran from.
    _assert(
        server_args.quic_cert_file is not None
        and Path(server_args.quic_cert_file).is_absolute()
        and Path(server_args.quic_cert_file).name == "server.pem",
        f"quic.cert_file must resolve to an absolute server.pem path, got {server_args.quic_cert_file!r}",
    )
    _assert(
        server_args.quic_key_file is not None
        and Path(server_args.quic_key_file).is_absolute()
        and Path(server_args.quic_key_file).name == "server.key",
        f"quic.key_file must resolve to an absolute server.key path, got {server_args.quic_key_file!r}",
    )
    _assert(server_args.control_port == 6006, "server YAML/default control_port should load")
    _assert(server_args.metrics_interval_s == 0, "server CLI metrics interval should override YAML")
    _assert(server_args.tracker_type == "bytetrack", "server YAML should enable ByteTrack")
    _assert(server_args.track_high_thresh == 0.5, "server ByteTrack high threshold should load")
    _assert(server_args.track_low_thresh == 0.1, "server ByteTrack low threshold should load")
    _assert(server_args.new_track_thresh == 0.6, "server ByteTrack new-track threshold should load")

    # Pose weight must exist locally — purely a path-existence check, no
    # ultralytics import, no download, no inference.
    model_path_raw = server_args.model_path
    _assert(model_path_raw is not None, "server.yaml must define model.model_path")
    model_path = Path(model_path_raw)
    if not model_path.is_absolute():
        model_path = (ROOT / model_path).resolve()
    _assert(
        model_path.name == "yolo26s-pose.pt",
        f"model_path filename must be yolo26s-pose.pt, got {model_path.name!r}",
    )
    _assert(
        model_path.is_file(),
        f"pose weight not found at {model_path}",
    )

    win = _import_with_path(ROOT / "win-app", "app.main", "app")
    _assert("PIL" not in sys.modules, "win app.main import should not import PIL")
    win_cfg = win.build_run_config(
        win.parse_args(
            [
                "--config",
                str(ROOT / "configs/client_windows.yaml"),
                "--fps",
                "77",
                "--video-port",
                "26010",
            ]
        )
    )
    _assert(win_cfg.fps == 77, "windows CLI fps should override YAML")
    _assert(win_cfg.video_port == 26010, "windows CLI video-port should override YAML")
    _assert(win_cfg.control_port == 6006, "windows YAML/default control_port should load")
    _assert(win_cfg.execute is False, "windows default config must stay dry-run")
    _assert(win_cfg.hotkey == "right_mouse", "windows default hotkey should be right_mouse")

    # ── Local in-process mode wiring (configs/client_windows.yaml `local:`) ──
    _assert(win_cfg.local_enabled is True, "client YAML must default to local mode")
    _assert(
        win_cfg.local_server_config is not None
        and Path(win_cfg.local_server_config).is_absolute()
        and Path(win_cfg.local_server_config).name == "server.yaml",
        f"local.server_config must resolve to an absolute server.yaml path, "
        f"got {win_cfg.local_server_config!r}",
    )
    _assert(
        Path(win_cfg.local_server_config) == (ROOT / "configs/server.yaml").resolve(),
        "local.server_config should resolve relative to the client YAML dir",
    )
    win_remote = win.build_run_config(
        win.parse_args(
            [
                "--config",
                str(ROOT / "configs/client_windows.yaml"),
                "--mode",
                "remote",
            ]
        )
    )
    _assert(win_remote.local_enabled is False, "--mode remote must override local.enabled")
    win_default = win.build_run_config(win.parse_args([]))
    _assert(
        win_default.local_enabled is False,
        "without YAML, local mode must stay off (pure remote back-compat)",
    )

    print("config smoke ok")
    return 0


def _import_with_path(path: Path, module_name: str, clear_prefix: str):
    _clear_modules(clear_prefix)
    sys.path.insert(0, str(path))
    try:
        return importlib.import_module(module_name)
    finally:
        sys.path.remove(str(path))


def _clear_modules(prefix: str) -> None:
    for name in list(sys.modules):
        if name == prefix or name.startswith(prefix + "."):
            sys.modules.pop(name, None)


def _assert(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


if __name__ == "__main__":
    raise SystemExit(main())
