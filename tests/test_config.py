import subprocess
import sys
import unittest
from pathlib import Path

from app import main as client
from server import main as server

ROOT = Path(__file__).resolve().parents[1]
SERVER = ROOT / "configs/server.yaml"
CLIENT = ROOT / "configs/client.yaml"


class ConfigTests(unittest.TestCase):
    def test_server(self):
        cfg = server.build_effective_args(
            server.parse_args(
                ["--config", str(SERVER), "--video-port", "26000", "--metrics-interval-s", "0"]
            )
        )
        self.assertEqual((cfg.video_port, cfg.control_port, cfg.metrics_interval_s), (26000, 6006, 0))
        self.assertEqual(cfg.protocol, "quic")
        for path, suffix in [(cfg.quic_cert_file, "pem"), (cfg.quic_key_file, "key")]:
            self.assertEqual(Path(path), SERVER.parent / "certs" / f"server.{suffix}")
        self.assertEqual(cfg.tracker_type, "bytetrack")
        self.assertEqual(
            (cfg.track_high_thresh, cfg.track_low_thresh, cfg.new_track_thresh), (0.5, 0.1, 0.6)
        )
        self.assertEqual(Path(cfg.model_path), ROOT / "model/yolo26l-pose.pt")
        self.assertTrue(Path(cfg.model_path).is_file())
        alt = server.build_effective_args(server.parse_args(["--track-thresh", "0.42"]))
        self.assertEqual(alt.track_high_thresh, 0.42)

    def test_desktop(self):
        args = ["--config", str(CLIENT)]
        cfg = client.build_run_config(client.parse_args([*args, "--fps", "77", "--video-port", "26010"]))
        self.assertEqual((cfg.fps, cfg.video_port, cfg.control_port), (77, 26010, 6006))
        self.assertFalse(cfg.execute)
        self.assertEqual(cfg.hotkey, "right_mouse")
        self.assertTrue(cfg.local_enabled)
        self.assertEqual(Path(cfg.local_server_config), SERVER)
        self.assertFalse(
            client.build_run_config(client.parse_args([*args, "--mode", "remote"])).local_enabled
        )
        self.assertTrue(client.build_run_config(client.parse_args([])).local_enabled)

    def test_lazy_imports(self):
        subprocess.run(
            [
                sys.executable,
                "-c",
                "import app.main, sys; sys.exit(bool({'PIL','torch','ultralytics'} & sys.modules.keys()))",
            ],
            cwd=ROOT,
            check=True,
        )
