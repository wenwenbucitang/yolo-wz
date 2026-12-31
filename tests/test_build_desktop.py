"""Test staging without running PyInstaller, the desktop app or a real model."""

import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tools import build_desktop as desktop


class DesktopBuildTests(unittest.TestCase):
    def test_failed_self_check_preserves_previous_install(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder) / "项目 空格"
            existing = root / "dist/YoloWZ/YoloWZ.exe"
            existing.parent.mkdir(parents=True)
            existing.write_bytes(b"previous")

            def candidate(work):
                exe = work / "out/YoloWZ/YoloWZ.exe"
                exe.parent.mkdir(parents=True)
                exe.write_bytes(b"candidate")

            with (
                patch.object(desktop, "ROOT", root),
                patch.object(desktop.sys, "platform", "win32"),
                patch.object(desktop, "build", side_effect=candidate),
                patch.object(
                    desktop.subprocess, "run", side_effect=subprocess.CalledProcessError(1, "check")
                ) as run,
            ):
                with self.assertRaises(subprocess.CalledProcessError):
                    desktop.main()
                self.assertEqual(run.call_args.args[0][1:], ["--check"])
                self.assertNotEqual(Path(run.call_args.args[0][0]), existing)
                self.assertTrue(run.call_args.kwargs["check"])
                self.assertEqual(existing.read_bytes(), b"previous")
                run.side_effect = None
                desktop.main()
                self.assertEqual(existing.read_bytes(), b"candidate")
