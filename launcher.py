"""Desktop entry point. --check loads the real model without accessing the desktop."""

import multiprocessing
import sys


def main():
    multiprocessing.freeze_support()
    if sys.argv[1:] == ["--motion"]:
        from app.motion_page import main as motion_main

        motion_main()
        return
    try:
        from app.gui import Window, preflight
    except ImportError as exc:
        raise SystemExit(f"无法加载 {exc.name}，请使用带 Tk 的 Python 3.12 并检查项目依赖。") from exc

    if sys.argv[1:] == ["--check"]:
        from app.local_pipeline import LocalPipelineTransport, load_local_pipeline
        from server.protocol import VideoPacket, now_ns

        window = Window(hidden=True)
        try:
            window.root.update_idletasks()
            if not window.motion_page.controls.profiles:
                raise RuntimeError("Missing or invalid configs/pubg_ar.json")
            cfg = window.build()
            preflight(cfg)
        finally:
            window.close()
        pipeline, _ = load_local_pipeline(
            cfg.local_server_config,
            model=cfg.model,
            device=cfg.device,
            precision=cfg.precision,
            tune=cfg.tune,
        )
        # Exercise the queue even on CPUs that miss the live output deadline.
        worker = LocalPipelineTransport(pipeline, max_frame_age_ms=10_000, metrics_interval_s=0)
        worker.start()
        try:
            now = now_ns()
            worker.send_video(
                VideoPacket(1, now, now, now, 640, 640, 0, 0, 640, 640, "bgra", bytes(640 * 640 * 4))
            )
            result = worker.get_control(10)
            if result is None or result.frame_id != 1:
                raise RuntimeError("No inference result during self-test")
        finally:
            worker.close()
        print("Desktop check OK")
    else:
        from app.gui import main as gui_main

        gui_main()


if __name__ == "__main__":
    try:
        main()
    except Exception:
        if getattr(sys, "frozen", False) and sys.argv[1:] == ["--check"]:
            # A windowed PyInstaller error dialog would block unattended verification.
            raise SystemExit(1) from None
        raise
