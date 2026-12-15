"""Desktop entry point. --check loads the real model without accessing the desktop."""

import multiprocessing
import sys


def main():
    multiprocessing.freeze_support()
    from app.gui import Window

    if sys.argv[1:] == ["--check"]:
        from app.local_pipeline import LocalPipelineTransport, load_local_pipeline
        from server.protocol import VideoPacket, now_ns

        window = Window()
        try:
            window.root.withdraw()
            window.root.update_idletasks()
            cfg = window.build()
            cfg.validate()
        finally:
            window.root.destroy()
        pipeline, _ = load_local_pipeline(
            cfg.local_server_config, model=cfg.model, device=cfg.device, precision=cfg.precision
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
        Window().root.mainloop()


if __name__ == "__main__":
    main()
