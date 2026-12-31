"""Exercise the real threaded engine with paced replay or explicitly selected desktop input."""

import argparse
import hashlib
import json
import platform
import sys
import threading
import time
from array import array
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import psutil

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app import main as engine
from app.capture import Roi, ScreenCapture
from app.session import Session
from tools.benchmark import frames, gpu_sample, stats, torch, ultralytics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fps", type=float, default=60)
    parser.add_argument("--model", choices=list("sml"), default="l")
    parser.add_argument("--seconds", type=float, default=15)
    parser.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"))
    parser.add_argument("--precision", choices=("auto", "fp32", "fp16"))
    source = parser.add_mutually_exclusive_group()
    source.add_argument(
        "--black", action="store_true", help="Use a synthetic 640 x 640 black frame, no dataset"
    )
    source.add_argument(
        "--screen",
        action="store_true",
        help="Use actual local screen input, without output or recording",
    )
    parser.add_argument("--dataset", type=Path, default=Path(".venv/coco8-pose"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if not 0 < args.seconds <= 3600:
        parser.error("seconds must be in (0,3600]")
    if args.black:
        data = [(bytes(640 * 640 * 4), [])]
    else:
        data = None if args.screen else frames(args.dataset)
    cfg = engine.build_run_config(
        engine.parse_args(
            [
                "--mode",
                "local",
                "--config",
                "configs/client.yaml",
                "--fps",
                str(args.fps),
                "--model",
                f"model/yolo26{args.model}-pose.pt",
            ]
        )
    )
    cfg.device, cfg.precision = args.device, args.precision
    session = Session(cfg.settings())
    elapsed = started = 0
    ages = array("d")
    previous_id = 0
    cpu_start = cpu_end = 0
    proc = psutil.Process()
    rss, gpu = [], []
    done = threading.Event()
    sample = threading.Thread(target=gpu_sample, args=(done, gpu), daemon=True)
    total = 0

    class Source(ScreenCapture):
        def prepare(self):
            if data is None:
                super().prepare()
            else:
                self.roi = Roi(0, 0, 640, 640)
                self._mss = SimpleNamespace(
                    grab=lambda _: SimpleNamespace(
                        raw=data[self.frame_id % len(data)][0], size=(640, 640)
                    )
                )

        def capture(self):
            nonlocal elapsed, started, total, cpu_start, cpu_end
            now = time.perf_counter()
            if not started:
                sample.start()
                cpu_start = time.process_time()
                started = now
            elapsed = now - started
            if elapsed >= len(rss):
                rss.append(round(proc.memory_info().rss / 2**20, 1))
            if elapsed >= args.seconds:
                cpu_end = time.process_time()
                session.cancel()
                return None
            packet = super().capture() if data is None else self._capture_mss()
            if packet:
                total += 1
            return packet

    class Decisions(engine.ControlLoop):
        def record_decision(self, control, end):
            nonlocal previous_id
            if control.frame_id <= previous_id:
                raise RuntimeError("Reordered output")
            previous_id = control.frame_id
            super().record_decision(control, end)
            ages.append((end - control.timestamp_capture_ns) / 1e6)

    try:
        with (
            patch.object(engine, "ScreenCapture", Source),
            patch.object(engine, "ControlLoop", Decisions),
        ):
            engine.run(cfg, session=session)
    finally:
        done.set()
        if sample.ident:
            sample.join(3)
    diagnostics = session.diagnostics.snapshot()
    device, precision = session.backend or (None, None)
    weights = Path(cfg.model)
    if precision == "engine":
        weights = weights.with_suffix(".engine")
    with weights.open("rb") as file:
        digest = hashlib.file_digest(file, "sha256").hexdigest()
    report = dict(
        source="screen" if args.screen else ("synthetic_black" if args.black else "paced_replay"),
        source_images=len(data) if data is not None else None,
        platform=platform.platform(),
        machine=platform.machine(),
        python=platform.python_version(),
        torch=torch.__version__,
        ultralytics=ultralytics.__version__,
        device=device,
        precision=precision,
        degraded=session.degraded,
        weights_sha256=digest,
        client_max_age_ms=cfg.max_control_age_ms,
        model=args.model,
        fps_limit=cfg.fps,
        seconds=round(elapsed, 3),
        frames=total,
        decisions=len(ages),
        input_fps=round(total / elapsed, 2),
        decision_fps=round(len(ages) / elapsed, 2),
        frames_without_decision=total - len(ages),
        drops={
            k: diagnostics[k]
            for k in (
                "input_overwrites",
                "result_overwrites",
                "stale_before",
                "stale_after",
                "invalidated",
            )
        },
        input_to_decision_ms=stats(ages) if ages else None,
        cpu_pct=round(100 * (cpu_end - cpu_start) / elapsed, 2),
        gpu_system_pct=round(sum(gpu) / len(gpu), 2) if gpu else None,
        gpu_samples=len(gpu),
        rss_mib=[rss[0], max(rss), rss[-1]],
    )
    print(json.dumps(report))
    if args.output:
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if not ages:
        raise SystemExit("No decisions within the configured deadline")


if __name__ == "__main__":
    main()
