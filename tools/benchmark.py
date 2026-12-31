"""Deterministic BGRA replay through the local transport. No desktop access or input events."""

import argparse
import json
import os
import platform
import re
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

ROOT = Path.cwd()
# Run the identical harness in a checkout of the old layout as well.
sys.path[:0] = (
    [str(ROOT)] if (ROOT / "app").is_dir() else [str(ROOT / "win-app"), str(ROOT / "yolo-server")]
)
os.environ.setdefault("YOLO_OFFLINE", "true")
os.environ.setdefault("YOLO_AUTOINSTALL", "false")
import cv2
import numpy as np
import psutil
import torch
import ultralytics

if (ROOT / "app").is_dir():
    from app.capture import Roi, ScreenCapture
else:
    from app.capture import Roi
    from app.capture import WindowsCapture as ScreenCapture
from app.local_pipeline import LocalPipelineTransport
from app.main import CLIENT_METRICS, ControlLoop
from server.common import MetricsRegistry
from server.main import build_pipeline, effective_args_from_config
from server.protocol import now_ns


def stats(data):
    return {
        key: round(float(x), 4)
        for key, x in zip(
            ("mean", "p50", "p95", "p99"), [np.mean(data), *np.percentile(data, [50, 95, 99])]
        )
    }


def frames(dataset):
    out = []
    for path in sorted((dataset / "images/val").glob("*.jpg")):
        # Read with Python to preserve Windows paths outside the active system code page.
        src = cv2.imdecode(np.frombuffer(path.read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR)
        if src is None:
            raise ValueError(f"Could not decode validation image {path.name}")
        h, w = src.shape[:2]
        s = 640 / max(w, h)
        nw, nh = round(w * s), round(h * s)
        x, y = (640 - nw) // 2, (640 - nh) // 2
        picture = np.full((640, 640, 3), 114, dtype=np.uint8)
        picture[y : y + nh, x : x + nw] = cv2.resize(src, (nw, nh))
        buf = cv2.cvtColor(picture, cv2.COLOR_BGR2BGRA).tobytes()
        labels = []
        for line in (
            (dataset / "labels/val" / path.with_suffix(".txt").name)
            .read_text(encoding="utf-8")
            .splitlines()
        ):
            _, cx, cy, bw, bh, *kpts = map(float, line.split())
            box = np.array([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2]) * [nw, nh, nw, nh] + [
                x,
                y,
                x,
                y,
            ]
            points = np.array(kpts).reshape(-1, 3) * [nw, nh, 1] + [x, y, 0]
            labels.append((box, points))
        out.append((buf, labels))
    if not out:
        raise ValueError("Expected COCO8-pose images/val and labels/val")
    return out


def score(pairs):
    tp = n = m = correct = total = 0
    for preds, labels in pairs:
        unused = set(range(len(labels)))
        m += len(labels)
        n += len(preds)
        for p in sorted(preds, key=lambda p: -p.confidence):

            def iou(i):
                b = labels[i][0]
                a = np.array(p.bbox_xyxy)
                inter = np.maximum(0, np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2])).prod()
                return inter / ((a[2:] - a[:2]).prod() + (b[2:] - b[:2]).prod() - inter)

            if not unused:
                break
            i = max(unused, key=iou)
            if iou(i) < 0.5:
                continue
            unused.remove(i)
            tp += 1
            b, pts = labels[i]
            dist = np.linalg.norm(np.asarray(p.keypoints_xy) - pts[:, :2], axis=1)
            visible = pts[:, 2] > 0
            correct += int(np.sum(visible & (dist <= 0.1 * max(b[2:] - b[:2]))))
            total += int(visible.sum())
    return dict(tp=tp, gt=m, pred=n, correct_keypoints=correct, matched_labeled_keypoints=total)


class Timing:
    def __init__(self, detector):
        self.detector = detector

    def detect(self, p):
        start = time.perf_counter_ns()
        self.last = self.detector.detect(p)
        self.elapsed = (time.perf_counter_ns() - start) / 1e6
        return self.last


def profile_stages(detector):
    """Opt-in barriers for stage timing. Keep them out of the throughput measurements."""
    primary = getattr(detector, "_primary", detector)
    predictor = primary.model.predictor
    sync = {"mps": torch.mps.synchronize, "cuda": torch.cuda.synchronize}.get(predictor.device.type)
    stages = {}

    def measured(function, samples):
        def timed(*args, **kwargs):
            if sync:
                sync()
            start = time.perf_counter_ns()
            result = function(*args, **kwargs)
            if sync:
                sync()
            samples.append((time.perf_counter_ns() - start) / 1e6)
            return result

        return timed

    for name in ("preprocess", "inference", "postprocess"):
        stages[name] = []
        setattr(predictor, name, measured(getattr(predictor, name), stages[name]))
    return stages


def gpu_sample(done, values):
    while not done.is_set():
        if sys.platform == "darwin":
            cmd = ["ioreg", "-r", "-c", "AGXAccelerator", "-l"]
            pattern = rb'"Device Utilization %"=(\d+)'
        elif torch.cuda.is_available():
            cmd = ["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"]
            pattern = rb"(\d+)"
        else:
            return
        try:
            match = re.search(
                pattern, subprocess.check_output(cmd, timeout=2, stderr=subprocess.DEVNULL)
            )
        except (OSError, subprocess.SubprocessError):
            return
        if not match:
            return
        values.append(int(match[1]))
        done.wait(0.5)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=list("sml"), default="l")
    parser.add_argument("--precision", default="auto")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--frames", type=int, default=160)
    parser.add_argument("--profile-stages", action="store_true", help="synchronize each predictor stage")
    parser.add_argument("--dataset", type=Path, default=Path(".venv/coco8-pose"))
    parser.add_argument("--output", type=Path, required=True)
    opts = parser.parse_args()
    data = frames(opts.dataset)
    if opts.frames < len(data):
        parser.error("need at least one complete pass over the validation split")
    cfg = effective_args_from_config("configs/server.yaml")
    cfg.model_path = str(ROOT / f"model/yolo26{opts.model}-pose.pt")
    cfg.engine_path = None
    cfg.device = opts.device
    cfg.precision = opts.precision
    pipe = build_pipeline(cfg)
    model = pipe.detector
    timing = Timing(model)
    pipe.detector = timing
    cap = ScreenCapture(Roi(0, 0, 640, 640), codec="raw")
    source = SimpleNamespace(size=(640, 640))
    cap._mss = SimpleNamespace(grab=lambda region: source)
    # Measure the full replay path with exactly one frame outstanding.
    worker = LocalPipelineTransport(pipe, max_frame_age_ms=10000, metrics_interval_s=0)
    loop = ControlLoop(
        SimpleNamespace(apply=lambda p: None, stop=lambda: None),
        MetricsRegistry(CLIENT_METRICS),
        max_control_age_ms=120,
        watchdog_ms=100,
        log=lambda _: None,
    )
    e2e, det, grab, rss, gpu, pairs = [], [], [], [], [], []
    proc = psutil.Process()
    done = threading.Event()
    sample = threading.Thread(target=gpu_sample, args=(done, gpu), daemon=True)
    worker.start()
    stages = {}
    try:
        for i in range(-12, opts.frames):
            buf, labels = data[i % len(data)]
            source.bgra = source.raw = buf
            if i == 0:
                if opts.profile_stages:
                    stages = profile_stages(model)
                sample.start()
                cpu = time.process_time()
                start = time.perf_counter()
            t0 = time.perf_counter_ns()
            packet = cap._capture_mss()
            packet.timestamp_client_send_ns = now_ns()
            mid = time.perf_counter_ns()
            worker.send_video(packet)
            reply = worker.get_control(30)
            if reply is None or reply.frame_id != packet.frame_id:
                raise RuntimeError("Lost or wrong replay frame")
            loop.tick(reply, True, now_ns(), worker.last_control_ts_ns)
            end = time.perf_counter_ns()
            if i >= 0:
                e2e.append((end - t0) / 1e6)
                grab.append((mid - t0) / 1e6)
                det.append(timing.elapsed)
                if i < len(data):
                    pairs.append((timing.last, labels))
                if i % 10 == 0:
                    rss.append(round(proc.memory_info().rss / 2**20, 1))
        duration = time.perf_counter() - start
        usage = 100 * (time.process_time() - cpu) / duration
    finally:
        done.set()
        worker.close()
        if sample.ident:
            sample.join(3)
    primary = getattr(model, "_primary", model)
    predictor = getattr(getattr(primary, "model", None), "predictor", None)
    if predictor is None:
        raise RuntimeError("real pose model was not used")
    out = dict(
        platform=platform.platform(),
        python=platform.python_version(),
        torch=torch.__version__,
        ultralytics=ultralytics.__version__,
        threads=torch.get_num_threads(),
        model=opts.model,
        device=str(predictor.device),
        precision=getattr(primary, "precision", "default"),
        frames=len(e2e),
        duration_s=round(duration, 3),
        fps=round(len(e2e) / duration, 2),
        capture_fps=None,
        replay_to_decision_ms=stats(e2e),
        bgra_packet_ms=stats(grab),
        detect_ms=stats(det),
        cpu_pct=round(usage, 2),
        gpu_system_pct=round(sum(gpu) / len(gpu), 2) if gpu else None,
        gpu_samples=len(gpu),
        rss_mib=[rss[0], max(rss), rss[-1]],
        accuracy=score(pairs),
    )
    if stages:
        if any(len(samples) != opts.frames for samples in stages.values()):
            raise RuntimeError("Predictor changed or skipped stages during profiling")
        out["stages_ms"] = {name: stats(samples) for name, samples in stages.items()}
        out["input_precision"] = "fp16" if predictor.model.fp16 else "fp32"
    print(json.dumps(out))
    opts.output.write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
