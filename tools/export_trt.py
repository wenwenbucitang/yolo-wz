"""Export a YOLO26-pose PyTorch checkpoint to a TensorRT FP16 .engine file.

This is a thin wrapper around Ultralytics' built-in TensorRT exporter
(`YOLO(...).export(format="engine")`) — Ultralytics generates an
intermediate ONNX, hands it to TensorRT's builder, and writes a
serialized engine next to the input .pt. We just normalize the output
location and surface the final path.

Engines are GPU-specific (compute capability + driver + TRT version),
so this must run on the *target* GPU. Build time is typically 2-5
minutes; the resulting .engine should NOT be checked into git.

Usage (matches repo layout):
    python3 tools/export_trt.py
    python3 tools/export_trt.py --pt yolo-server/model/yolo26s-pose.pt \\
        --out yolo-server/model/yolo26s-pose.engine --imgsz 640 --workspace 4
    python3 tools/export_trt.py --no-half   # FP32 build (slower, larger)
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export a YOLO26-pose .pt to a TensorRT .engine (FP16 by default)."
    )
    parser.add_argument(
        "--pt",
        default="yolo-server/model/yolo26s-pose.pt",
        help="Input PyTorch checkpoint (default: yolo-server/model/yolo26s-pose.pt).",
    )
    parser.add_argument(
        "--out",
        default="yolo-server/model/yolo26s-pose.engine",
        help="Destination .engine path (default: yolo-server/model/yolo26s-pose.engine).",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=640,
        help="Square input size used for the engine (default: 640).",
    )
    parser.add_argument(
        "--workspace",
        type=int,
        default=4,
        help="TensorRT builder workspace size in GiB (default: 4).",
    )
    parser.add_argument(
        "--device",
        type=int,
        default=0,
        help="CUDA device index passed to Ultralytics (default: 0).",
    )
    parser.add_argument(
        "--no-half",
        action="store_true",
        help="Disable FP16. Default is FP16 enabled for ~2x throughput on Ampere+.",
    )
    return parser.parse_args(argv)


def export(args: argparse.Namespace) -> Path:
    pt_path = Path(args.pt).resolve()
    out_path = Path(args.out).resolve()
    if not pt_path.is_file():
        raise FileNotFoundError(f"input .pt not found: {pt_path}")

    out_path.parent.mkdir(parents=True, exist_ok=True)

    from ultralytics import YOLO  # type: ignore

    half = not args.no_half
    print(
        f"[export_trt] exporting {pt_path} -> {out_path} "
        f"(imgsz={args.imgsz}, workspace={args.workspace} GiB, half={half}, device={args.device})"
    )
    model = YOLO(str(pt_path))
    # Ultralytics writes the .engine next to the source .pt by default. The
    # call returns the produced engine path (string).
    produced = model.export(
        format="engine",
        imgsz=args.imgsz,
        half=half,
        workspace=args.workspace,
        device=args.device,
        verbose=True,
    )
    produced_path = Path(str(produced)).resolve()
    if not produced_path.is_file():
        # Fall back: scan next to the .pt for a fresh .engine file in case
        # the return value shape ever changes in a future Ultralytics rev.
        sibling = pt_path.with_suffix(".engine")
        if sibling.is_file():
            produced_path = sibling
        else:
            raise FileNotFoundError(
                f"Ultralytics export did not produce a .engine at {produced!r}"
            )

    if produced_path != out_path:
        if out_path.exists():
            out_path.unlink()
        shutil.move(str(produced_path), str(out_path))

    print(f"[export_trt] wrote {out_path}")
    return out_path


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        export(args)
    except Exception as exc:  # noqa: BLE001 — surface any export failure clearly
        print(f"[export_trt] ERROR: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
