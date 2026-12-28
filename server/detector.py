from __future__ import annotations

import math
import os
import time
from dataclasses import dataclass, field

from .pose import COCO_HEAD_KEYPOINTS, HeadLandmarks, select_head
from .protocol import VideoPacket


@dataclass(slots=True)
class PoseDetection:
    """Per-frame raw pose detection from a YOLO26-pose model.

    Carries both the bbox (used for IoU tracking / target ID maintenance,
    doc §3.4) and the COCO-17 keypoints + computed head point (used as
    the actual control target downstream, see §3.5/3.6).
    """

    detection_id: int
    bbox_xyxy: tuple[float, float, float, float]
    box_confidence: float
    class_id: int
    keypoints_xy: list[tuple[float, float]] = field(default_factory=list)
    keypoints_conf: list[float] = field(default_factory=list)
    head_x: float = 0.0
    head_y: float = 0.0
    head_confidence: float = 0.0
    keypoint_valid: bool = False
    visible_count: int = 1
    head_landmarks: HeadLandmarks = ()

    def __post_init__(self):
        # Older recorded detections only have the raw COCO arrays. Recover the
        # subset only when the default selection agrees with their saved center.
        if self.keypoint_valid and len(self.keypoints_xy) and not self.head_landmarks:
            head = select_head(self.keypoints_xy, self.keypoints_conf)
            if (
                head
                and head.valid
                and head.valid_count == self.visible_count
                and math.isclose(head.x, self.head_x)
                and math.isclose(head.y, self.head_y)
            ):
                self.head_landmarks = head.landmarks

    @property
    def x1(self) -> float:
        return self.bbox_xyxy[0]

    @property
    def y1(self) -> float:
        return self.bbox_xyxy[1]

    @property
    def x2(self) -> float:
        return self.bbox_xyxy[2]

    @property
    def y2(self) -> float:
        return self.bbox_xyxy[3]

    @property
    def confidence(self) -> float:
        return self.box_confidence

    @property
    def center_x(self) -> float:
        return (self.bbox_xyxy[0] + self.bbox_xyxy[2]) / 2.0

    @property
    def center_y(self) -> float:
        return (self.bbox_xyxy[1] + self.bbox_xyxy[3]) / 2.0


class Detector:
    """Detector interface. Returns 0+ pose detections per frame."""

    def detect(self, packet: VideoPacket) -> list[PoseDetection]:
        raise NotImplementedError


class NullDetector(Detector):
    """Synthetic pose detector for transport / pipeline testing without a model.

    Emits a single moving target with a plausible head/eye/ear keypoint
    cluster so the head_selector, Kalman, and PID can be exercised
    end-to-end on a developer box (no Ultralytics, no real weights).
    """

    def __init__(
        self,
        radius_frac: float = 0.2,
        period_s: float = 4.0,
        min_keypoint_conf: float = 0.35,
    ) -> None:
        self.radius_frac = radius_frac
        self.period_s = period_s
        self.min_keypoint_conf = min_keypoint_conf
        self._t0 = time.perf_counter()
        self._frame = 0

    def detect(self, packet: VideoPacket) -> list[PoseDetection]:
        cx = packet.width / 2.0
        cy = packet.height / 2.0
        radius = min(packet.width, packet.height) * self.radius_frac
        phase = 2.0 * math.pi * ((time.perf_counter() - self._t0) / self.period_s)
        x = cx + radius * math.cos(phase)
        y = cy + radius * math.sin(phase)
        half_w = max(packet.width, packet.height) * 0.05
        half_h = max(packet.width, packet.height) * 0.12

        # Bbox covers a synthetic "person"; head sits at the top of the bbox.
        bbox = (x - half_w, y - half_h, x + half_w, y + half_h)
        head_x = x
        head_y = y - half_h * 0.7
        eye_dx = half_w * 0.35
        eye_dy = half_h * 0.05
        ear_dx = half_w * 0.55
        ear_dy = half_h * 0.1

        # Build the full 17-point COCO buffer; only the head points carry
        # confidence above `min_keypoint_conf`, the rest are below-threshold
        # zeros so head_selector treats them as missing.
        keypoints_xy: list[tuple[float, float]] = [(0.0, 0.0)] * 17
        keypoints_conf: list[float] = [0.0] * 17
        keypoints_xy[0] = (head_x, head_y)  # nose
        keypoints_xy[1] = (head_x - eye_dx, head_y + eye_dy)  # left eye
        keypoints_xy[2] = (head_x + eye_dx, head_y + eye_dy)  # right eye
        keypoints_xy[3] = (head_x - ear_dx, head_y + ear_dy)  # left ear
        keypoints_xy[4] = (head_x + ear_dx, head_y + ear_dy)  # right ear
        keypoints_conf[0] = 0.95
        keypoints_conf[1] = 0.9
        keypoints_conf[2] = 0.9
        keypoints_conf[3] = 0.7
        keypoints_conf[4] = 0.7

        head = select_head(keypoints_xy, keypoints_conf, min_keypoint_conf=self.min_keypoint_conf)
        det = PoseDetection(
            detection_id=self._frame,
            bbox_xyxy=bbox,
            box_confidence=0.9,
            class_id=0,
            keypoints_xy=keypoints_xy,
            keypoints_conf=keypoints_conf,
            head_x=head.x if head and head.valid else 0.0,
            head_y=head.y if head and head.valid else 0.0,
            head_confidence=head.confidence if head and head.valid else 0.0,
            keypoint_valid=bool(head and head.valid),
            visible_count=head.valid_count if head else 0,
            head_landmarks=head.landmarks if head else (),
        )
        self._frame += 1
        return [det]


def device_order(requested: str) -> list[str]:
    import torch

    if requested not in ("auto", "cuda", "mps", "cpu"):
        raise ValueError(f"unknown device {requested}")
    choices = []
    if requested in ("cuda", "auto") and torch.cuda.is_available():
        choices.append("cuda:0")
    if requested in ("mps", "auto") and torch.backends.mps.is_available():
        choices.append("mps")
    return [*choices, "cpu"]


class UltralyticsPoseDetector(Detector):
    """One model per session. A backend error may only switch to a real model."""

    def __init__(self, candidates, target_class, min_keypoint_conf, head_indices, imgsz, det_conf, log):
        os.environ.setdefault("YOLO_AUTOINSTALL", "false")
        os.environ.setdefault("YOLO_OFFLINE", "true")
        import cv2
        import numpy as np
        from ultralytics import YOLO

        self._np, self._cv2, self._load = np, cv2, YOLO
        self._bgr = None
        self._candidates = iter(candidates)
        self._log = log
        self.target_class = target_class
        self.min_keypoint_conf = min_keypoint_conf
        self.head_indices = head_indices
        self.imgsz = int(imgsz)
        self.det_conf = det_conf
        self.model = None
        self._activate()

    def _activate(self, error=None):
        self.model = None
        for path, device, half in self._candidates:
            try:
                self.model = self._load(path, task="pose")
                self.device, self.model_path = device, path
                self.precision = (
                    "engine" if path.lower().endswith(".engine") else ("fp16" if half else "fp32")
                )
                self._predict_args = {"quantize": 16} if half else {}
                self._log(
                    f"[model] {os.path.basename(path)} · {device} {self.precision} · {self.imgsz}px"
                )
                return
            except Exception as exc:
                error = exc
                self._log(f"[model] {device} load failed: {exc}")
        raise RuntimeError(f"No usable pose backend: {error}") from error

    def _predict(self, image):
        while self.model is not None:
            try:
                return self.model.predict(
                    image,
                    verbose=False,
                    imgsz=self.imgsz,
                    device=self.device,
                    conf=self.det_conf,
                    rect=False,
                    **self._predict_args,
                )
            except Exception as exc:
                self._log(f"[model] {self.device} inference failed: {exc}")
                self._activate(exc)
        raise RuntimeError("Detector stopped")

    def warmup(self):
        image = self._np.zeros((self.imgsz, self.imgsz, 3), dtype=self._np.uint8)
        self._predict(image)
        self._predict(image)

    def _decode_frame(self, packet):
        np, cv2 = self._np, self._cv2
        if packet.width <= 0 or packet.height <= 0 or not packet.payload:
            return None
        pixels = np.frombuffer(packet.payload, dtype=np.uint8)
        if packet.codec == "jpeg":
            return cv2.imdecode(pixels, cv2.IMREAD_COLOR)
        channels = 4 if packet.codec == "bgra" else 3
        if pixels.size != packet.width * packet.height * channels:
            return None
        image = pixels.reshape(packet.height, packet.width, channels)
        if packet.codec == "bgr":
            return image
        if packet.codec not in ("bgra", "raw"):
            return None
        # The inference worker finishes consuming this image before decoding the next.
        code = cv2.COLOR_BGRA2BGR if channels == 4 else cv2.COLOR_RGB2BGR
        self._bgr = cv2.cvtColor(image, code, dst=self._bgr)
        return self._bgr

    def detect(self, packet: VideoPacket) -> list[PoseDetection]:
        image = self._decode_frame(packet)
        if image is None:
            return []
        detections = []
        for result in self._predict(image):
            if result.boxes is None or not len(result.boxes):
                continue
            # Transfer whole tensors. Per-box .item() synchronizes the GPU on every scalar.
            boxes = result.boxes.data.tolist()
            points = result.keypoints.data.tolist() if result.keypoints is not None else []
            for i, row in enumerate(boxes):
                if not all(math.isfinite(v) for v in row):
                    continue
                cls = int(row[-1])
                if self.target_class is not None and cls != self.target_class:
                    continue
                kp = points[i] if i < len(points) else ()
                xy = [(p[0], p[1]) for p in kp]
                conf = [p[2] if len(p) > 2 else 1.0 for p in kp]
                head = select_head(xy, conf, self.head_indices, self.min_keypoint_conf)
                detections.append(
                    PoseDetection(
                        detection_id=len(detections),
                        bbox_xyxy=tuple(row[:4]),
                        box_confidence=row[-2],
                        class_id=cls,
                        keypoints_xy=xy,
                        keypoints_conf=conf,
                        head_x=head.x if head else 0.0,
                        head_y=head.y if head else 0.0,
                        head_confidence=head.confidence if head else 0.0,
                        keypoint_valid=bool(head and head.valid),
                        visible_count=head.valid_count if head else 0,
                        head_landmarks=head.landmarks if head else (),
                    )
                )
        return detections


def build_detector(
    model_path,
    target_class,
    min_keypoint_conf=0.35,
    head_indices=COCO_HEAD_KEYPOINTS,
    imgsz=640,
    engine_path=None,
    det_conf=0.25,
    device="auto",
    precision="auto",
    synthetic=False,
    log=print,
) -> Detector:
    if synthetic:
        if model_path or engine_path:
            raise ValueError("Synthetic mode cannot use weights")
        return NullDetector(min_keypoint_conf=min_keypoint_conf)
    if not 0.01 <= det_conf <= 1.0 or not 32 <= imgsz <= 4096:
        raise ValueError("Expected conf in [0.01, 1] and input size in [32, 4096]")

    def exists(path, suffix):
        return (
            path and path.lower().endswith(suffix) and os.path.isfile(path) and os.path.getsize(path) > 0
        )

    pt = exists(model_path, ".pt")
    trt = exists(engine_path, ".engine")
    if not pt and not trt:
        raise FileNotFoundError(f"No local pose weights: {model_path} / {engine_path}")
    if precision not in ("auto", "fp32", "fp16"):
        raise ValueError(f"Unknown precision {precision}")
    devices = device_order(device)
    if device != "auto" and not devices[0].startswith(device):
        log(f"[model] {device} unavailable, using CPU")
    candidates = []
    if trt and "cuda:0" in devices and precision != "fp32":
        candidates.append((engine_path, "cuda:0", False))
    if pt:
        for d in devices:
            if d != "cpu" and (precision == "fp16" or (precision == "auto" and d == "mps")):
                candidates.append((model_path, d, True))
            candidates.append((model_path, d, False))
    if not candidates:
        raise RuntimeError("TensorRT requires CUDA or a matching .pt checkpoint")
    return UltralyticsPoseDetector(
        candidates, target_class, min_keypoint_conf, head_indices, imgsz, det_conf, log
    )
