from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from io import BytesIO
from typing import Optional

from .pose.head_selector import COCO_HEAD_KEYPOINTS, select_head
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
        keypoints_xy[0] = (head_x, head_y)             # nose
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
        )
        self._frame += 1
        return [det]


class UltralyticsPoseDetector(Detector):
    """Wraps an Ultralytics YOLO pose model (e.g. yolo26s-pose.pt).

    Reads `result.boxes`, `result.keypoints.xy`, `result.keypoints.conf`
    and computes the head point per-detection with the COCO head index
    list (override via `head_indices`).

    `imgsz` is fixed at construction (default 640 — the YOLO26-pose native
    input). Letting Ultralytics size letterboxing per-frame from
    `packet.width/height` defeats the static-shape optimization that
    cuDNN benchmark / TensorRT engines rely on; pinning it once means the
    weights see a single input shape regardless of capture ROI changes.
    """

    def __init__(
        self,
        model_path: str,
        target_class: Optional[int] = None,
        min_keypoint_conf: float = 0.35,
        head_indices: tuple[int, ...] = COCO_HEAD_KEYPOINTS,
        imgsz: int = 640,
    ) -> None:
        from ultralytics import YOLO  # type: ignore

        self.model = YOLO(model_path)
        self.target_class = target_class
        self.min_keypoint_conf = min_keypoint_conf
        self.head_indices = head_indices
        self.imgsz = int(imgsz)

    def detect(self, packet: VideoPacket) -> list[PoseDetection]:
        from PIL import Image

        image = Image.open(BytesIO(packet.payload)).convert("RGB")
        results = self.model.predict(
            image, verbose=False, imgsz=self.imgsz
        )
        detections: list[PoseDetection] = []
        det_idx = 0
        for result in results:
            boxes = getattr(result, "boxes", None)
            kpts_obj = getattr(result, "keypoints", None)
            if boxes is None:
                continue
            kpt_xy_all = None
            kpt_conf_all = None
            if kpts_obj is not None:
                kpt_xy_all = getattr(kpts_obj, "xy", None)
                kpt_conf_all = getattr(kpts_obj, "conf", None)

            for i, box in enumerate(boxes):
                cls = int(box.cls.item())
                if self.target_class is not None and cls != self.target_class:
                    continue
                x1, y1, x2, y2 = (float(v) for v in box.xyxy[0].tolist())
                conf = float(box.conf.item())

                kxy: list[tuple[float, float]] = []
                kconf: list[float] = []
                if kpt_xy_all is not None and i < len(kpt_xy_all):
                    kxy = [(float(p[0]), float(p[1])) for p in kpt_xy_all[i].tolist()]
                if kpt_conf_all is not None and i < len(kpt_conf_all):
                    kconf = [float(c) for c in kpt_conf_all[i].tolist()]
                # If the model returned xy but no conf channel, treat all
                # keypoints as max-confidence so head_selector still works.
                if kxy and not kconf:
                    kconf = [1.0] * len(kxy)

                head = select_head(
                    kxy,
                    kconf,
                    head_indices=self.head_indices,
                    min_keypoint_conf=self.min_keypoint_conf,
                )
                detections.append(
                    PoseDetection(
                        detection_id=det_idx,
                        bbox_xyxy=(x1, y1, x2, y2),
                        box_confidence=conf,
                        class_id=cls,
                        keypoints_xy=kxy,
                        keypoints_conf=kconf,
                        head_x=head.x if head and head.valid else 0.0,
                        head_y=head.y if head and head.valid else 0.0,
                        head_confidence=head.confidence if head and head.valid else 0.0,
                        keypoint_valid=bool(head and head.valid),
                    )
                )
                det_idx += 1
        return detections


def build_detector(
    model_path: Optional[str],
    target_class: Optional[int],
    min_keypoint_conf: float = 0.35,
    head_indices: tuple[int, ...] = COCO_HEAD_KEYPOINTS,
    imgsz: int = 640,
) -> Detector:
    if not model_path:
        print("no --model-path provided; using NullDetector (synthetic head) for transport testing")
        return NullDetector(min_keypoint_conf=min_keypoint_conf)
    try:
        return UltralyticsPoseDetector(
            model_path=model_path,
            target_class=target_class,
            min_keypoint_conf=min_keypoint_conf,
            head_indices=head_indices,
            imgsz=imgsz,
        )
    except ImportError as exc:
        print(f"ultralytics not available ({exc}); falling back to NullDetector")
        return NullDetector(min_keypoint_conf=min_keypoint_conf)
    except FileNotFoundError as exc:
        print(f"pose weight not found ({exc}); falling back to NullDetector")
        return NullDetector(min_keypoint_conf=min_keypoint_conf)
