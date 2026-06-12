from __future__ import annotations

import math
import os
import time
from dataclasses import dataclass, field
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
        det_conf: float = 0.25,
    ) -> None:
        from ultralytics import YOLO  # type: ignore
        import cv2  # type: ignore
        import numpy as np

        self.model = YOLO(model_path)
        self.model_path = model_path
        self.target_class = target_class
        self.min_keypoint_conf = min_keypoint_conf
        self.head_indices = head_indices
        self.imgsz = int(imgsz)
        # Detection confidence floor handed to Ultralytics. Load-bearing for
        # ByteTrack: predict()'s default floor of 0.25 silently EMPTIED the
        # stage-2 low-conf rescue band [track_low_thresh=0.1, 0.25) — exactly
        # the partially-occluded / motion-blurred boxes the rescue pass exists
        # to keep the lock on. build_detector wires this to track_low_thresh
        # so the tracker (not the detector) owns every acceptance decision.
        self.det_conf = max(0.01, min(1.0, float(det_conf)))
        self._cv2 = cv2
        self._np = np

    def _predict(self, image):
        """Hook point so the TRT subclass can request half-precision inference
        without copy-pasting the entire detect body. PyTorch path stays in
        whatever precision Ultralytics' default device selection picks.
        """
        return self.model.predict(
            image, verbose=False, imgsz=self.imgsz, conf=self.det_conf
        )

    def _decode_frame(self, packet: VideoPacket):
        """Payload → BGR ndarray (Ultralytics treats ndarrays as OpenCV BGR).

        codec=="raw": payload is tightly-packed RGB24 rows (h, w, 3) straight
        from the local-mode capture — one cvtColor instead of a full JPEG
        decode (and upstream, no JPEG encode at all). Anything else goes
        through imdecode exactly as before. Returns None on a malformed frame.
        """
        np = self._np
        if packet.codec == "raw":
            expected = packet.width * packet.height * 3
            if len(packet.payload) != expected or expected <= 0:
                return None
            arr = np.frombuffer(packet.payload, dtype=np.uint8).reshape(
                (packet.height, packet.width, 3)
            )
            return self._cv2.cvtColor(arr, self._cv2.COLOR_RGB2BGR)
        encoded = np.frombuffer(packet.payload, dtype=np.uint8)
        return self._cv2.imdecode(encoded, self._cv2.IMREAD_COLOR)

    def detect(self, packet: VideoPacket) -> list[PoseDetection]:
        image = self._decode_frame(packet)
        if image is None:
            return []
        results = self._predict(image)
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


class UltralyticsTrtDetector(UltralyticsPoseDetector):
    """TensorRT engine-backed pose detector.

    Ultralytics' `YOLO(path)` constructor dispatches `.engine` files to the
    TensorRT runtime transparently; the prediction surface (boxes,
    keypoints.xy, keypoints.conf) is identical to the `.pt` path. This
    subclass exists so build_detector can pattern-match on detector type
    in logs / fallback handling and so engine-specific construction errors
    surface separately from torch-checkpoint errors.

    Acceptance: PoseDetection fields and `select_head`-driven head_x/head_y
    selection are inherited unchanged from `UltralyticsPoseDetector` — the
    head keypoint contract is the single control target downstream and must
    not regress to bbox center.
    """

    def __init__(
        self,
        engine_path: str,
        target_class: Optional[int] = None,
        min_keypoint_conf: float = 0.35,
        head_indices: tuple[int, ...] = COCO_HEAD_KEYPOINTS,
        imgsz: int = 640,
        det_conf: float = 0.25,
    ) -> None:
        super().__init__(
            model_path=engine_path,
            target_class=target_class,
            min_keypoint_conf=min_keypoint_conf,
            head_indices=head_indices,
            imgsz=imgsz,
            det_conf=det_conf,
        )
        self.engine_path = engine_path

    def _predict(self, image):
        """Engines are built FP16 by default (see tools/export_trt.py), so make
        the request explicit: ``half=True`` keeps Ultralytics from silently
        casting the input to FP32 and forcing a TRT shape rebuild.
        """
        # TODO(perf): if profiling shows H2D copies dominating, switch to
        # pre-allocated pinned host + cudaMemcpyAsync on a persistent stream
        # (Ultralytics swallows that today). Keep `imgsz` pinned to preserve
        # the static-shape TRT context and Tensor Core FP16 path.
        return self.model.predict(
            image, verbose=False, imgsz=self.imgsz, half=True, conf=self.det_conf
        )


class _FallbackDetector(Detector):
    """Wraps a primary detector; swaps to a fallback factory result on the
    first detect() failure (and on any later failure of the new primary).

    Used at every level of the runtime chain so a single bad weight,
    engine, or runtime exception cannot bring the frame loop down:

      * engine primary, factory -> safe-wrapped PyTorch fallback (which is
        itself a _FallbackDetector around the .pt detector, with NullDetector
        as its terminal fallback).
      * direct PyTorch primary, factory -> NullDetector.

    Construction failures of the *primary* are handled in build_detector
    (we just never construct this wrapper in that case). Construction
    failures of the *fallback* are caught here and degraded to NullDetector
    so the wrapper itself never raises out of detect().
    """

    def __init__(self, primary: Detector, fallback_factory, label: str) -> None:
        self._primary: Optional[Detector] = primary
        self._fallback: Optional[Detector] = None
        self._fallback_factory = fallback_factory
        self._label = label

    def detect(self, packet: VideoPacket) -> list[PoseDetection]:
        if self._primary is not None:
            try:
                return self._primary.detect(packet)
            except Exception as exc:  # noqa: BLE001 — keep the pipeline alive
                print(
                    f"[detector] {self._label} detect failed ({exc!r}); "
                    "permanently falling back to next detector"
                )
                self._primary = None
                try:
                    self._fallback = self._fallback_factory()
                except Exception as fb_exc:  # noqa: BLE001
                    print(
                        f"[detector] fallback detector construction failed ({fb_exc!r}); "
                        "using NullDetector"
                    )
                    self._fallback = NullDetector()
        assert self._fallback is not None
        try:
            return self._fallback.detect(packet)
        except Exception as exc:  # noqa: BLE001
            # The fallback itself blew up (extremely rare — would mean the
            # .pt detector also crashes mid-stream after being chosen). Drop
            # to NullDetector permanently so the server keeps emitting frames.
            print(
                f"[detector] fallback {type(self._fallback).__name__} detect failed "
                f"({exc!r}); switching to NullDetector"
            )
            self._fallback = NullDetector()
            return self._fallback.detect(packet)


# Back-compat alias retained briefly in case external tooling imported the
# old internal name; safe to remove once nothing references it.
_EngineFallbackDetector = _FallbackDetector


def _engine_path_is_valid(engine_path: Optional[str]) -> bool:
    """Cheap pre-flight: only accept a path that (a) ends in `.engine`,
    (b) exists on disk, and (c) is non-empty.

    The suffix check matters because Ultralytics would happily try to load
    any path as a model — handing it a `.pt` typo or a stray `.bin` could
    produce surprising failures deep inside the TRT loader instead of a
    clean fallback. We deliberately do NOT load TensorRT here; actual
    engine loading happens inside Ultralytics and is wrapped in try/except
    below, so a corrupt-but-suffixed engine still falls back gracefully.
    """
    if not engine_path:
        return False
    if not engine_path.lower().endswith(".engine"):
        return False
    try:
        if not os.path.isfile(engine_path):
            return False
        if os.path.getsize(engine_path) <= 0:
            return False
    except OSError:
        return False
    return True


def build_detector(
    model_path: Optional[str],
    target_class: Optional[int],
    min_keypoint_conf: float = 0.35,
    head_indices: tuple[int, ...] = COCO_HEAD_KEYPOINTS,
    imgsz: int = 640,
    engine_path: Optional[str] = None,
    det_conf: float = 0.25,
) -> Detector:
    """Pick the strongest available detector for this server.

    Order of preference:
      1. TensorRT engine (UltralyticsTrtDetector), wrapped so a bad/missing
         engine or a first-frame runtime failure falls back to the .pt
         detector or NullDetector instead of taking the server down.
      2. PyTorch checkpoint (UltralyticsPoseDetector).
      3. NullDetector — synthetic head suitable for transport/pipeline
         smoke tests, no Ultralytics / weights required.

    All three paths produce the same PoseDetection schema (incl. head_x /
    head_y / keypoint_valid) so the rest of the pipeline is unchanged.
    """

    def _build_pt_raw() -> Optional[Detector]:
        if not model_path:
            return None
        try:
            return UltralyticsPoseDetector(
                model_path=model_path,
                target_class=target_class,
                min_keypoint_conf=min_keypoint_conf,
                head_indices=head_indices,
                imgsz=imgsz,
                det_conf=det_conf,
            )
        except ImportError as exc:
            print(f"[detector] ultralytics not available ({exc}); cannot load PyTorch weights")
        except FileNotFoundError as exc:
            print(f"[detector] pose weight not found ({exc})")
        except Exception as exc:  # noqa: BLE001
            print(f"[detector] failed to construct PyTorch detector ({exc!r})")
        return None

    def _build_null() -> Detector:
        return NullDetector(min_keypoint_conf=min_keypoint_conf)

    def _build_safe_pt() -> Optional[Detector]:
        """Build the PyTorch detector wrapped with a NullDetector fallback so
        detect()-time exceptions cannot reach the frame loop. Returns None
        only when the .pt detector cannot even be *constructed*; in that
        case the caller picks NullDetector directly.
        """
        pt = _build_pt_raw()
        if pt is None:
            return None
        return _FallbackDetector(
            primary=pt,
            fallback_factory=_build_null,
            label=f"PyTorch detector {model_path}",
        )

    def _engine_fallback_factory() -> Detector:
        """Lazily produce the engine's fallback: either a safe-wrapped PT
        detector (preferred), or NullDetector. Logging here makes it clear
        what backend the server is actually running on after the swap.
        """
        safe_pt = _build_safe_pt()
        if safe_pt is not None:
            print(f"[detector] using PyTorch pose weights as fallback: {model_path}")
            return safe_pt
        print("[detector] falling back to NullDetector (synthetic head)")
        return _build_null()

    # 1) TensorRT engine path.
    if _engine_path_is_valid(engine_path):
        try:
            trt = UltralyticsTrtDetector(
                engine_path=engine_path,  # type: ignore[arg-type]
                target_class=target_class,
                min_keypoint_conf=min_keypoint_conf,
                head_indices=head_indices,
                imgsz=imgsz,
                det_conf=det_conf,
            )
            print(f"[detector] using TensorRT engine: {engine_path} (FP16)")
            return _FallbackDetector(
                primary=trt,
                fallback_factory=_engine_fallback_factory,
                label=f"TensorRT engine {engine_path}",
            )
        except ImportError as exc:
            print(
                f"[detector] ultralytics not available for engine load ({exc}); "
                "falling back to PyTorch / NullDetector"
            )
        except FileNotFoundError as exc:
            print(
                f"[detector] engine file unreadable ({exc}); "
                "falling back to PyTorch / NullDetector"
            )
        except Exception as exc:  # noqa: BLE001
            print(
                f"[detector] engine construction failed ({exc!r}); "
                "falling back to PyTorch / NullDetector"
            )
    elif engine_path:
        # User asked for an engine but the file is missing/empty. Surface
        # that explicitly so they know fallback kicked in.
        print(
            f"[detector] engine_path not usable ({engine_path!r}); "
            "falling back to PyTorch / NullDetector"
        )

    # 2) PyTorch path — also wrapped so runtime detect() failures fall back
    # to NullDetector rather than crashing the server.
    if not model_path:
        print("[detector] no model_path; using NullDetector (synthetic head) for transport testing")
        return _build_null()

    safe_pt = _build_safe_pt()
    if safe_pt is not None:
        print(f"[detector] using PyTorch pose weights: {model_path}")
        return safe_pt

    # 3) Final fallback.
    print("[detector] falling back to NullDetector (synthetic head)")
    return _build_null()
