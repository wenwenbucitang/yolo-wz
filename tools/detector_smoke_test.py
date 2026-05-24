"""Smoke test for the server-side detector fallback chain.

Runs without real `tensorrt` or `ultralytics` installed: we install fake
modules into `sys.modules` before importing `server.detector`, then exercise
`build_detector` across the engine -> safe PT -> NullDetector ladder and
verify the head keypoint contract survives.

Covered cases (per Stage-3 acceptance + reviewer additions):
  1. Missing engine path           -> safe-wrapped PyTorch detector
  2. Invalid engine file (zero)    -> safe-wrapped PyTorch detector
  3. Wrong suffix (e.g. .bin)      -> safe-wrapped PyTorch detector, YOLO never opens it
  4. Engine ctor failure           -> safe-wrapped PyTorch detector
  5. Engine first-detect fail      -> safe-wrapped PyTorch detector still emits valid head
  6. Valid engine path             -> UltralyticsTrtDetector (wrapped in _FallbackDetector)
  7. TRT detect() returns nonzero head_x/head_y from keypoints (NOT bbox center)
  8. TRT predict() received half=True
  9. Corrupt image payload         -> empty detections, no fallback swap
 10. Direct PT first-detect failure -> NullDetector synthetic head, no exception
 11. Engine fail + PT fail         -> NullDetector synthetic head, no exception
 12. No model + no engine          -> NullDetector
 13. Engine fail + no PT           -> NullDetector synthetic head, no exception
"""

from __future__ import annotations

import importlib
import os
import sys
import tempfile
import types
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    detector_mod = _import_detector_with_fakes()

    _case_missing_engine_falls_back_to_pt(detector_mod)
    _case_invalid_engine_file_falls_back_to_pt(detector_mod)
    _case_wrong_suffix_falls_back_to_pt(detector_mod)
    _case_engine_ctor_failure_falls_back_to_pt(detector_mod)
    _case_first_detect_failure_falls_back_to_pt(detector_mod)
    _case_valid_engine_selects_trt(detector_mod)
    _case_trt_detect_returns_nonzero_head(detector_mod)
    _case_trt_predict_uses_half_true(detector_mod)
    _case_cv2_decode_failure_returns_empty_list(detector_mod)
    _case_direct_pt_first_detect_failure_falls_back_to_null(detector_mod)
    _case_engine_then_pt_failure_falls_back_to_null(detector_mod)
    _case_no_model_no_engine_uses_null(detector_mod)
    _case_engine_only_pt_missing_falls_back_to_null_on_first_failure(detector_mod)

    print("detector smoke ok")
    return 0


# ------------------------ fake ultralytics / cv2 / numpy ----------------------


class _FakeEncodedArray:
    def __init__(self, payload: bytes, dtype) -> None:
        self.payload = payload
        self.dtype = dtype


class _FakeBgrImage:
    color_order = "BGR"

    def __init__(self, encoded: _FakeEncodedArray, flags: int) -> None:
        self.encoded = encoded
        self.flags = flags


class _FakeBox:
    """Mimics an Ultralytics box (.cls / .xyxy / .conf are tensor-ish)."""

    def __init__(self, cls: int, xyxy: list[float], conf: float) -> None:
        self.cls = _Scalar(cls)
        self.xyxy = [_Tensor1D(xyxy)]
        self.conf = _Scalar(conf)


class _Scalar:
    def __init__(self, value: float) -> None:
        self._value = value

    def item(self) -> float:
        return self._value


class _Tensor1D:
    def __init__(self, values: list[float]) -> None:
        self._values = list(values)

    def tolist(self) -> list[float]:
        return list(self._values)


class _Tensor2D:
    def __init__(self, rows: list[list[list[float]]]) -> None:
        self._rows = rows

    def __len__(self) -> int:
        return len(self._rows)

    def __getitem__(self, idx: int) -> "_TensorRow":
        return _TensorRow(self._rows[idx])


class _TensorRow:
    def __init__(self, row: list) -> None:
        self._row = row

    def tolist(self) -> list:
        return list(self._row)


class _FakeKeypoints:
    def __init__(self, xy: list[list[list[float]]], conf: list[list[float]]) -> None:
        self.xy = _Tensor2D(xy)
        self.conf = _Tensor2D(conf)


class _FakeResult:
    def __init__(self, boxes: list[_FakeBox], keypoints: _FakeKeypoints) -> None:
        self.boxes = boxes
        self.keypoints = keypoints


class _FakeYOLO:
    """Records its constructor path so tests can assert which weights were
    loaded. By default `.predict` returns a single person detection with
    plausible nose/eye/ear keypoints so the head selector produces a
    nonzero (head_x, head_y).
    """

    raise_on_init_substrings: list[str] = []
    raise_on_predict_substrings: list[str] = []
    last_constructed_path: str | None = None
    construct_log: list[str] = []
    # Each entry: {"path": str, "kwargs": dict} — tests use this to confirm
    # the TRT path requested half=True without disturbing the PT path.
    predict_log: list[dict] = []

    def __init__(self, path: str) -> None:
        _FakeYOLO.last_constructed_path = path
        _FakeYOLO.construct_log.append(path)
        if any(sub in path for sub in _FakeYOLO.raise_on_init_substrings):
            raise RuntimeError(f"fake YOLO refuses to load {path!r}")
        self.path = path

    def predict(self, image, verbose=False, imgsz=640, half=False, **kwargs):  # noqa: D401
        _FakeYOLO.predict_log.append(
            {
                "path": self.path,
                "verbose": verbose,
                "imgsz": imgsz,
                "half": half,
                "extra": dict(kwargs),
                "image_color_order": getattr(image, "color_order", None),
            }
        )
        if any(sub in self.path for sub in _FakeYOLO.raise_on_predict_substrings):
            raise RuntimeError(f"fake YOLO refuses to predict on {self.path!r}")
        # 17-point COCO with non-zero head keypoints.
        xy = [[0.0, 0.0]] * 17
        conf = [0.0] * 17
        head_nose = (100.0, 50.0)
        head_l_eye = (95.0, 48.0)
        head_r_eye = (105.0, 48.0)
        head_l_ear = (90.0, 52.0)
        head_r_ear = (110.0, 52.0)
        xy[0] = list(head_nose)
        xy[1] = list(head_l_eye)
        xy[2] = list(head_r_eye)
        xy[3] = list(head_l_ear)
        xy[4] = list(head_r_ear)
        conf[0] = 0.95
        conf[1] = 0.90
        conf[2] = 0.90
        conf[3] = 0.70
        conf[4] = 0.70
        boxes = [_FakeBox(cls=0, xyxy=[80.0, 40.0, 120.0, 200.0], conf=0.91)]
        keypoints = _FakeKeypoints(xy=[xy], conf=[conf])
        return [_FakeResult(boxes=boxes, keypoints=keypoints)]


def _install_fake_modules() -> None:
    """Replace `ultralytics`, `cv2`, and `numpy` with stubs so detector.py can import
    them without the real GPU/TRT deps being installed.
    """
    ultralytics_mod = types.ModuleType("ultralytics")
    ultralytics_mod.YOLO = _FakeYOLO  # type: ignore[attr-defined]
    sys.modules["ultralytics"] = ultralytics_mod

    numpy_mod = types.ModuleType("numpy")
    numpy_mod.uint8 = "uint8"  # type: ignore[attr-defined]
    numpy_mod.frombuffer_log = []  # type: ignore[attr-defined]

    def _fake_frombuffer(payload, dtype=None):
        numpy_mod.frombuffer_log.append({"payload": payload, "dtype": dtype})  # type: ignore[attr-defined]
        return _FakeEncodedArray(payload=payload, dtype=dtype)

    numpy_mod.frombuffer = _fake_frombuffer  # type: ignore[attr-defined]
    sys.modules["numpy"] = numpy_mod

    cv2_mod = types.ModuleType("cv2")
    cv2_mod.IMREAD_COLOR = 1  # type: ignore[attr-defined]
    cv2_mod.decode_returns_none = False  # type: ignore[attr-defined]
    cv2_mod.imdecode_log = []  # type: ignore[attr-defined]

    def _fake_imdecode(encoded, flags):
        cv2_mod.imdecode_log.append({"encoded": encoded, "flags": flags})  # type: ignore[attr-defined]
        if cv2_mod.decode_returns_none:  # type: ignore[attr-defined]
            return None
        return _FakeBgrImage(encoded=encoded, flags=flags)

    cv2_mod.imdecode = _fake_imdecode  # type: ignore[attr-defined]
    sys.modules["cv2"] = cv2_mod


def _import_detector_with_fakes():
    """Install the fake deps then import yolo-server's server.detector with
    sys.path injection (matches `tools/config_smoke_test.py` style).
    """
    _install_fake_modules()
    # Clear any previously imported server.* so the fakes take effect.
    for name in list(sys.modules):
        if name == "server" or name.startswith("server."):
            sys.modules.pop(name, None)
    server_path = str(ROOT / "yolo-server")
    sys.path.insert(0, server_path)
    try:
        return importlib.import_module("server.detector")
    finally:
        try:
            sys.path.remove(server_path)
        except ValueError:
            pass


# ----------------------------- test helpers ----------------------------------


def _make_video_packet():
    """Build a VideoPacket that satisfies the detector path. Payload bytes are
    decoded by fake cv2 into a dummy BGR image, so any non-empty bytes
    object is fine.
    """
    from server.protocol import VideoPacket  # type: ignore

    return VideoPacket(
        frame_id=1,
        timestamp_capture_ns=1,
        timestamp_encode_ns=1,
        timestamp_client_send_ns=1,
        width=640,
        height=480,
        roi_x=0,
        roi_y=0,
        roi_w=640,
        roi_h=480,
        codec="jpeg",
        payload=b"\x00\x01\x02",
    )


def _make_engine_file(tmpdir: str, name: str = "fake.engine", size: int = 16) -> str:
    path = os.path.join(tmpdir, name)
    with open(path, "wb") as f:
        f.write(b"\x00" * size)
    return path


def _make_pt_file(tmpdir: str, name: str = "fake.pt", size: int = 16) -> str:
    path = os.path.join(tmpdir, name)
    with open(path, "wb") as f:
        f.write(b"\x00" * size)
    return path


def _reset_fake_yolo() -> None:
    _FakeYOLO.raise_on_init_substrings = []
    _FakeYOLO.raise_on_predict_substrings = []
    _FakeYOLO.last_constructed_path = None
    _FakeYOLO.construct_log = []
    _FakeYOLO.predict_log = []
    cv2_mod = sys.modules.get("cv2")
    if cv2_mod is not None and hasattr(cv2_mod, "decode_returns_none"):
        cv2_mod.decode_returns_none = False  # type: ignore[attr-defined]
        cv2_mod.imdecode_log = []  # type: ignore[attr-defined]


def _underlying_primary(det, detector_mod):
    """Drill through _FallbackDetector wrappers to the inner Ultralytics
    detector (or the synthetic NullDetector). Lets the existing tests assert
    "the .pt path was selected" without caring whether it's wrapped.
    """
    while isinstance(det, detector_mod._FallbackDetector):
        det = det._primary  # noqa: SLF001 — internal but stable for this smoke test
    return det


# ----------------------------- test cases ------------------------------------


def _case_missing_engine_falls_back_to_pt(detector_mod) -> None:
    _reset_fake_yolo()
    with tempfile.TemporaryDirectory() as tmpdir:
        pt = _make_pt_file(tmpdir)
        missing_engine = os.path.join(tmpdir, "does_not_exist.engine")
        det = detector_mod.build_detector(
            model_path=pt,
            target_class=None,
            engine_path=missing_engine,
        )
        inner = _underlying_primary(det, detector_mod)
        _assert(
            isinstance(inner, detector_mod.UltralyticsPoseDetector)
            and not isinstance(inner, detector_mod.UltralyticsTrtDetector),
            f"missing engine should fall back to PT inside _FallbackDetector, got {type(inner).__name__}",
        )
        _assert(
            _FakeYOLO.last_constructed_path == pt,
            f"YOLO should have been constructed with the .pt path, got {_FakeYOLO.last_constructed_path!r}",
        )


def _case_invalid_engine_file_falls_back_to_pt(detector_mod) -> None:
    _reset_fake_yolo()
    with tempfile.TemporaryDirectory() as tmpdir:
        pt = _make_pt_file(tmpdir)
        # Zero-byte engine: present on disk but `_engine_path_is_valid` rejects it.
        bad_engine = os.path.join(tmpdir, "empty.engine")
        open(bad_engine, "wb").close()
        det = detector_mod.build_detector(
            model_path=pt,
            target_class=None,
            engine_path=bad_engine,
        )
        inner = _underlying_primary(det, detector_mod)
        _assert(
            isinstance(inner, detector_mod.UltralyticsPoseDetector)
            and not isinstance(inner, detector_mod.UltralyticsTrtDetector),
            f"invalid engine file should fall back to PT inside _FallbackDetector, got {type(inner).__name__}",
        )
        # The fake YOLO must not have been asked to load the engine path —
        # the pre-flight check should have rejected it.
        _assert(
            bad_engine not in _FakeYOLO.construct_log,
            f"YOLO should not have been called with the zero-byte engine; log={_FakeYOLO.construct_log}",
        )


def _case_wrong_suffix_falls_back_to_pt(detector_mod) -> None:
    """A non-empty file whose suffix is not `.engine` must be rejected by the
    pre-flight check — the TRT loader should never see it, since handing
    Ultralytics a random binary as an engine could fail deep inside the TRT
    runtime instead of falling back cleanly.
    """
    _reset_fake_yolo()
    with tempfile.TemporaryDirectory() as tmpdir:
        pt = _make_pt_file(tmpdir)
        # Non-empty, but wrong suffix.
        wrong = os.path.join(tmpdir, "fake.bin")
        with open(wrong, "wb") as f:
            f.write(b"\x00" * 64)
        det = detector_mod.build_detector(
            model_path=pt,
            target_class=None,
            engine_path=wrong,
        )
        inner = _underlying_primary(det, detector_mod)
        _assert(
            isinstance(inner, detector_mod.UltralyticsPoseDetector)
            and not isinstance(inner, detector_mod.UltralyticsTrtDetector),
            f"wrong-suffix engine path should fall back to PT, got {type(inner).__name__}",
        )
        _assert(
            wrong not in _FakeYOLO.construct_log,
            f"YOLO must not be invoked on a wrong-suffix path; log={_FakeYOLO.construct_log}",
        )
        _assert(
            _FakeYOLO.last_constructed_path == pt,
            f"YOLO should have only been called with the .pt path, got {_FakeYOLO.last_constructed_path!r}",
        )


def _case_engine_ctor_failure_falls_back_to_pt(detector_mod) -> None:
    _reset_fake_yolo()
    with tempfile.TemporaryDirectory() as tmpdir:
        pt = _make_pt_file(tmpdir, name="weights.pt")
        engine = _make_engine_file(tmpdir, name="weights.engine")
        # Make the fake YOLO raise when handed the engine path but succeed on .pt.
        _FakeYOLO.raise_on_init_substrings = [".engine"]
        det = detector_mod.build_detector(
            model_path=pt,
            target_class=None,
            engine_path=engine,
        )
        inner = _underlying_primary(det, detector_mod)
        _assert(
            isinstance(inner, detector_mod.UltralyticsPoseDetector)
            and not isinstance(inner, detector_mod.UltralyticsTrtDetector),
            f"engine ctor failure should fall back to PT, got {type(inner).__name__}",
        )
        _assert(
            _FakeYOLO.last_constructed_path == pt,
            f"After engine ctor failure, last YOLO load should be the .pt, got {_FakeYOLO.last_constructed_path!r}",
        )


def _case_first_detect_failure_falls_back_to_pt(detector_mod) -> None:
    _reset_fake_yolo()
    with tempfile.TemporaryDirectory() as tmpdir:
        pt = _make_pt_file(tmpdir, name="weights.pt")
        engine = _make_engine_file(tmpdir, name="weights.engine")
        # Engine constructs fine, but its .predict() blows up — exactly the
        # "engine loads, runtime refuses to bind" case the wrapper protects against.
        _FakeYOLO.raise_on_predict_substrings = [".engine"]
        det = detector_mod.build_detector(
            model_path=pt,
            target_class=None,
            engine_path=engine,
        )
        _assert(
            isinstance(det, detector_mod._FallbackDetector),
            f"valid engine should be wrapped in _FallbackDetector, got {type(det).__name__}",
        )
        packet = _make_video_packet()
        # First detect should NOT raise — wrapper catches, builds safe PT, retries.
        detections = det.detect(packet)
        _assert(
            len(detections) >= 1,
            f"after engine first-detect failure, fallback should still produce detections, got {detections!r}",
        )
        head_xy = (detections[0].head_x, detections[0].head_y)
        _assert(
            head_xy[0] != 0.0 and head_xy[1] != 0.0 and detections[0].keypoint_valid,
            f"fallback PT detector must still emit a valid head keypoint, got {head_xy} valid={detections[0].keypoint_valid}",
        )


def _case_valid_engine_selects_trt(detector_mod) -> None:
    _reset_fake_yolo()
    with tempfile.TemporaryDirectory() as tmpdir:
        pt = _make_pt_file(tmpdir)
        engine = _make_engine_file(tmpdir)
        det = detector_mod.build_detector(
            model_path=pt,
            target_class=None,
            engine_path=engine,
        )
        _assert(
            isinstance(det, detector_mod._FallbackDetector),
            f"valid engine should be wrapped in _FallbackDetector, got {type(det).__name__}",
        )
        primary = det._primary  # noqa: SLF001 — internal but stable for this smoke test
        _assert(
            isinstance(primary, detector_mod.UltralyticsTrtDetector),
            f"engine-backed primary should be UltralyticsTrtDetector, got {type(primary).__name__}",
        )
        _assert(
            _FakeYOLO.last_constructed_path == engine,
            f"YOLO should have been constructed with the engine path, got {_FakeYOLO.last_constructed_path!r}",
        )


def _case_trt_detect_returns_nonzero_head(detector_mod) -> None:
    _reset_fake_yolo()
    with tempfile.TemporaryDirectory() as tmpdir:
        pt = _make_pt_file(tmpdir)
        engine = _make_engine_file(tmpdir)
        det = detector_mod.build_detector(
            model_path=pt,
            target_class=None,
            engine_path=engine,
        )
        packet = _make_video_packet()
        detections = det.detect(packet)
        _assert(len(detections) == 1, f"expected one fake detection, got {len(detections)}")
        _assert(
            _FakeYOLO.predict_log[-1]["image_color_order"] == "BGR",
            f"detector should pass OpenCV BGR ndarray through to YOLO, got {_FakeYOLO.predict_log[-1]!r}",
        )
        d = detections[0]
        # Head must come from the keypoint cluster (nose ≈ 100, 50), not the
        # bbox center (≈ 100, 120). Specifically guard against any regression
        # to bbox-center targeting.
        _assert(d.keypoint_valid, "fake result has plausible head keypoints — keypoint_valid must be True")
        _assert(
            d.head_x != 0.0 and d.head_y != 0.0,
            f"head_x/head_y must be nonzero, got ({d.head_x}, {d.head_y})",
        )
        _assert(
            90.0 <= d.head_x <= 110.0 and 45.0 <= d.head_y <= 55.0,
            f"head_x/head_y should sit on the keypoint cluster near (100, 50), got ({d.head_x}, {d.head_y})",
        )
        # Sanity: not bbox center.
        bbox_cx = (d.bbox_xyxy[0] + d.bbox_xyxy[2]) / 2.0
        bbox_cy = (d.bbox_xyxy[1] + d.bbox_xyxy[3]) / 2.0
        _assert(
            not (abs(d.head_x - bbox_cx) < 1e-6 and abs(d.head_y - bbox_cy) < 1e-6),
            f"head must NOT regress to bbox center ({bbox_cx}, {bbox_cy})",
        )


def _case_trt_predict_uses_half_true(detector_mod) -> None:
    """Engine path must request half=True so Ultralytics doesn't silently
    cast to FP32 and force a TRT shape rebuild on every frame. PT path,
    by contrast, leaves half at its default.
    """
    _reset_fake_yolo()
    with tempfile.TemporaryDirectory() as tmpdir:
        pt = _make_pt_file(tmpdir)
        engine = _make_engine_file(tmpdir)
        det = detector_mod.build_detector(
            model_path=pt,
            target_class=None,
            engine_path=engine,
        )
        packet = _make_video_packet()
        det.detect(packet)
        engine_calls = [c for c in _FakeYOLO.predict_log if c["path"] == engine]
        _assert(
            len(engine_calls) >= 1,
            f"expected at least one predict() call against the engine path, got log={_FakeYOLO.predict_log!r}",
        )
        _assert(
            engine_calls[0]["half"] is True,
            f"TRT predict() must be called with half=True, got {engine_calls[0]!r}",
        )
        _assert(
            engine_calls[0]["imgsz"] == 640,
            f"TRT predict() must pin imgsz=640, got {engine_calls[0]!r}",
        )

    # Cross-check: direct PT path leaves half=False (Ultralytics default).
    _reset_fake_yolo()
    with tempfile.TemporaryDirectory() as tmpdir:
        pt = _make_pt_file(tmpdir)
        det = detector_mod.build_detector(
            model_path=pt,
            target_class=None,
            engine_path=None,
        )
        det.detect(_make_video_packet())
        pt_calls = [c for c in _FakeYOLO.predict_log if c["path"] == pt]
        _assert(
            pt_calls and pt_calls[0]["half"] is False,
            f"PT predict() should NOT request half=True, got {pt_calls!r}",
        )


def _case_cv2_decode_failure_returns_empty_list(detector_mod) -> None:
    """A malformed JPEG should be dropped as an empty detector frame.

    Raising here would make _FallbackDetector permanently abandon the real
    model for a transient network/payload blip, which is worse than one lost
    frame.
    """
    _reset_fake_yolo()
    cv2_mod = sys.modules["cv2"]
    cv2_mod.decode_returns_none = True  # type: ignore[attr-defined]
    try:
        with tempfile.TemporaryDirectory() as tmpdir:
            pt = _make_pt_file(tmpdir)
            det = detector_mod.build_detector(
                model_path=pt,
                target_class=None,
                engine_path=None,
            )
            detections = det.detect(_make_video_packet())
            _assert(detections == [], f"bad image payload should return [], got {detections!r}")
            _assert(
                _FakeYOLO.predict_log == [],
                f"predict() must not be called when cv2.imdecode returns None, got {_FakeYOLO.predict_log!r}",
            )
            _assert(
                isinstance(det._primary, detector_mod.UltralyticsPoseDetector),  # noqa: SLF001
                "decode failure should not trigger a permanent fallback swap",
            )
    finally:
        cv2_mod.decode_returns_none = False  # type: ignore[attr-defined]


def _case_direct_pt_first_detect_failure_falls_back_to_null(detector_mod) -> None:
    """Even without an engine in play, a runtime crash inside the PT detector
    must not bubble out of detect(): the wrapper has to swap to NullDetector
    and the NullDetector's synthetic head must still be marked valid.
    """
    _reset_fake_yolo()
    with tempfile.TemporaryDirectory() as tmpdir:
        pt = _make_pt_file(tmpdir, name="weights.pt")
        _FakeYOLO.raise_on_predict_substrings = [".pt"]
        det = detector_mod.build_detector(
            model_path=pt,
            target_class=None,
            engine_path=None,
        )
        _assert(
            isinstance(det, detector_mod._FallbackDetector),
            f"direct PT path must also be wrapped in _FallbackDetector, got {type(det).__name__}",
        )
        packet = _make_video_packet()
        detections = det.detect(packet)
        _assert(
            len(detections) == 1,
            f"NullDetector fallback should emit one synthetic detection, got {detections!r}",
        )
        _assert(
            detections[0].keypoint_valid,
            "NullDetector synthetic head must be marked valid after PT failure",
        )
        # Subsequent frames must also stay alive.
        more = det.detect(packet)
        _assert(
            len(more) == 1 and more[0].keypoint_valid,
            "second frame after PT-failure swap should still produce a valid head",
        )


def _case_engine_then_pt_failure_falls_back_to_null(detector_mod) -> None:
    """Engine raises on predict, fallback PT also raises on predict — the
    full chain must end at NullDetector without surfacing an exception.
    """
    _reset_fake_yolo()
    with tempfile.TemporaryDirectory() as tmpdir:
        pt = _make_pt_file(tmpdir, name="weights.pt")
        engine = _make_engine_file(tmpdir, name="weights.engine")
        _FakeYOLO.raise_on_predict_substrings = [".engine", ".pt"]
        det = detector_mod.build_detector(
            model_path=pt,
            target_class=None,
            engine_path=engine,
        )
        packet = _make_video_packet()
        detections = det.detect(packet)
        _assert(
            len(detections) == 1,
            f"after engine+PT both fail, NullDetector should emit a synthetic detection, got {detections!r}",
        )
        _assert(
            detections[0].keypoint_valid,
            "NullDetector synthetic head must be marked valid after both engine and PT fail",
        )
        # And we should have observed predict attempts on both paths before
        # the final swap.
        seen_engine = any(c["path"] == engine for c in _FakeYOLO.predict_log)
        seen_pt = any(c["path"] == pt for c in _FakeYOLO.predict_log)
        _assert(
            seen_engine and seen_pt,
            f"both engine and PT predict() should have been attempted; log={_FakeYOLO.predict_log!r}",
        )


def _case_no_model_no_engine_uses_null(detector_mod) -> None:
    _reset_fake_yolo()
    det = detector_mod.build_detector(
        model_path=None,
        target_class=None,
        engine_path=None,
    )
    _assert(
        isinstance(det, detector_mod.NullDetector),
        f"no model + no engine should use NullDetector, got {type(det).__name__}",
    )


def _case_engine_only_pt_missing_falls_back_to_null_on_first_failure(detector_mod) -> None:
    """Engine loads then fails first detect; no .pt available — the wrapper
    must use NullDetector rather than crashing the frame loop.
    """
    _reset_fake_yolo()
    with tempfile.TemporaryDirectory() as tmpdir:
        engine = _make_engine_file(tmpdir)
        _FakeYOLO.raise_on_predict_substrings = [".engine"]
        det = detector_mod.build_detector(
            model_path=None,
            target_class=None,
            engine_path=engine,
        )
        _assert(
            isinstance(det, detector_mod._FallbackDetector),
            f"engine-only build should still wrap with fallback, got {type(det).__name__}",
        )
        packet = _make_video_packet()
        detections = det.detect(packet)
        _assert(
            len(detections) >= 1,
            f"NullDetector fallback should still emit one synthetic detection, got {detections!r}",
        )
        _assert(
            detections[0].keypoint_valid,
            "NullDetector synthetic head should be marked valid",
        )


def _assert(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


if __name__ == "__main__":
    raise SystemExit(main())
