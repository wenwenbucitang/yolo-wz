"""Real tensor layout and backend failover, without network or hardware."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

import numpy as np

from server.detector import build_detector, device_order
from server.protocol import VideoPacket, encode_video
from server.tracker import ByteTracker, IouTracker


def frame():
    return VideoPacket(1, 1, 1, 1, 1, 1, 0, 0, 1, 1, "bgra", bytearray([11, 21, 31, 255]))


class DetectorTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.pt = Path(tmp.name) / "a.pt"
        self.pt.write_bytes(b"test")
        self.engine = self.pt.with_suffix(".engine")
        self.engine.write_bytes(b"test")
        self.load = self.enterContext(patch("ultralytics.YOLO"))
        self.order = self.enterContext(
            patch("server.detector.device_order", return_value=["cuda:0", "cpu"])
        )

    def build(self, **kwargs):
        return build_detector(str(self.pt), 0, log=lambda _: None, **kwargs)

    def test_missing_or_invalid_engine_goes_to_pt(self):
        for name in ("absent.engine", str(self.pt), str(self.engine)):
            self.engine.write_bytes(b"")
            self.assertEqual(self.build(engine_path=name).model_path, str(self.pt))

    def test_constructor_failure(self):
        self.load.side_effect = [ValueError("bad engine"), NS()]
        self.assertEqual(self.build(engine_path=str(self.engine)).model_path, str(self.pt))

    def test_engine_then_pt_then_cpu_and_no_synthetic(self):
        self.load.return_value.predict.side_effect = [
            RuntimeError("engine"),
            RuntimeError("cuda"),
            [],
            RuntimeError("cpu"),
        ]
        d = self.build(engine_path=str(self.engine))
        self.assertEqual(d.precision, "engine")
        self.assertEqual(d.detect(frame()), [])
        self.assertEqual(d.device, "cpu")
        with self.assertRaises(RuntimeError):
            d.detect(frame())
        with self.assertRaises(RuntimeError):
            d.detect(frame())

    def test_mps_precision_fallback(self):
        self.order.return_value = ["mps", "cpu"]
        d = self.build()
        self.assertEqual(d.precision, "fp16")
        self.load.return_value.predict.side_effect = [RuntimeError("fp16"), [], []]
        d.warmup()
        self.assertEqual((d.precision, d.device), ("fp32", "mps"))

    def test_malformed_buffers_do_not_switch_device(self):
        d = self.build()
        p = frame()
        p.payload = b"broken"
        for codec in ("raw", "jpeg", "bgra", "bgr", "unknown"):
            p.codec = codec
            self.assertEqual(d.detect(p), [])
        self.load.return_value.predict.assert_not_called()
        self.assertEqual(d.device, "cuda:0")

    def test_batched_pose_and_real_count(self):
        d = self.build()
        result = NS(
            boxes=np.array([[0, 0, 10, 10, 0.9, 0], [0, 0, 7, 7, 0.81, 1]]),
            keypoints=NS(data=np.array([[[1, 2, 0.9], [3, 2, 0.9], [1, 1, 0.1]]])),
        )
        result.boxes = type("Boxes", (), {"data": result.boxes, "__len__": lambda _: 2})()
        self.load.return_value.predict.return_value = [result]
        preds = d.detect(frame())
        self.assertEqual(len(preds), 1)
        self.assertEqual((preds[0].head_x, preds[0].head_y, preds[0].visible_count), (2, 2, 2))
        for cls in (ByteTracker, IouTracker):
            tracker = cls()
            self.assertEqual(tracker.update(preds)[0].visible_count, 2)
            preds[0].visible_count = 3
            self.assertEqual(tracker.update(preds)[0].visible_count, 3)
            preds[0].visible_count = 2
            tracker.reset()
            self.assertIsNone(tracker.get_track(1))

    def test_missing_keypoints(self):
        d = self.build()
        boxes = type("Boxes", (), {"data": np.array([[0, 0, 10, 10, 0.9, 0]]), "__len__": lambda _: 1})()
        self.load.return_value.predict.return_value = [NS(boxes=boxes, keypoints=None)]
        self.assertFalse(d.detect(frame())[0].keypoint_valid)

    def test_buffer_channel_order_and_wire_boundary(self):
        d = self.build()
        p = frame()
        np.testing.assert_array_equal(d._decode_frame(p), [[[11, 21, 31]]])
        with self.assertRaises(ValueError):
            encode_video(p)
        p.codec, p.payload = "raw", bytes([31, 21, 11])
        np.testing.assert_array_equal(d._decode_frame(p), [[[11, 21, 31]]])

    def test_no_weights(self):
        with self.assertRaises(FileNotFoundError):
            build_detector(None, 0)
        self.load.assert_not_called()

    def test_conversion_reuses_output_only_at_matching_size(self):
        d, packet = self.build(), frame()
        first = d._decode_frame(packet)
        packet.payload[0] = 73
        self.assertIs(first, d._decode_frame(packet))
        self.assertEqual(first[0, 0, 0], 73)
        packet.width = 2
        packet.payload *= 2
        second = d._decode_frame(packet)
        self.assertEqual(second.shape, (1, 2, 3))
        self.assertFalse(np.shares_memory(first, second))


class DeviceTests(unittest.TestCase):
    def test_auto(self):
        with (
            patch("torch.cuda.is_available", return_value=False),
            patch("torch.backends.mps.is_available", return_value=True),
        ):
            self.assertEqual(device_order("auto"), ["mps", "cpu"])
            self.assertEqual(device_order("cuda"), ["cpu"])
            self.assertEqual(device_order("cpu"), ["cpu"])
