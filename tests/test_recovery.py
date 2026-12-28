"""Regression cases for real measurements, as distinct from prediction-only holds."""

import unittest
from dataclasses import replace
from types import SimpleNamespace

from app.capture import Roi, ScreenCapture
from app.tuning import TrackingOptions
from server.detector import PoseDetection
from server.main import build_pipeline, effective_args_from_config
from server.protocol import VideoPacket, now_ns
from server.tracker import ByteTracker


def box(x=320, score=.9, *, points=3, offset=0):
    return PoseDetection(
        1, (x-25, 210, x+25, 310), score, 0, head_x=x+offset, head_y=220,
        head_confidence=.9 if points else 0, keypoint_valid=bool(points), visible_count=points,
    )


class RecoveryTests(unittest.TestCase):
    def test_low_score_after_gap_keeps_id_without_faking_measurement(self):
        for gap in (1,2):
            tracker=ByteTracker()
            first=tracker.update([box(300)])[0].track_id
            tracker.update([box(310)])
            for _ in range(gap):
                self.assertEqual(tracker.update([]), [])
            result=tracker.update([box(320+10*gap,.36)])
            self.assertEqual([t.track_id for t in result], [first])
            self.assertEqual(result[0].head_x,320+10*gap)
            self.assertTrue(result[0].keypoint_valid)

    def test_never_revive_weak_ambiguous_distant_or_expired_tracks(self):
        for gap, candidates in [
            (1, [box(score=.1)]), (1, [box(score=.35,points=1)]),
            (1, [box(score=.35),box(325,.35)]), (1, [box(360,.35)]),
            (3, [box(score=.35)]),
        ]:
            tr=ByteTracker()
            for _ in range(2):
                tr.update([box()])
            for _ in range(gap):
                tr.update([])
            self.assertEqual(tr.update(candidates),[])
        tr=ByteTracker()
        for _ in range(2):
            tr.update([box(),box(330)])
        tr.update([])
        self.assertEqual(tr.update([box(325,.4)]),[])

    def setUp(self):
        args=effective_args_from_config()
        args.synthetic=True
        self.pipe=build_pipeline(args)
        self.i=0

    def step(self,*observations):
        self.pipe.detector=SimpleNamespace(detect=lambda _: observations)
        self.i+=1
        ts=1_000_000_000 + self.i*16_666_667
        return self.pipe.run(VideoPacket(self.i,ts,ts,ts,640,480,0,0,640,480,"bgr",b""),ts)

    def test_no_permanent_lock_on_headless_box(self):
        self.assertFalse(self.step(box(points=0)).keypoint_valid)
        first=self.step(box(points=0),box(475))
        self.assertEqual(first.head_x,475)
        self.pipe.config.lost_after_frames=3
        hold=self.step(box(475,points=0),box())
        self.assertEqual(hold.track_id,first.track_id)
        self.assertTrue(hold.prediction_valid)
        for _ in range(3):
            last=self.step(box(475,points=0),box())
        self.assertEqual(last.head_x,320)

    def test_isolated_spike_holds_but_real_displacement_passes(self):
        self.step(box())
        spike=self.step(box(offset=22))
        self.assertTrue(spike.prediction_valid)
        self.assertFalse(spike.keypoint_valid)
        self.assertAlmostEqual(spike.predicted_x,320)
        self.assertTrue(self.step(box()).keypoint_valid)
        self.assertEqual(self.step(box(355)).head_x,355)
        self.assertTrue(self.step(box(355,offset=-20)).prediction_valid)
        self.assertEqual(self.step(box(355,offset=-20)).head_x,335)

    def test_gui_thresholds_apply_to_tracker_and_filter(self):
        args=effective_args_from_config()
        args.synthetic=True
        opts=replace(TrackingOptions.from_config({}),new_track_thresh=.45,
                     min_visible_head_keypoints=2,latency_comp_ms=18)
        opts.apply(args)
        self.pipe=build_pipeline(args)
        self.assertFalse(self.step(box(score=.48,points=1)).keypoint_valid)
        c=self.step(box(score=.48))
        self.assertTrue(c.keypoint_valid)
        self.assertAlmostEqual(c.pred_horizon_ms,18)
        with self.assertRaises(ValueError):
            replace(opts, min_keypoint_conf=float("nan")).validate()

    def test_scaled_bgra_owns_its_pixels_and_retains_color(self):
        src=bytearray([2,6,100,255]*16)
        cap=ScreenCapture(Roi(0,0,2,2),codec="raw")
        result=cap._packet(now_ns(),src,"bgra",4,4)
        src[:]=bytes(len(src))
        cap._packet(now_ns(),src,"bgra",4,4)
        self.assertEqual(result.codec,"bgra")
        self.assertEqual((result.width,result.height),(2,2))
        self.assertEqual(bytes(result.payload),bytes([2,6,100,255]*4))
