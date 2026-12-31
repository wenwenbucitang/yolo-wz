"""Session overrides. The underlying model config is never rewritten by the UI."""

from dataclasses import dataclass

from server.common import cfg_get


@dataclass(frozen=True, slots=True)
class TrackingOptions:
    new_track_thresh: float
    min_keypoint_conf: float
    min_head_conf: float
    min_visible_head_keypoints: int
    visibility_memory_s: float
    latency_comp_ms: float
    full_region: bool = False

    @classmethod
    def from_config(cls, cfg):
        return cls(
            float(cfg_get(cfg, "tracker.new_track_thresh", 0.60)),
            float(cfg_get(cfg, "pose.min_keypoint_conf", 0.35)),
            float(cfg_get(cfg, "pose.min_head_conf", 0.35)),
            int(cfg_get(cfg, "pose.min_visible_head_keypoints", 1)),
            float(cfg_get(cfg, "pose.visibility_memory_s", 0.20)),
            float(cfg_get(cfg, "kalman.latency_compensation_ms", 30.0)),
        )

    def validate(self):
        if not 0.3 <= self.new_track_thresh <= 1:
            raise ValueError("新建轨迹置信度应在 0.30 到 1 之间")
        if not 0 < self.min_keypoint_conf <= 1 or not 0 <= self.min_head_conf <= 1:
            raise ValueError("关键点门槛应大于 0 且不超过 1，头部均值门槛应在 0 到 1 之间")
        if self.min_visible_head_keypoints not in range(1, 6):
            raise ValueError("头部至少需要 1 至 5 个有效点")
        if not 0 <= self.visibility_memory_s <= 1 or not 0 <= self.latency_comp_ms <= 500:
            raise ValueError("遮挡补偿范围为 0–1000 ms，预测提前量范围为 0–500 ms")

    def apply(self, args):
        self.validate()
        if self.full_region:
            # The cursor executor still enforces the selected desktop rectangle.
            args.assist_zone_enabled = False
        if self.min_visible_head_keypoints > len(args.head_keypoints):
            raise ValueError("最少头点数超过配置中的可用头点数量")
        if args.tracker_type == "bytetrack":
            if self.new_track_thresh < args.track_low_thresh:
                raise ValueError("建轨门槛不能低于跟踪下限")
            # New tracks come only from the first association pass.
            args.track_high_thresh = min(args.track_high_thresh, self.new_track_thresh)
            args.new_track_thresh = self.new_track_thresh
        args.min_keypoint_conf = self.min_keypoint_conf
        args.min_head_conf = self.min_head_conf
        args.min_visible_head_keypoints = self.min_visible_head_keypoints
        args.visibility_memory_s = self.visibility_memory_s
        args.latency_comp_ms = self.latency_comp_ms
