"""PUBG PC game curves and a clock-driven mouse displacement planner. No OS calls."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "configs" / "pubg_ar.json"
SHOTS = 30
Parts = tuple[str, str, str]
Step = tuple[float, float]


@dataclass(frozen=True, slots=True)
class CompensationPlan:
    """Immutable UI snapshot consumed only by the control thread."""

    gun: str
    key: str
    toggle: bool
    rpm: int
    steps: tuple[Step, ...]


@dataclass(frozen=True)
class GameProfile:
    rpm: int
    bias: float | None
    vertical: tuple[float, ...]
    horizontal: tuple[float, ...]
    combinations: dict[Parts, tuple[float | None, float]]

    def steps(self, parts: Parts, vertical_gain: float, horizontal_gain: float) -> tuple[Step, ...]:
        """Convert the estimated curve to relative mouse units. Screen Y increases downwards."""
        v_cut, h_cut = self.combinations[parts]
        if not self.vertical or v_cut is None or self.bias is None:
            raise ValueError("缺少垂直曲线或水平倾向，请换一把枪。")
        if not (0 <= vertical_gain <= 40 and 0 <= horizontal_gain <= 40):
            raise ValueError("倍率超出范围")
        x = -self.bias * (1 - h_cut / 100) * horizontal_gain
        y = (1 - v_cut / 100) * vertical_gain
        return tuple((h * x, v * y) for h, v in zip(self.horizontal, self.vertical, strict=True))


def load_profiles(path: Path = DATA) -> dict[str, GameProfile]:
    """Read the compact baseline curves and the allowed attachment combinations."""
    profiles = {}
    for name, raw in json.loads(path.read_text(encoding="utf-8")).items():
        parts = {}
        for muzzle, grip, stock, v, h in raw["combinations"]:
            if not 0 <= h <= 100 or (v is not None and not 0 <= v <= 100):
                raise ValueError("配件减幅超出范围")
            parts[muzzle, grip, stock] = v, h
        profile = GameProfile(
            raw["rpm"], raw["bias"], tuple(raw["vertical"]), tuple(raw["horizontal"]), parts
        )
        if (
            not parts
            or not 100 <= profile.rpm <= 1200
            or (profile.bias is not None and not -1 <= profile.bias <= 1)
            or len(profile.horizontal) != SHOTS
            or len(profile.vertical) not in (0, SHOTS)
            or any(not 0 <= n <= 3 for n in profile.vertical + profile.horizontal)
        ):
            raise ValueError(f"{name} 曲线数据无效")
        profiles[name] = profile
    if not profiles:
        raise ValueError("没有枪械数据")
    return profiles


class Burst:
    """One bounded sequence per press. The first press must follow a sampled release."""

    def __init__(self, steps: tuple[Step, ...], rpm: int, *, toggle: bool):
        self.period = 60 / rpm
        self.toggle = toggle
        self.path = [(0.0, 0.0)]
        for dx, dy in steps:
            x, y = self.path[-1]
            self.path.append((x + dx, y + dy))
        self.reset()

    def reset(self, pressed=True):
        self.started = None
        self.progress = 0.0
        self.pressed = pressed
        self.sent = (0, 0)

    def sample(self, pressed: bool, now: float) -> tuple[int, int]:
        edge = pressed and not self.pressed
        self.pressed = pressed
        if self.started is None:
            if edge:
                self.started = now
                self.sent = (0, 0)
                self.progress = 0.0
            return 0, 0
        should_stop = edge if self.toggle else not pressed
        if should_stop:
            self.started = None
            return 0, 0

        # Avoid catch-up movement after a suspended or stalled event loop.
        count = len(self.path) - 1
        position = (now - self.started) / self.period
        if position - self.progress > 1.5:
            self.reset()
            return 0, 0
        self.progress = min(position, count)
        i = min(math.floor(self.progress), count - 1)
        fraction = self.progress - i
        x, y = self.path[i]
        end_x, end_y = self.path[i + 1]
        # Round the cumulative position, preserving sub-unit motion across shots.
        target = round(x + fraction * (end_x - x)), round(y + fraction * (end_y - y))
        old_x, old_y = self.sent
        self.sent = target
        if self.progress == count:
            self.started = None
        return target[0] - old_x, target[1] - old_y
