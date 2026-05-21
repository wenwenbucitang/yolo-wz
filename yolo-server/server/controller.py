from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


@dataclass(slots=True)
class PidConfig:
    kp_x: float = 0.2
    kd_x: float = 0.05
    ki_x: float = 0.0
    kp_y: float = 0.2
    kd_y: float = 0.05
    ki_y: float = 0.0
    output_limit_x: tuple[float, float] = (-20.0, 20.0)
    output_limit_y: tuple[float, float] = (-20.0, 20.0)
    deadzone_px: float = 3.0
    integral_limit: float = 100.0


@dataclass(slots=True)
class PidStep:
    dx: float
    dy: float
    error_x: float
    error_y: float


class PidController:
    """2-axis PID with deadzone, output clamp, and integral anti-windup.

    Per doc §3.6: error = predicted - center, output clamped, I项 防积分饱和.
    Behaves like simple-pid's per-axis controller; we use an in-repo
    implementation since simple-pid is not installed.
    """

    def __init__(self, config: PidConfig) -> None:
        self.config = config
        self._prev_error_x = 0.0
        self._prev_error_y = 0.0
        self._integral_x = 0.0
        self._integral_y = 0.0

    def reset(self) -> None:
        self._prev_error_x = 0.0
        self._prev_error_y = 0.0
        self._integral_x = 0.0
        self._integral_y = 0.0

    def step(
        self,
        target_x: float,
        target_y: float,
        center_x: float,
        center_y: float,
    ) -> PidStep:
        error_x = target_x - center_x
        error_y = target_y - center_y
        if abs(error_x) <= self.config.deadzone_px:
            error_x = 0.0
        if abs(error_y) <= self.config.deadzone_px:
            error_y = 0.0

        self._integral_x = _clamp_sym(
            self._integral_x + error_x, self.config.integral_limit
        )
        self._integral_y = _clamp_sym(
            self._integral_y + error_y, self.config.integral_limit
        )

        derivative_x = error_x - self._prev_error_x
        derivative_y = error_y - self._prev_error_y
        self._prev_error_x = error_x
        self._prev_error_y = error_y

        dx = (
            self.config.kp_x * error_x
            + self.config.kd_x * derivative_x
            + self.config.ki_x * self._integral_x
        )
        dy = (
            self.config.kp_y * error_y
            + self.config.kd_y * derivative_y
            + self.config.ki_y * self._integral_y
        )

        return PidStep(
            dx=_clamp(dx, self.config.output_limit_x),
            dy=_clamp(dy, self.config.output_limit_y),
            error_x=error_x,
            error_y=error_y,
        )


def _clamp(value: float, limits: tuple[float, float]) -> float:
    return max(limits[0], min(limits[1], value))


def _clamp_sym(value: float, limit: float) -> float:
    return max(-limit, min(limit, value))
