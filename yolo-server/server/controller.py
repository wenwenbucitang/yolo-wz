from __future__ import annotations

import math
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
    # ── smoothness shaping (anti-jitter, anti-limit-cycle) ───────────────
    # soft_deadzone: subtract the deadzone from the error magnitude instead
    # of gating it. The hard gate has a step discontinuity at ±deadzone_px:
    # error 2.9 px → output 0, error 3.1 px → output kp*3.1. A converged
    # target hovering at the boundary therefore kicks the cursor in and out
    # of the zone every few frames — a visible limit-cycle dither. With the
    # soft form the output ramps from exactly 0 at the boundary, so there is
    # nothing to chatter against. Costs ≈deadzone_px of steady-state error
    # at high speed (negligible vs. loop-latency lag, see follow_loop_sim).
    soft_deadzone: bool = True
    # d_filter_tau_ms: first-order low-pass on the derivative term. The raw
    # per-frame error difference is the noisiest signal in the loop (it
    # differentiates measurement noise); kd then injects that noise straight
    # into dx/dy as buzz. A ~20 ms time constant (α≈0.45 at 60 FPS) keeps
    # the damping useful against real motion while cutting frame-to-frame
    # noise roughly in half. 0 disables (legacy raw derivative).
    d_filter_tau_ms: float = 20.0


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

    Smoothness extensions (both config-gated, defaults on):
      * soft (subtractive) deadzone — no output step at the deadzone edge.
      * low-pass-filtered D term    — kd damps motion, not pixel noise.
    """

    def __init__(self, config: PidConfig) -> None:
        self.config = config
        self._prev_error_x = 0.0
        self._prev_error_y = 0.0
        self._integral_x = 0.0
        self._integral_y = 0.0
        self._d_state_x = 0.0
        self._d_state_y = 0.0

    def reset(self) -> None:
        self._prev_error_x = 0.0
        self._prev_error_y = 0.0
        self._integral_x = 0.0
        self._integral_y = 0.0
        self._d_state_x = 0.0
        self._d_state_y = 0.0

    def step(
        self,
        target_x: float,
        target_y: float,
        center_x: float,
        center_y: float,
        dt_s: Optional[float] = None,
    ) -> PidStep:
        """One control step. `dt_s` (frame interval) only drives the D-term
        low-pass coefficient so its cutoff is frame-rate independent; omitted
        callers (tests, sims) get the 60 FPS default and identical behaviour
        to the historical signature."""
        error_x = _apply_deadzone(
            target_x - center_x, self.config.deadzone_px, self.config.soft_deadzone
        )
        error_y = _apply_deadzone(
            target_y - center_y, self.config.deadzone_px, self.config.soft_deadzone
        )

        self._integral_x = _clamp_sym(
            self._integral_x + error_x, self.config.integral_limit
        )
        self._integral_y = _clamp_sym(
            self._integral_y + error_y, self.config.integral_limit
        )

        raw_dx = error_x - self._prev_error_x
        raw_dy = error_y - self._prev_error_y
        self._prev_error_x = error_x
        self._prev_error_y = error_y

        tau_s = max(0.0, self.config.d_filter_tau_ms) / 1000.0
        if tau_s > 0.0:
            dt = dt_s if (dt_s is not None and dt_s > 0.0) else (1.0 / 60.0)
            # Exact discretisation of a 1st-order LPF; frame-rate independent.
            alpha = 1.0 - math.exp(-dt / tau_s)
            self._d_state_x += alpha * (raw_dx - self._d_state_x)
            self._d_state_y += alpha * (raw_dy - self._d_state_y)
            derivative_x = self._d_state_x
            derivative_y = self._d_state_y
        else:
            derivative_x = raw_dx
            derivative_y = raw_dy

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


def _apply_deadzone(error: float, deadzone: float, soft: bool) -> float:
    if abs(error) <= deadzone:
        return 0.0
    if soft:
        return math.copysign(abs(error) - deadzone, error)
    return error


def _clamp(value: float, limits: tuple[float, float]) -> float:
    return max(limits[0], min(limits[1], value))


def _clamp_sym(value: float, limit: float) -> float:
    return max(-limit, min(limit, value))
