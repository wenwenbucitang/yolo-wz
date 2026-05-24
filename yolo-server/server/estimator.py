from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


@dataclass(slots=True)
class KalmanConfig:
    process_noise: float = 1.0
    measurement_noise: float = 5.0
    latency_compensation: bool = True


@dataclass(slots=True)
class Estimate:
    x: float
    y: float
    vx: float
    vy: float


class KalmanEstimator2D:
    """Constant-velocity 2D Kalman filter, hand-rolled in pure Python.

    State:        x, y, vx, vy
    Measurement:  x, y
    Transition F: [[1,0,dt,0],[0,1,0,dt],[0,0,1,0],[0,0,0,1]]
    Per doc §3.5: predict next-frame position, smooth detection noise,
    compensate for end-to-end latency (predict prediction_dt seconds ahead).

    NOTE: filterpy is not installed in this env, so this is a minimal
    in-repo implementation. Swap to filterpy by replacing this class.
    """

    __slots__ = ("config", "_x", "_P", "_last_ts")

    def __init__(self, config: KalmanConfig | None = None) -> None:
        self.config = config or KalmanConfig()
        self._x = [0.0, 0.0, 0.0, 0.0]
        self._P = _eye4(1000.0)
        self._last_ts: Optional[float] = None

    def reset(self) -> None:
        self._x = [0.0, 0.0, 0.0, 0.0]
        self._P = _eye4(1000.0)
        self._last_ts = None

    @property
    def has_state(self) -> bool:
        return self._last_ts is not None

    def update(self, x_meas: float, y_meas: float, ts_s: float) -> Estimate:
        if self._last_ts is None:
            self._x = [x_meas, y_meas, 0.0, 0.0]
            self._P = _eye4(self.config.measurement_noise)
            self._last_ts = ts_s
            return Estimate(x_meas, y_meas, 0.0, 0.0)

        dt = max(1e-3, ts_s - self._last_ts)
        self._last_ts = ts_s

        # Predict: x = F x ; P = F P F^T + Q
        x = self._x
        px = x[0] + dt * x[2]
        py = x[1] + dt * x[3]
        x_pred = [px, py, x[2], x[3]]
        q = self.config.process_noise
        Q = [
            [q * dt * dt, 0.0, q * dt, 0.0],
            [0.0, q * dt * dt, 0.0, q * dt],
            [q * dt, 0.0, q, 0.0],
            [0.0, q * dt, 0.0, q],
        ]
        P_pred = _add4(_F_P_Ft(self._P, dt), Q)

        # Update with measurement z = (x_meas, y_meas), H = [[1,0,0,0],[0,1,0,0]]
        r = self.config.measurement_noise
        S00 = P_pred[0][0] + r
        S11 = P_pred[1][1] + r
        # H P^T -> 2x4 first two rows of P_pred; K = P H^T S^-1
        K = [
            [P_pred[0][0] / S00, P_pred[0][1] / S11],
            [P_pred[1][0] / S00, P_pred[1][1] / S11],
            [P_pred[2][0] / S00, P_pred[2][1] / S11],
            [P_pred[3][0] / S00, P_pred[3][1] / S11],
        ]
        y0 = x_meas - x_pred[0]
        y1 = y_meas - x_pred[1]
        self._x = [
            x_pred[0] + K[0][0] * y0 + K[0][1] * y1,
            x_pred[1] + K[1][0] * y0 + K[1][1] * y1,
            x_pred[2] + K[2][0] * y0 + K[2][1] * y1,
            x_pred[3] + K[3][0] * y0 + K[3][1] * y1,
        ]
        # P = (I - K H) P_pred
        new_P = [row[:] for row in P_pred]
        for i in range(4):
            new_P[i][0] = P_pred[i][0] - K[i][0] * P_pred[0][0] - K[i][1] * P_pred[1][0]
            new_P[i][1] = P_pred[i][1] - K[i][0] * P_pred[0][1] - K[i][1] * P_pred[1][1]
            new_P[i][2] = P_pred[i][2] - K[i][0] * P_pred[0][2] - K[i][1] * P_pred[1][2]
            new_P[i][3] = P_pred[i][3] - K[i][0] * P_pred[0][3] - K[i][1] * P_pred[1][3]
        self._P = new_P

        return Estimate(self._x[0], self._x[1], self._x[2], self._x[3])

    def predict_ahead(self, dt_s: float) -> Estimate:
        if self._last_ts is None:
            return Estimate(0.0, 0.0, 0.0, 0.0)
        if not self.config.latency_compensation:
            dt_s = 0.0
        return Estimate(
            self._x[0] + dt_s * self._x[2],
            self._x[1] + dt_s * self._x[3],
            self._x[2],
            self._x[3],
        )


def _eye4(v: float) -> list[list[float]]:
    return [
        [v, 0.0, 0.0, 0.0],
        [0.0, v, 0.0, 0.0],
        [0.0, 0.0, v, 0.0],
        [0.0, 0.0, 0.0, v],
    ]


def _add4(a: list[list[float]], b: list[list[float]]) -> list[list[float]]:
    return [[a[i][j] + b[i][j] for j in range(4)] for i in range(4)]


def _F_P_Ft(P: list[list[float]], dt: float) -> list[list[float]]:
    # F = [[1,0,dt,0],[0,1,0,dt],[0,0,1,0],[0,0,0,1]]
    # FP rows: r0 = P[0] + dt*P[2]; r1 = P[1] + dt*P[3]; r2 = P[2]; r3 = P[3]
    FP = [
        [P[0][j] + dt * P[2][j] for j in range(4)],
        [P[1][j] + dt * P[3][j] for j in range(4)],
        P[2][:],
        P[3][:],
    ]
    # FP F^T: cols 0,1 unchanged; col 2 = col0 + dt*col2; col 3 = col1 + dt*col3
    result = [row[:] for row in FP]
    for i in range(4):
        result[i][2] = FP[i][0] * dt + FP[i][2]
        result[i][3] = FP[i][1] * dt + FP[i][3]
    return result
