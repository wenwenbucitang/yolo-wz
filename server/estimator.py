from __future__ import annotations

from dataclasses import dataclass

# Compare the filtered position to its recent mean on the capture clock.
_MOTION_TAU_S = 0.080


@dataclass(slots=True)
class KalmanConfig:
    process_noise: float = 100.0  # per-update velocity variance, (px/s)²
    measurement_noise: float = 5.0
    latency_compensation: bool = True
    # ── predict_ahead shaping (anti-overshoot / anti-rest-wander) ────────
    # vel_deadband_px_per_s: below this speed the velocity is treated as 0
    # when extrapolating. A converged CV filter on a STILL target keeps a
    # small nonzero velocity from measurement noise; extrapolating it walks
    # the aim point around at rest (felt as cursor wander/jitter). 12 px/s
    # is far below any intentional motion, so real tracking is untouched.
    vel_deadband_px_per_s: float = 12.0
    # max_prediction_offset_px: clamp on |predict_ahead - filtered position|.
    # A single bad association can spike the velocity state; without a clamp
    # that spike flings the predicted aim point and the cursor overshoots
    # hard before the filter recovers. Sized to ADMIT the longest legitimate
    # extrapolated coast (client max_predict_age_ms=120 ms at ~2000 px/s ≈
    # 240 px + the 30 ms horizon) while still bounding pathological states —
    # the fast-target priority means the clamp must never be what strands
    # the aim point behind a real mover mid-dropout.
    max_prediction_offset_px: float = 260.0
    # Two consecutive large prediction errors re-seed position and velocity.
    innovation_reset_px: float = 12.0
    innovation_reset_frames: int = 2
    # Motion raises the velocity variance before a turn. A large normalized
    # innovation can also increase the base variance on the current frame.
    adaptive_q: bool = True
    adapt_nis_floor: float = 16.0
    adapt_max_boost: float = 8.0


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

    __slots__ = (
        "config",
        "_x",
        "_P",
        "_last_ts",
        "_big_innovation_count",
        "_last_meas",
        "_motion_center",
    )

    def __init__(self, config: KalmanConfig | None = None) -> None:
        self.config = config or KalmanConfig()
        self.reset()

    def reset(self) -> None:
        self._x = [0.0, 0.0, 0.0, 0.0]
        self._P = _eye4(1000.0)
        self._last_ts = None
        self._big_innovation_count = 0
        self._last_meas: tuple[float, float, float] | None = None
        self._motion_center = (0.0, 0.0)

    @property
    def last_update_ts_s(self) -> float | None:
        """Capture-clock timestamp of the last accepted measurement. The
        pipeline uses it to EXTRAPOLATE predictions across frames where the
        head was missing, instead of freezing the aim point in place while a
        fast target keeps moving."""
        return self._last_ts

    @property
    def has_state(self) -> bool:
        return self._last_ts is not None

    def update(self, x_meas: float, y_meas: float, ts_s: float) -> Estimate:
        if self._last_ts is None:
            self._x = [x_meas, y_meas, 0.0, 0.0]
            self._P = _eye4(self.config.measurement_noise)
            self._motion_center = (x_meas, y_meas)
            self._last_ts = ts_s
            self._last_meas = (x_meas, y_meas, ts_s)
            return Estimate(x_meas, y_meas, 0.0, 0.0)

        if ts_s <= self._last_ts:
            # Out-of-order / duplicate frame (UDP and QUIC DATAGRAMs can
            # reorder). Folding it in with the old dt clamp (1 ms) made the
            # innovation look like a huge instantaneous move → velocity spike
            # → one-frame aim-point lurch downstream. Time never goes
            # backwards inside the filter: ignore the stale measurement.
            return Estimate(self._x[0], self._x[1], self._x[2], self._x[3])

        dt = max(1e-3, ts_s - self._last_ts)
        self._last_ts = ts_s

        # Predict: x = F x ; P = F P F^T + Q
        x = self._x
        px = x[0] + dt * x[2]
        py = x[1] + dt * x[3]
        x_pred = [px, py, x[2], x[3]]
        y0 = x_meas - px
        y1 = y_meas - py
        gate = self.config.innovation_reset_px
        large_error = gate > 0.0 and y0 * y0 + y1 * y1 > gate * gate
        r = self.config.measurement_noise
        q = self.config.process_noise
        P_pred = _F_P_Ft(self._P, dt)
        if self.config.adaptive_q:
            # Compute NIS with the base covariance, before adapting the gain.
            nis = y0 * y0 / (P_pred[0][0] + q * dt * dt + r) + y1 * y1 / (P_pred[1][1] + q * dt * dt + r)
            boost = min(self.config.adapt_max_boost, nis / max(1e-6, self.config.adapt_nis_floor))
            q *= max(1.0, boost)
            if large_error or dt > _MOTION_TAU_S:
                self._motion_center = (x[0], x[1])
            else:
                # For steady motion, the lag of an EMA is velocity * tau.
                # Use prior filtered samples so one noisy detection cannot
                # raise its own motion gain. Subtract the measurement noise
                # floor and cap added position variance at one measurement.
                cx, cy = self._motion_center
                drift_sq = (x[0] - cx) ** 2 + (x[1] - cy) ** 2
                speed_sq = max(0.0, drift_sq - r) / _MOTION_TAU_S**2
                q += min(speed_sq, r / (dt * dt))

        # A velocity perturbation changes position by dt times that amount.
        for axis in (0, 1):
            P_pred[axis][axis] += q * dt * dt
            P_pred[axis][axis + 2] += q * dt
            P_pred[axis + 2][axis] += q * dt
            P_pred[axis + 2][axis + 2] += q

        # Preserve the measured velocity on sustained fast motion. A step
        # followed by two nearby measurements should instead settle in place.
        if large_error:
            self._big_innovation_count += 1
            if self._big_innovation_count < self.config.innovation_reset_frames:
                # Advance time without fitting an unconfirmed jump. Otherwise
                # returning from one outlier can look like a fast reversal.
                self._x, self._P = x_pred, P_pred
                self._last_meas = (x_meas, y_meas, ts_s)
                return Estimate(*x_pred)
            vx0, vy0 = 0.0, 0.0
            if self._last_meas is not None:
                mx, my, mts = self._last_meas
                mdt = ts_s - mts
                moved_sq = (x_meas - mx) ** 2 + (y_meas - my) ** 2
                if 1e-3 <= mdt <= 0.2 and moved_sq > 4.0 * r:
                    vx0 = (x_meas - mx) / mdt
                    vy0 = (y_meas - my) / mdt
            self._x = [x_meas, y_meas, vx0, vy0]
            self._motion_center = (x_meas, y_meas)
            self._P = _eye4(r)
            self._P[2][2] = self._P[3][3] = r * 100.0
            self._big_innovation_count = 0
            self._last_meas = (x_meas, y_meas, ts_s)
            return Estimate(*self._x)
        self._big_innovation_count = 0

        S00 = P_pred[0][0] + r
        S11 = P_pred[1][1] + r
        K = [[row[0] / S00, row[1] / S11] for row in P_pred]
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
        if self.config.adaptive_q:
            alpha = dt / (_MOTION_TAU_S + dt)
            cx, cy = self._motion_center
            self._motion_center = (cx + alpha * (self._x[0] - cx), cy + alpha * (self._x[1] - cy))
        self._last_meas = (x_meas, y_meas, ts_s)

        return Estimate(self._x[0], self._x[1], self._x[2], self._x[3])

    def predict_ahead(self, dt_s: float) -> Estimate:
        if self._last_ts is None:
            return Estimate(0.0, 0.0, 0.0, 0.0)
        if not self.config.latency_compensation:
            dt_s = 0.0
        vx, vy = self._x[2], self._x[3]
        # Radial velocity deadband: a converged filter on a STILL target keeps
        # residual noise velocity; extrapolating it wanders the aim at rest.
        # Radial (not per-axis) so slow diagonal motion isn't axis-snapped.
        speed = (vx * vx + vy * vy) ** 0.5
        if speed < max(0.0, self.config.vel_deadband_px_per_s):
            vx = 0.0
            vy = 0.0
        ox = dt_s * vx
        oy = dt_s * vy
        # Offset clamp: bound how far a (possibly corrupted) velocity state
        # can fling the prediction past the filtered position. Scales the
        # vector, preserving direction.
        limit = self.config.max_prediction_offset_px
        if limit > 0.0:
            mag = (ox * ox + oy * oy) ** 0.5
            if mag > limit:
                scale = limit / mag
                ox *= scale
                oy *= scale
        return Estimate(
            self._x[0] + ox,
            self._x[1] + oy,
            vx,
            vy,
        )


def _eye4(v: float) -> list[list[float]]:
    return [
        [v, 0.0, 0.0, 0.0],
        [0.0, v, 0.0, 0.0],
        [0.0, 0.0, v, 0.0],
        [0.0, 0.0, 0.0, v],
    ]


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
