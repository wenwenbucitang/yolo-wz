from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


@dataclass(slots=True)
class KalmanConfig:
    process_noise: float = 1.0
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
    # ── divergence recovery (innovation gate) ────────────────────────────
    # A same-track dart/step of ~200 px passes the KeypointFilter (loose by
    # design) but takes a low-process-noise CV filter SECONDS to re-converge;
    # the whole time, the published estimate/prediction trails far behind the
    # real head. If the innovation stays above innovation_reset_px for
    # innovation_reset_frames consecutive updates, the filter re-seeds at the
    # measurement (velocity 0, fresh covariance) — instant re-lock, exactly
    # like the pipeline's track-switch reset but for within-track maneuvers.
    # 40 px = 16σ of the default measurement noise; a locked filter tracking
    # steady fast motion keeps innovation near zero, so only real maneuvers
    # (stops, darts, direction flips) trip it — and re-locking ON the
    # measurement is precisely what those need.
    innovation_reset_px: float = 40.0
    innovation_reset_frames: int = 2
    # ── adaptive process noise (NIS-gated; 机动段贴紧, 静止段不变) ───────
    # The CV filter has one q for two regimes: at REST a low q is what keeps
    # the velocity state (and thus predict_ahead) quiet, but in a MANEUVER
    # (curved strafe, speed change below the innovation_reset_px gate) the
    # same low q makes the gain small and the estimate trails the target by
    # 10-30 px for many frames — too small to trip the reset, too large to
    # call "跟得紧". Scale q by the normalized innovation (NIS = Σ y²/S,
    # E[NIS]≈2 when converged): below adapt_nis_floor nothing changes (rest
    # jitter profile preserved bit-for-bit), above it q grows linearly up to
    # adapt_max_boost× so the filter re-converges within a couple of frames
    # instead of dozens. Complements innovation_reset_px, which handles the
    # big-dart (>gate) regime; this handles the sustained mid-band.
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
    )

    def __init__(self, config: KalmanConfig | None = None) -> None:
        self.config = config or KalmanConfig()
        self._x = [0.0, 0.0, 0.0, 0.0]
        self._P = _eye4(1000.0)
        self._last_ts: Optional[float] = None
        self._big_innovation_count = 0
        self._last_meas: Optional[tuple[float, float, float]] = None  # (x, y, ts)

    def reset(self) -> None:
        self._x = [0.0, 0.0, 0.0, 0.0]
        self._P = _eye4(1000.0)
        self._last_ts = None
        self._big_innovation_count = 0
        self._last_meas = None

    @property
    def last_update_ts_s(self) -> Optional[float]:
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
        y0 = x_meas - x_pred[0]
        y1 = y_meas - x_pred[1]

        # Adaptive process noise (NIS gate). Computed BEFORE the Kalman gain so
        # the boosted covariance actually raises this frame's gain. NIS uses the
        # base-Q innovation covariance — Q enters S additively, so re-deriving
        # the boost from the boosted S would be self-damping for no benefit.
        if self.config.adaptive_q:
            nis = (y0 * y0) / S00 + (y1 * y1) / S11
            floor = max(1e-6, self.config.adapt_nis_floor)
            if nis > floor:
                boost = min(max(1.0, self.config.adapt_max_boost), nis / floor)
                extra = boost - 1.0
                if extra > 0.0:
                    # P_pred += (boost-1)·Q — equivalent to rebuilding with q·boost.
                    P_pred[0][0] += extra * Q[0][0]
                    P_pred[0][2] += extra * Q[0][2]
                    P_pred[1][1] += extra * Q[1][1]
                    P_pred[1][3] += extra * Q[1][3]
                    P_pred[2][0] += extra * Q[2][0]
                    P_pred[2][2] += extra * Q[2][2]
                    P_pred[3][1] += extra * Q[3][1]
                    P_pred[3][3] += extra * Q[3][3]
                    S00 = P_pred[0][0] + r
                    S11 = P_pred[1][1] + r

        # H P^T -> 2x4 first two rows of P_pred; K = P H^T S^-1
        K = [
            [P_pred[0][0] / S00, P_pred[0][1] / S11],
            [P_pred[1][0] / S00, P_pred[1][1] / S11],
            [P_pred[2][0] / S00, P_pred[2][1] / S11],
            [P_pred[3][0] / S00, P_pred[3][1] / S11],
        ]

        # Divergence recovery: a sustained huge innovation means the state is
        # simply wrong (within-track dart / step the loose KeypointFilter let
        # through, or sustained motion faster than the CV gain can absorb).
        # Re-seed at the measurement instead of dragging the old trajectory
        # toward it over seconds. One-frame spikes (count==1) still take the
        # normal update below — single outliers belong to the filter
        # upstream, not to a hard reset.
        #
        # The re-seed PRESERVES VELOCITY by differencing the last two raw
        # measurements. Seeding v=0 (the obvious choice) silently breaks the
        # fastest targets: at >3000 px/s the per-frame innovation exceeds the
        # gate EVERY frame, so a v=0 re-seed would fire repeatedly and pin
        # the velocity state at zero — no predict-ahead lead, no coasting
        # through dropouts, exactly when both matter most. The measurement
        # difference is noisy (±noise/dt) but has the right magnitude and
        # sign; the fresh covariance lets subsequent updates refine it fast.
        gate = self.config.innovation_reset_px
        if gate > 0.0 and (y0 * y0 + y1 * y1) ** 0.5 > gate:
            self._big_innovation_count += 1
            if self._big_innovation_count >= max(1, self.config.innovation_reset_frames):
                vx0, vy0 = 0.0, 0.0
                if self._last_meas is not None:
                    mx, my, mts = self._last_meas
                    mdt = ts_s - mts
                    if 1e-3 <= mdt <= 0.2:
                        vx0 = (x_meas - mx) / mdt
                        vy0 = (y_meas - my) / mdt
                self._x = [x_meas, y_meas, vx0, vy0]
                # Position trusted at measurement noise; velocity deliberately
                # loose so the next few updates can correct the diff estimate.
                self._P = [
                    [self.config.measurement_noise, 0.0, 0.0, 0.0],
                    [0.0, self.config.measurement_noise, 0.0, 0.0],
                    [0.0, 0.0, self.config.measurement_noise * 100.0, 0.0],
                    [0.0, 0.0, 0.0, self.config.measurement_noise * 100.0],
                ]
                self._big_innovation_count = 0
                self._last_meas = (x_meas, y_meas, ts_s)
                return Estimate(x_meas, y_meas, vx0, vy0)
        else:
            self._big_innovation_count = 0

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
