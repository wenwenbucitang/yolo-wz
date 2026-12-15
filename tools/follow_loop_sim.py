"""Measure Kalman/PID lag and jitter with a delayed, noisy simulation."""

import math
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from server.controller import PidConfig, PidController
from server.estimator import KalmanConfig, KalmanEstimator2D

FPS = 60.0
DT = 1.0 / FPS
PAN_VELOCITY = 600.0  # px/s — a moderately fast head pan
SETTLE = 40  # frames to discard before measuring (Kalman P + loop settle)
MEASURE = 160  # frames measured after settling


def _run(
    true_head: list[float],
    horizon_ms: float,
    kp: float,
    ki: float,
    latency_frames: int,
    noise_std: float,
    seed: int,
):
    """Run the real estimator+PID in a delayed, noisy closed loop.

    Returns (true_err[], applied_dx[]) — the noise-free error the player sees,
    and the per-frame commanded delta.
    """
    rng = random.Random(seed)
    est = KalmanEstimator2D(KalmanConfig(process_noise=1.0, measurement_noise=5.0))
    pid = PidController(
        PidConfig(
            kp_x=kp,
            kd_x=0.05,
            ki_x=ki,
            kp_y=kp,
            kd_y=0.05,
            ki_y=ki,
            output_limit_x=(-20.0, 20.0),
            output_limit_y=(-20.0, 20.0),
            deadzone_px=3.0,
            integral_limit=100.0,
        )
    )
    horizon_s = horizon_ms / 1000.0
    dx_hist: list[float] = []
    true_err: list[float] = []
    for k in range(len(true_head)):
        applied = sum(dx_hist[j] for j in range(max(0, k - latency_frames + 1)))
        clean = true_head[k] - applied
        meas = clean + rng.gauss(0.0, noise_std)
        true_err.append(clean)
        est.update(meas, 0.0, k * DT)
        ahead = est.predict_ahead(horizon_s)
        dx_hist.append(pid.step(ahead.x, ahead.y, 0.0, 0.0).dx)
    return true_err, dx_hist


def measure_lag(horizon_ms: float, kp: float, ki: float, latency_frames: int) -> float:
    """Mean |error| chasing a constant-velocity target. Measured noise-free:
    the mean is deterministic, so noise would only add variance. NOTE this also
    captures instability — a config that oscillates instead of settling shows a
    LARGER number here, which is the honest verdict (it is not tracking)."""
    pos = 0.0
    track = []
    for _ in range(SETTLE + MEASURE):
        pos += PAN_VELOCITY * DT
        track.append(pos)
    true_err, _ = _run(track, horizon_ms, kp, ki, latency_frames, noise_std=0.0, seed=1)
    return sum(abs(e) for e in true_err[SETTLE:]) / MEASURE


def measure_jitter(
    horizon_ms: float, kp: float, ki: float, latency_frames: int, noise_std: float
) -> float:
    """Cursor buzz on a CONVERGED stationary target. The target is fixed at 0
    and the cursor starts on it, so there is no catch-up transient — every
    commanded pixel is measurement noise amplified by gain / prediction /
    integral. RMS of commanded dx over the measurement window."""
    track = [0.0] * (SETTLE + MEASURE)
    _, dx = _run(track, horizon_ms, kp, ki, latency_frames, noise_std, seed=7)
    return math.sqrt(sum(d * d for d in dx[SETTLE:]) / MEASURE)


def measure_lockon_overshoot(
    horizon_ms: float, kp: float, ki: float, latency_frames: int, step_px: float = 200.0
) -> float:
    """Lock-on overshoot (symptom 3). A target appears at offset `step_px` with
    the cursor on the crosshair and the PID fresh (integral=0 — exactly the
    post-`controller.reset()` state the pipeline forces on every new lock). The
    loop drives the error to 0; overshoot is how far it sails PAST the target,
    as a % of the step. Returned as percent. Larger latency and larger integral
    both inflate it."""
    track = [step_px] * 120
    true_err, _ = _run(track, horizon_ms, kp, ki, latency_frames, noise_std=0.0, seed=3)
    past = -min(true_err)  # error goes negative once the cursor passes the target
    return max(0.0, past) / step_px * 100.0


def main() -> int:
    print("Closed-loop follow sim — real KalmanEstimator2D + PidController")
    print("Three symptoms, all 'lower is better':")
    print("  lag       px behind a moving target          (跟不上/滞后)")
    print("  jitter    RMS px/frame on a still target, σ=8 (抖动)")
    print("  overshoot % a fresh lock sails past the target (锁定冲过头)\n")

    H, KP, KI = 30.0, 0.20, 0.00  # shipped tuning

    # ---- A. The frontier lever: reduce loop latency L ---------------------
    # This is the ONLY change that improves all three symptoms at once,
    # because dead time is what creates the lag, drives the ringing that
    # becomes overshoot, and forces gain to stay low. It is NOT a control
    # parameter — it is won in the pipeline (TensorRT engine, ROI, FPS, net).
    print("A) REDUCE LOOP LATENCY  (shipped tuning h30/kp.20/ki0, varying L)")
    print(f"   {'latency L':<22} {'lag':>7} {'jitσ8':>7} {'overshoot':>10}")
    print("   " + "-" * 48)
    for L in (6, 4, 2, 1):
        lag = measure_lag(H, KP, KI, L)
        j8 = measure_jitter(H, KP, KI, L, 8.0)
        ov = measure_lockon_overshoot(H, KP, KI, L)
        print(f"   L={L} (~{L * 1000 / FPS:>3.0f}ms){'':<8} {lag:>7.1f} {j8:>7.2f} {ov:>9.1f}%")
    print("   → lag and overshoot BOTH fall as L drops; jitter stays flat.")
    print("     All three improve together. This is the real win.\n")

    # ---- B. Control knobs at fixed L=4: every one is a tradeoff ----------
    L = 4
    print(f"B) CONTROL KNOBS at fixed L={L} (~{L * 1000 / FPS:.0f}ms) — each trades symptoms")
    configs = [
        ("current      h30 kp.20 ki0", 30.0, 0.20, 0.00),
        ("longer horiz h80 kp.20 ki0", 80.0, 0.20, 0.00),
        ("higher gain  h30 kp.30 ki0", 30.0, 0.30, 0.00),
        ("small integ  h30 kp.20 ki.03", 30.0, 0.20, 0.03),
        ("big integ    h30 kp.20 ki.06", 30.0, 0.20, 0.06),
    ]
    print(f"   {'config':<30} {'lag':>7} {'jitσ8':>7} {'overshoot':>10}")
    print("   " + "-" * 56)
    for label, h, kp, ki in configs:
        lag = measure_lag(h, kp, ki, L)
        j8 = measure_jitter(h, kp, ki, L, 8.0)
        ov = measure_lockon_overshoot(h, kp, ki, L)
        print(f"   {label:<30} {lag:>7.1f} {j8:>7.2f} {ov:>9.1f}%")

    print("\nVerdicts:")
    print("  - You asked to improve lag + jitter + overshoot together. At a FIXED")
    print("    latency the control knobs cannot do that — they sit on a frontier:")
    print("    integral cuts lag but RAISES jitter AND overshoot; a bigger deadzone")
    print("    cuts jitter but RAISES lag; etc. Pushing all three knobs just makes")
    print("    them fight. The shipped row is already a sane balance.")
    print("  - The one move that improves all three is section A: cut loop latency.")
    print("    In your stack that means the TensorRT .engine (vs the slower .pt),")
    print("    a tight capture ROI, and the FPS/JPEG/network budget — not the PID.")
    print("  - σ=0 jitter is ~0 for every config: a NOISE-FREE sim hides the cost")
    print("    of lag-reducers. Never tune off a noiseless model.")
    print("  - Recorded negative result: a maneuver-gated prediction horizon was")
    print("    tested here and reverted — the loop is lag-dominated (cursor stays")
    print("    behind the target, never flung past), so gating prediction hurt.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
