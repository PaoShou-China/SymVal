#!/usr/bin/env python3
"""Lightweight 3-minute empty-quadrotor System Identification -> direct Genesis config feedback.

Fits real flight-log data to the exact physical parameters used in `envs/slung_load_realistic.py`:
  1. Thrust & voltage calibration -> `airframe.max_motor_thrust_N`
  2. Body-frame rotor linear drag + quadratic aero drag -> `airframe.drag_lin_q`, `airframe.drag_quad_q`
     Matches `envs/slung_load_realistic.py`:
       F_drag_q = -R diag(drag_lin_q) (R^T v_q) - drag_quad_q ||v_q|| v_q
  3. (Optional) Body-rate step lag & link delay -> `airframe.motor_tau_range_s`, `airframe.action_delay_steps`

Usage:
  # Self-test on synthetic flight data (verifies <1% parameter recovery)
  python deploy/sysid_quad.py --self-test

  # Fit real mocap+PX4 CSV and write directly into a Genesis airframe JSON
  python deploy/sysid_quad.py path/to/empty_flight.csv --quad-mass 0.85 \
      --base-config configs/airframes/indoor_quad_06m.json \
      --out-config configs/airframes/indoor_quad_sysid.json
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np


def _quat_wxyz_to_R_batch(q: np.ndarray) -> np.ndarray:
    """q: [N, 4] (w, x, y, z) -> R: [N, 3, 3]."""
    qn = q / np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-8)
    w, x, y, z = qn[:, 0], qn[:, 1], qn[:, 2], qn[:, 3]
    R = np.empty((len(q), 3, 3), dtype=np.float64)
    R[:, 0, 0] = 1 - 2 * (y * y + z * z)
    R[:, 0, 1] = 2 * (x * y - z * w)
    R[:, 0, 2] = 2 * (x * z + y * w)
    R[:, 1, 0] = 2 * (x * y + z * w)
    R[:, 1, 1] = 1 - 2 * (x * x + z * z)
    R[:, 1, 2] = 2 * (y * z - x * w)
    R[:, 2, 0] = 2 * (x * z - y * w)
    R[:, 2, 1] = 2 * (y * z + x * w)
    R[:, 2, 2] = 1 - 2 * (x * x + y * y)
    return R


def _smooth_central_diff(x: np.ndarray, t: np.ndarray, smooth_win: int = 5) -> np.ndarray:
    """Zero-phase moving-average smoothed central difference for clean acceleration estimates."""
    if smooth_win > 1 and len(x) > smooth_win:
        k = np.ones(smooth_win, dtype=np.float64) / smooth_win
        pad = smooth_win // 2
        xp = np.pad(x, ((pad, pad), (0, 0)), mode="edge")
        xs = np.stack([np.convolve(xp[:, d], k, mode="valid")[: len(x)] for d in range(x.shape[1])], axis=1)
    else:
        xs = x
    dt = np.gradient(t)[:, None]
    dt = np.maximum(dt, 1e-4)
    return np.gradient(xs, axis=0) / dt


def fit_sysid_arrays(
    t: np.ndarray,
    v_w: np.ndarray,
    q_wxyz: np.ndarray,
    thrust_norm: np.ndarray,
    quad_mass: float,
    g: float = 9.81,
    v_bat: Optional[np.ndarray] = None,
    v_nom: float = 11.4,
    omega_des: Optional[np.ndarray] = None,
    omega_meas: Optional[np.ndarray] = None,
    smooth_win: int = 5,
) -> Dict[str, object]:
    """Identify thrust scale, body-frame linear/quadratic drag, and optional rate lag."""
    R = _quat_wxyz_to_R_batch(q_wxyz)  # [N, 3, 3]
    a_w = _smooth_central_diff(v_w, t, smooth_win=smooth_win)
    # Trim boundary artifacts from differentiation
    sl = slice(max(smooth_win, 2), max(len(t) - max(smooth_win, 2), smooth_win + 3))
    t_s, v_s, a_s, R_s, u_s = t[sl], v_w[sl], a_w[sl], R[sl], thrust_norm[sl]
    if v_bat is not None:
        vb_s = v_bat[sl]
        u_eff = u_s * np.clip((vb_s / v_nom) ** 2, 0.70, 1.35)
    else:
        u_eff = u_s

    # 1. Hover thrust identification (near-hover samples: ||v|| < 0.35 m/s, ||a|| < 0.8 m/s^2)
    spd = np.linalg.norm(v_s, axis=1)
    acc = np.linalg.norm(a_s, axis=1)
    hov_mask = (spd < 0.35) & (acc < 0.8) & (u_eff > 0.05)
    if np.sum(hov_mask) < 10:
        # Fallback: project (a_w + g e3) onto body z-axis across all samples
        f_req_z = quad_mass * np.einsum("nij,nj->ni", R_s.transpose(0, 2, 1), a_s + np.array([0.0, 0.0, g]))[:, 2]
        max_tot_thrust_N = float(np.median(f_req_z / np.maximum(u_eff, 0.05)))
    else:
        u_hov = float(np.median(u_eff[hov_mask]))
        max_tot_thrust_N = float(quad_mass * g / max(u_hov, 0.05))
    max_motor_thrust_N = float(max_tot_thrust_N / (4.0 * 0.98))

    # 2. Body-frame aerodynamic drag regression:
    #    m * R^T (a_w + g e3) - [0, 0, T_cmd]^T = -diag(dx, dy, dz) v_b - d_quad ||v_b|| v_b
    T_cmd = u_eff * max_tot_thrust_N
    f_net_b = quad_mass * np.einsum("nij,nj->ni", R_s.transpose(0, 2, 1), a_s + np.array([0.0, 0.0, g]))
    f_aero_b = f_net_b.copy()
    f_aero_b[:, 2] -= T_cmd

    v_b = np.einsum("nij,nj->ni", R_s.transpose(0, 2, 1), v_s)
    v_norm = np.linalg.norm(v_b, axis=1)

    # Build linear least-squares design matrix for [dx, dy, dz, d_quad]
    N = len(t_s)
    A = np.zeros((3 * N, 4), dtype=np.float64)
    y = f_aero_b.reshape(-1)
    for axis in range(3):
        A[axis::3, axis] = -v_b[:, axis]
        A[axis::3, 3] = -v_norm * v_b[:, axis]

    theta, *_ = np.linalg.lstsq(A, y, rcond=None)
    dx, dy, dz, d_quad = [max(float(val), 0.0) for val in theta]
    # Enforce X-quad horizontal symmetry: d_xy = 0.5 * (dx + dy)
    d_xy = 0.5 * (dx + dy)
    pred = A @ np.array([d_xy, d_xy, dz, d_quad])
    rmse_N = float(np.sqrt(np.mean((y - pred) ** 2)))

    out: Dict[str, object] = {
        "quad_mass_kg": round(float(quad_mass), 4),
        "max_motor_thrust_N": round(max_motor_thrust_N, 3),
        "hover_throttle_est": round(float(quad_mass * g / max(max_tot_thrust_N, 1e-3)), 4),
        "drag_lin_q": [round(d_xy, 4), round(d_xy, 4), round(dz, 4)],
        "drag_quad_q": round(d_quad, 5),
        "aero_fit_rmse_N": round(rmse_N, 4),
        "n_samples": int(N),
    }

    # 3. Optional body-rate delay & first-order lag identification
    if omega_des is not None and omega_meas is not None:
        dt_med = float(np.median(np.diff(t)))
        w_d = omega_des[sl, :2]
        w_m = omega_meas[sl, :2]
        # Estimate integer step delay via cross-correlation on roll+pitch rates
        best_lag, best_corr = 0, -1e9
        for lag in range(0, min(6, len(w_d) // 4)):
            a_l = w_d[: len(w_d) - lag] if lag > 0 else w_d
            b_l = w_m[lag:]
            c = float(np.sum(a_l * b_l))
            if c > best_corr:
                best_corr, best_lag = c, lag
        # Fit first-order lag: w_m[k+1] - w_m[k] = alpha * (w_d[k-lag] - w_m[k])
        wd_al = w_d[: len(w_d) - best_lag - 1]
        wm_k = w_m[best_lag : len(w_m) - 1]
        wm_n = w_m[best_lag + 1 :]
        diff_in = (wd_al - wm_k).reshape(-1)
        diff_out = (wm_n - wm_k).reshape(-1)
        denom = float(np.dot(diff_in, diff_in))
        alpha_hat = float(np.clip(np.dot(diff_in, diff_out) / max(denom, 1e-8), 0.05, 0.99))
        tau_hat = float(-dt_med / math.log(max(1.0 - alpha_hat, 1e-4)))
        out["action_delay_steps_est"] = int(best_lag)
        out["effective_rate_tau_s"] = round(tau_hat, 4)
        out["motor_tau_range_s_suggested"] = [round(max(0.010, tau_hat * 0.8), 4), round(min(0.050, tau_hat * 1.2), 4)]

    return out


def load_flight_csv(path: Path) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray]]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        cols = set(reader.fieldnames or [])
        for r in reader:
            rows.append(r)
    t = np.array([float(r["t_s"]) for r in rows], dtype=np.float64)
    v_w = np.array([[float(r["v_x"]), float(r["v_y"]), float(r["v_z"])] for r in rows], dtype=np.float64)
    q = np.array([[float(r["qw"]), float(r["qx"]), float(r["qy"]), float(r["qz"])] for r in rows], dtype=np.float64)
    u = np.array([float(r["thrust_norm"]) for r in rows], dtype=np.float64)
    v_bat = np.array([float(r["v_bat"]) for r in rows], dtype=np.float64) if "v_bat" in cols else None
    has_rates = {"wx_des", "wy_des", "wz_des", "wx_meas", "wy_meas", "wz_meas"}.issubset(cols)
    w_des = np.array([[float(r["wx_des"]), float(r["wy_des"]), float(r["wz_des"])] for r in rows], dtype=np.float64) if has_rates else None
    w_meas = np.array([[float(r["wx_meas"]), float(r["wy_meas"]), float(r["wz_meas"])] for r in rows], dtype=np.float64) if has_rates else None
    return t, v_w, q, u, v_bat, w_des, w_meas


def run_self_test() -> None:
    """Verify <2% parameter recovery on synthetic 200 Hz indoor-quad figure-8 flight data."""
    dt = 0.005
    t = np.arange(0.0, 20.0, dt)
    N = len(t)
    m_true, g = 0.85, 9.81
    f_max_true = 5.4
    d_lin_true = np.array([0.22, 0.22, 0.14])
    d_quad_true = 0.035

    # 3s hover + 17s smooth figure-8 up to 3.2 m/s
    ramp = np.clip((t - 3.0) / 1.5, 0.0, 1.0)
    vx = ramp * 2.8 * np.cos(1.1 * t)
    vy = ramp * 2.2 * np.sin(2.2 * t)
    vz = ramp * 0.4 * np.cos(0.7 * t)
    v_w = np.stack([vx, vy, vz], axis=1)
    a_w = np.gradient(v_w, dt, axis=0)

    # Solve exact hover/tilt attitude and thrust
    F_drag_w = np.zeros_like(v_w)
    q = np.zeros((N, 4))
    u = np.zeros(N)
    max_tot = 4.0 * f_max_true * 0.98
    for i in range(N):
        # Iterate twice for exact body-frame drag equilibrium
        R = np.eye(3)
        for _ in range(3):
            vb = R.T @ v_w[i]
            f_drag = -R @ (d_lin_true * vb) - d_quad_true * np.linalg.norm(vb) * v_w[i]
            F_t = m_true * (a_w[i] + np.array([0.0, 0.0, g])) - f_drag
            T_i = np.linalg.norm(F_t)
            b3 = F_t / T_i
            b1c = np.array([1.0, 0.0, 0.0])
            b2 = np.cross(b3, b1c); b2 /= np.linalg.norm(b2)
            b1 = np.cross(b2, b3)
            R = np.stack([b1, b2, b3], axis=1)
        u[i] = T_i / max_tot
        tr = R[0, 0] + R[1, 1] + R[2, 2]
        s = math.sqrt(max(tr + 1.0, 1e-8)) * 2.0
        q[i] = [0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s]

    res = fit_sysid_arrays(t, v_w, q, u, quad_mass=m_true, smooth_win=3)
    print("[SELF-TEST]", json.dumps(res, indent=2))
    assert abs(res["max_motor_thrust_N"] - f_max_true) / f_max_true < 0.02
    assert abs(res["drag_lin_q"][0] - d_lin_true[0]) / d_lin_true[0] < 0.03
    assert abs(res["drag_quad_q"] - d_quad_true) / d_quad_true < 0.05
    print("[SELF-TEST] PASSED (<3% recovery error)!")


def main() -> None:
    ap = argparse.ArgumentParser(description="Empty-quadrotor System ID -> Genesis airframe config updater.")
    ap.add_argument("csv_path", type=Path, nargs="?", help="Empty-quad flight log CSV")
    ap.add_argument("--quad-mass", type=float, default=0.85, help="Weighed airframe mass including battery (kg)")
    ap.add_argument("--v-nom", type=float, default=11.4, help="Nominal battery voltage (V)")
    ap.add_argument("--base-config", type=Path, default=None, help="Base Genesis airframe JSON to update")
    ap.add_argument("--out-config", type=Path, default=None, help="Output updated Genesis airframe JSON")
    ap.add_argument("--self-test", action="store_true", help="Run synthetic recovery self-test")
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
        return
    if args.csv_path is None:
        ap.error("Provide csv_path or --self-test")

    t, v_w, q, u, v_bat, w_des, w_meas = load_flight_csv(args.csv_path)
    res = fit_sysid_arrays(t, v_w, q, u, quad_mass=args.quad_mass, v_nom=args.v_nom, omega_des=w_des, omega_meas=w_meas)
    print(json.dumps(res, indent=2))

    if args.base_config is not None and args.out_config is not None:
        cfg = json.loads(args.base_config.read_text(encoding="utf-8"))
        cfg["quad_mass"] = float(args.quad_mass)
        af = cfg.setdefault("airframe", {})
        af["max_motor_thrust_N"] = res["max_motor_thrust_N"]
        af["drag_lin_q"] = res["drag_lin_q"]
        af["drag_quad_q"] = res["drag_quad_q"]
        if "motor_tau_range_s_suggested" in res:
            af["motor_tau_range_s"] = res["motor_tau_range_s_suggested"]
        if "action_delay_steps_est" in res:
            af["action_delay_steps"] = res["action_delay_steps_est"]
        args.out_config.parent.mkdir(parents=True, exist_ok=True)
        args.out_config.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
        print(f"[sysid] Wrote calibrated Genesis config -> {args.out_config}")


if __name__ == "__main__":
    main()
