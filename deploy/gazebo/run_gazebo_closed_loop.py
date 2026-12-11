#!/usr/bin/env python3
"""Zero-shot closed-loop Gazebo Harmonic (Sim 8, DART 400 Hz) validation for SymVal.

Runs in system Python 3.10 with `gz.sim8` (`TestFixture`) and communicates with the
50 Hz `deploy/symval_runtime.py --serve` controller over localhost TCP (<0.1 ms IPC).

Physics modeled inside Gazebo Harmonic DART (400 Hz substeps):
  - Rigid-body 1.0 kg quadrotor + unknown-mass suspended payload in DART
  - Axial under-belly hook offset h = 0.05 m injecting swing-coupled attitude torque
  - Strictly unilateral cable tension T >= 0 (active only when ||p_p - p_h|| >= L = 1.0 m)
  - 400 Hz SO(3) attitude stabilizer + first-order motor lag (tau_m = 30 ms) + 20 ms delay
  - Aerodynamic wind drag on quadrotor & payload
"""
from __future__ import annotations

import argparse
import json
import math
import socket
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from gz.math7 import Vector3d
from gz.sim8 import Link, Model, TestFixture, World, world_entity

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
SDF_TEMPLATE = Path(__file__).resolve().parent / "symval_slung_load.sdf"

# Reference trajectory generator (exact NumPy mirror of envs/slung_load.py canonical tasks)
KNOT_INDICES = np.array([0, 6, 14, 26, 42, 63], dtype=np.int32)
DT_CTRL = 0.02
SUBSTEPS = 8
DT_SIM = DT_CTRL / SUBSTEPS  # 0.0025 s (400 Hz)
L_CABLE = 1.0
H_HOOK = 0.05
M_NOM = 1.35
G_ACC = 9.81
INERTIA = np.array([0.008, 0.008, 0.015], dtype=np.float64)


def min_jerk(tau: float) -> Tuple[float, float, float]:
    """Smooth 5th-order minimum-jerk profile s(tau), s'(tau), s''(tau) for tau in [0, 1]."""
    if tau <= 0.0:
        return 0.0, 0.0, 0.0
    if tau >= 1.0:
        return 1.0, 0.0, 0.0
    s = 10 * tau**3 - 15 * tau**4 + 6 * tau**5
    ds = 30 * tau**2 - 60 * tau**3 + 30 * tau**4
    dds = 60 * tau - 180 * tau**2 + 120 * tau**3
    return s, ds, dds


def task_reference(t: float, task: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Payload reference (p_ref, v_ref, a_ref) starting at (0, 0, 1.45)."""
    p0 = np.array([0.0, 0.0, 1.45], dtype=np.float64)
    if task == "straight":
        T = 2.6
        s, ds, dds = min_jerk(t / T)
        disp = np.array([3.5, 0.0, 0.0])
        return p0 + s * disp, (ds / T) * disp, (dds / (T * T)) * disp
    if task == "turn_90":
        T1, T2 = 1.8, 1.8
        if t < T1:
            s, ds, dds = min_jerk(t / T1)
            d1 = np.array([2.2, 0.0, 0.0])
            return p0 + s * d1, (ds / T1) * d1, (dds / (T1 * T1)) * d1
        s, ds, dds = min_jerk((t - T1) / T2)
        d2 = np.array([0.0, 2.2, 0.0])
        return p0 + np.array([2.2, 0.0, 0.0]) + s * d2, (ds / T2) * d2, (dds / (T2 * T2)) * d2
    if task == "uturn_180":
        # Outbound +1.25 m in 1.2 s, immediate reversal back to 0.0 m in 1.4 s
        T1, T2 = 1.2, 1.4
        if t < T1:
            s, ds, dds = min_jerk(t / T1)
            d1 = np.array([1.25, 0.0, 0.0])
            return p0 + s * d1, (ds / T1) * d1, (dds / (T1 * T1)) * d1
        s, ds, dds = min_jerk((t - T1) / T2)
        d2 = np.array([-1.25, 0.0, 0.0])
        return p0 + np.array([1.25, 0.0, 0.0]) + s * d2, (ds / T2) * d2, (dds / (T2 * T2)) * d2
    raise ValueError(f"Unknown task: {task}")


def ref_preview_knots(t: float, task: str) -> List[List[float]]:
    rows = []
    for k in KNOT_INDICES:
        p, v, a = task_reference(t + float(k) * DT_CTRL, task)
        rows.append(np.concatenate((p, v, a)).tolist())
    return rows


def quat_wxyz_to_rotmat(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q / max(float(np.linalg.norm(q)), 1e-8)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def so3_inner_loop(a_cmd: np.ndarray, R: np.ndarray, omega_b: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Exact 400 Hz SO(3) attitude controller returning (F_world, tau_world)."""
    F_d = M_NOM * np.array([a_cmd[0], a_cmd[1], a_cmd[2] + G_ACC], dtype=np.float64)
    F_dz = max(float(F_d[2]), 0.25 * M_NOM * G_ACC)
    xy_norm = float(np.linalg.norm(F_d[:2]))
    if xy_norm > F_dz:
        F_d[:2] *= F_dz / max(xy_norm, 1e-6)
    F_d[2] = F_dz

    b3 = R[:, 2]
    T_d = float(np.clip(np.dot(F_d, b3), 1.0, 19.6))

    b3d = F_d / max(float(np.linalg.norm(F_d)), 1e-6)
    b1c = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    b2d = np.cross(b3d, b1c)
    b2d /= max(float(np.linalg.norm(b2d)), 1e-6)
    b1d = np.cross(b2d, b3d)
    R_d = np.stack((b1d, b2d, b3d), axis=-1)

    err_mat = 0.5 * (R_d.T @ R - R.T @ R_d)
    e_R = np.array([err_mat[2, 1], err_mat[0, 2], err_mat[1, 0]], dtype=np.float64)
    kR = np.array([1.8, 1.8, 0.5])
    kW = np.array([0.32, 0.32, 0.14])
    tau_b = -kR * e_R - kW * omega_b + np.cross(omega_b, INERTIA * omega_b)
    tau_b = np.clip(tau_b, -1.5, 1.5)
    return T_d * b3, R @ tau_b


class SymValTCPClient:
    def __init__(self, host: str = "127.0.0.1", port: int = 5555):
        self.sock = socket.create_connection((host, port), timeout=15.0)
        self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.f_in = self.sock.makefile("r", encoding="utf-8")
        self.f_out = self.sock.makefile("w", encoding="utf-8")

    def call(self, payload: dict) -> dict:
        self.f_out.write(json.dumps(payload) + "\n")
        self.f_out.flush()
        return json.loads(self.f_in.readline())

    def close(self) -> None:
        self.f_in.close()
        self.f_out.close()
        self.sock.close()


def run_gazebo_episode(
    client: SymValTCPClient,
    task: str,
    planner: str,
    payload_mass: float,
    wind_xy: Tuple[float, float] = (0.0, 0.0),
    duration_s: float = 6.5,
    tau_m: float = 0.030,
) -> dict:
    """Run one complete closed-loop Gazebo Harmonic (DART 400 Hz) episode."""
    sdf_xml = SDF_TEMPLATE.read_text(encoding="utf-8").replace("__PAYLOAD_MASS__", f"{payload_mass:.4f}")
    with tempfile.NamedTemporaryFile("w", suffix=".sdf", delete=False, encoding="utf-8") as tf:
        tf.write(sdf_xml)
        sdf_path = tf.name

    fixture = TestFixture(sdf_path)
    state_cache: Dict[str, object] = {
        "inited": False,
        "quad_link": None,
        "load_link": None,
        "substep": 0,
        "a_cmd_delayed": np.zeros(3),
        "a_cmd_queue": [np.zeros(3)],  # 1-step (20 ms) actuation delay
        "F_filt": np.array([0.0, 0.0, (1.0 + payload_mass) * G_ACC]),
        "tau_filt": np.zeros(3),
        "crashed": False,
        "latencies_ms": [],
        "pos_errs": [],
        "swing_degs": [],
        "tensions": [],
        "slack_steps": 0,
        "settle_streak": 0,
        "settled": False,
        "settle_time_s": None,
    }
    wind_vec = np.array([wind_xy[0], wind_xy[1], 0.0], dtype=np.float64)
    alpha_lag = DT_SIM / max(tau_m + DT_SIM, 1e-6)

    def on_pre_update(info, ecm):
        if not state_cache["inited"]:
            w_ent = world_entity(ecm)
            world = World(w_ent)
            q_model = Model(world.model_by_name(ecm, "quadrotor"))
            p_model = Model(world.model_by_name(ecm, "payload"))
            ql = Link(q_model.link_by_name(ecm, "base_link"))
            pl = Link(p_model.link_by_name(ecm, "payload_link"))
            ql.enable_velocity_checks(ecm, True)
            pl.enable_velocity_checks(ecm, True)
            state_cache["quad_link"] = ql
            state_cache["load_link"] = pl
            state_cache["inited"] = True

        ql: Link = state_cache["quad_link"]
        pl: Link = state_cache["load_link"]
        q_pose = ql.world_pose(ecm)
        p_pose = pl.world_pose(ecm)
        qv = ql.world_linear_velocity(ecm)
        qw = ql.world_angular_velocity(ecm)
        pv = pl.world_linear_velocity(ecm)

        pq = np.array([q_pose.pos().x(), q_pose.pos().y(), q_pose.pos().z()], dtype=np.float64)
        qq = np.array([q_pose.rot().w(), q_pose.rot().x(), q_pose.rot().y(), q_pose.rot().z()], dtype=np.float64)
        vq = np.array([qv.x(), qv.y(), qv.z()], dtype=np.float64) if qv is not None else np.zeros(3)
        ww = np.array([qw.x(), qw.y(), qw.z()], dtype=np.float64) if qw is not None else np.zeros(3)
        pp = np.array([p_pose.pos().x(), p_pose.pos().y(), p_pose.pos().z()], dtype=np.float64)
        vp = np.array([pv.x(), pv.y(), pv.z()], dtype=np.float64) if pv is not None else np.zeros(3)

        R = quat_wxyz_to_rotmat(qq)
        omega_b = R.T @ ww
        substep = int(state_cache["substep"])
        t_now = substep * DT_SIM

        # 50 Hz outer-loop control call
        if substep % SUBSTEPS == 0:
            p_ref, v_ref, a_ref = task_reference(t_now, task)
            obs = {
                "quad_pos": pq.tolist(),
                "quad_vel": vq.tolist(),
                "quad_quat": qq.tolist(),
                "quad_omega": ww.tolist(),
                "omega_in_world": True,
                "payload_pos": pp.tolist(),
                "payload_vel": vp.tolist(),
                "p_ref": p_ref.tolist(),
                "v_ref": v_ref.tolist(),
                "a_ref": a_ref.tolist(),
                "yaw_ref": 0.0,
            }
            if substep == 0:
                client.call({"cmd": "reset", "planner": planner, "obs": obs})
            resp = client.call({"cmd": "step", "obs": obs, "ref_preview": ref_preview_knots(t_now, task)})
            a_new = np.asarray(resp["a_des"], dtype=np.float64)
            state_cache["latencies_ms"].append(float(resp["latency_ms"]))
            state_cache["a_cmd_delayed"] = state_cache["a_cmd_queue"].pop(0)
            state_cache["a_cmd_queue"].append(a_new)

            # Metrics
            d_qp = pp - pq
            q_hat = d_qp / max(float(np.linalg.norm(d_qp)), 1e-6)
            swing_deg = math.degrees(math.acos(float(np.clip(-q_hat[2], -1.0, 1.0))))
            pos_err = float(np.linalg.norm(pp - p_ref))
            vel_err = float(np.linalg.norm(vp - v_ref))
            state_cache["pos_errs"].append(pos_err)
            state_cache["swing_degs"].append(swing_deg)
            if pq[2] < 0.25 or pp[2] < 0.08 or swing_deg > 85.0:
                state_cache["crashed"] = True
            if pos_err <= 0.15 and vel_err <= 0.15 and swing_deg <= 5.0 and t_now >= 2.4:
                state_cache["settle_streak"] += 1
                if state_cache["settle_streak"] >= 50 and not state_cache["settled"]:
                    state_cache["settled"] = True
                    state_cache["settle_time_s"] = round(t_now, 2)
            else:
                state_cache["settle_streak"] = 0

        # 400 Hz inner attitude loop + first-order motor lag
        F_des, tau_des = so3_inner_loop(state_cache["a_cmd_delayed"], R, omega_b)
        state_cache["F_filt"] = (1.0 - alpha_lag) * state_cache["F_filt"] + alpha_lag * F_des
        state_cache["tau_filt"] = (1.0 - alpha_lag) * state_cache["tau_filt"] + alpha_lag * tau_des

        # Unilateral cable tension T >= 0 + under-belly hook torque (h = 0.05 m)
        r_hook_w = R @ np.array([0.0, 0.0, -H_HOOK])
        p_hook = pq + r_hook_w
        v_hook = vq + np.cross(ww, r_hook_w)
        diff = pp - p_hook
        dist = float(np.linalg.norm(diff))
        q_c = diff / max(dist, 1e-6)
        stretch = dist - L_CABLE
        if stretch > 0.0:
            v_rel = float(np.dot(vp - v_hook, q_c))
            T = max(0.0, 2500.0 * stretch + 18.0 * v_rel)
        else:
            T = 0.0
            state_cache["slack_steps"] += 1
        state_cache["tensions"].append(T)
        F_cable_on_quad = T * q_c
        F_cable_on_load = -T * q_c
        tau_hook = np.cross(r_hook_w, F_cable_on_quad)

        # Real aerodynamic drag matching envs/slung_load_realistic.py (r = 5 cm payload sphere)
        v_rel_q = vq - wind_vec
        v_rel_p = vp - wind_vec
        F_drag_q = -np.array([0.25, 0.25, 0.15]) * v_rel_q - 0.04 * float(np.linalg.norm(v_rel_q)) * v_rel_q
        F_drag_p = -0.0024 * float(np.linalg.norm(v_rel_p)) * v_rel_p

        F_q_tot = state_cache["F_filt"] + F_cable_on_quad + F_drag_q
        tau_q_tot = state_cache["tau_filt"] + tau_hook
        F_p_tot = F_cable_on_load + F_drag_p

        ql.add_world_wrench(ecm, Vector3d(*F_q_tot), Vector3d(*tau_q_tot))
        pl.add_world_force(ecm, Vector3d(*F_p_tot))
        state_cache["substep"] = substep + 1

    fixture.on_pre_update(on_pre_update)
    fixture.finalize()

    total_substeps = int(round(duration_s / DT_SIM))
    fixture.server().run(True, total_substeps, False)
    Path(sdf_path).unlink(missing_ok=True)

    errs = np.asarray(state_cache["pos_errs"], dtype=np.float64)
    swings = np.asarray(state_cache["swing_degs"], dtype=np.float64)
    lats = np.asarray(state_cache["latencies_ms"], dtype=np.float64)
    return {
        "task": task,
        "planner": planner,
        "payload_mass_kg": payload_mass,
        "wind_xy_mps": list(wind_xy),
        "success": bool(state_cache["settled"] and not state_cache["crashed"]),
        "crashed": bool(state_cache["crashed"]),
        "settle_time_s": state_cache["settle_time_s"],
        "rmse_m": round(float(np.sqrt(np.mean(errs**2))), 4),
        "final_err_m": round(float(errs[-1]), 4),
        "max_swing_deg": round(float(np.max(swings)), 2),
        "final_swing_deg": round(float(swings[-1]), 2),
        "slack_frac_pct": round(100.0 * state_cache["slack_steps"] / max(total_substeps, 1), 2),
        "ctrl_latency_p50_ms": round(float(np.median(lats)), 2),
        "ctrl_latency_p95_ms": round(float(np.percentile(lats, 95)), 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Zero-shot Gazebo Harmonic (Sim 8) closed-loop validation")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=5555)
    ap.add_argument("--out", default=str(REPO_ROOT / "runs/v2_full/gazebo_sim_results.json"))
    args = ap.parse_args()

    scenarios = [
        ("straight", 0.52, (1.5, 0.5)),
        ("straight", 0.60, (1.8, -0.8)),
        ("turn_90", 0.52, (1.2, 1.0)),
        ("turn_90", 0.12, (-1.5, 0.8)),
        ("uturn_180", 0.52, (1.5, 0.0)),
        ("uturn_180", 0.60, (1.2, 0.6)),
    ]

    client = SymValTCPClient(args.host, args.port)
    results = []
    try:
        for task, mp, wind in scenarios:
            for planner in ("lqr_flat", "cem"):
                t0 = time.perf_counter()
                res = run_gazebo_episode(client, task, planner, mp, wind)
                wall = time.perf_counter() - t0
                results.append(res)
                print(
                    f"[Gazebo Sim 8 DART] {task:10s} mp={mp:.2f}kg wind={wind} | {planner:8s} | "
                    f"succ={str(res['success']):5s} rmse={res['rmse_m']:.3f}m final={res['final_err_m']:.3f}m "
                    f"max_sw={res['max_swing_deg']:5.1f}deg lat={res['ctrl_latency_p50_ms']:.2f}ms ({wall:.1f}s)",
                    flush=True,
                )
    finally:
        try:
            client.call({"cmd": "shutdown"})
        except Exception:
            pass
        client.close()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    summary = {
        "simulator": "Gazebo Sim 8.15.0 (Harmonic, DART 400 Hz)",
        "control_rate_hz": 50,
        "scenarios": results,
    }
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[saved] {out_path}", flush=True)


if __name__ == "__main__":
    main()
