#!/usr/bin/env python3
"""1:1 Genesis-matched zero-shot Gazebo Harmonic (Sim 8, DART 400 Hz) benchmark for SymVal.

Runs in system Python 3.10 with `gz.sim8` (`TestFixture`) and queries the 50 Hz
`deploy/symval_runtime.py --serve` controller over localhost TCP.

Matches `envs/slung_load_realistic.py` parameter-for-parameter:
  - Exact canonical `slung_reference()` trajectories & K=6 knot previews from `envs/slung_load.py`
  - Exact quadrotor mass (1.0 kg), inertia (0.02, 0.02, 0.035), hook offset (h = 0.05 m)
  - Exact 4-motor X-Mixer (_ARM_XY=0.1414, _KM_OVER_KF=0.02, [0, 5 N] saturation, slew 0.25)
  - Exact 400 Hz first-order motor lag tau_m, thrust efficiency eta, 1-step (20 ms) action delay
  - Exact unilateral Kelvin-Voigt cable (L = 1.0 m, k_c = 1200 N/m, c_c = 25 N*s/m, T >= 0)
  - Exact body-frame induced rotor drag ([0.25, 0.25, 0.15] + 0.04 quad) & payload drag (0.0024)
  - Exact proprioceptive observation noise & frozen `configs/slung_load.json` acceptance criteria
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

DT_CTRL = 0.02
SUBSTEPS = 8
DT_SIM = DT_CTRL / SUBSTEPS  # 0.0025 s (400 Hz)
L_CABLE = 1.0
H_HOOK = 0.05
K_CABLE = 1200.0
C_CABLE = 25.0
M_NOM = 1.35
G_ACC = 9.81
INERTIA = np.array([0.02, 0.02, 0.035], dtype=np.float64)
ARM_XY = 0.1414
KM_OVER_KF = 0.02
MAX_MOTOR_THRUST = 5.0
ACT_LOW = np.array([-5.0, -5.0, -3.5], dtype=np.float64)
ACT_HIGH = np.array([5.0, 5.0, 6.0], dtype=np.float64)
ACT_MAX_DELTA = 1.2
MOTOR_MAX_DELTA = 0.25

B_MIX = np.array(
    [
        [1.0, 1.0, 1.0, 1.0],
        [ARM_XY, ARM_XY, -ARM_XY, -ARM_XY],
        [-ARM_XY, ARM_XY, ARM_XY, -ARM_XY],
        [KM_OVER_KF, -KM_OVER_KF, KM_OVER_KF, -KM_OVER_KF],
    ],
    dtype=np.float64,
)
B_INV = np.linalg.inv(B_MIX)

# 20 paired OOD episodes: 5 canonical tasks x 4 strict OOD masses {0.08, 0.12, 0.60, 0.65} kg
PAIRED_TASKS = ["straight_ood", "turn_ood", "whip_4m_1.6s", "whip_uturn_180deg", "whip_climb_3d"]
PAIRED_CONDITIONS = [
    # (payload_mass_kg, thrust_eff_eta, motor_lag_s, wind_xy_mps)
    (0.08, 0.96, 0.030, (1.2, 0.4)),
    (0.12, 1.02, 0.028, (-1.4, 0.7)),
    (0.60, 0.94, 0.032, (1.5, -0.6)),
    (0.65, 0.98, 0.030, (1.2, 0.8)),
]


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


def inner_attitude_mixer(
    a_cmd: np.ndarray, R: np.ndarray, omega_b: np.ndarray, motors_prev: np.ndarray
) -> np.ndarray:
    """Exact NumPy mirror of envs/slung_load.py:_inner_attitude_mixer()."""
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
    tau_d = -kR * e_R - kW * omega_b + np.cross(omega_b, INERTIA * omega_b)

    wrench = np.array([T_d, tau_d[0], tau_d[1], tau_d[2]], dtype=np.float64)
    f_motor = B_INV @ wrench
    u_raw = np.sqrt(np.clip(f_motor, 0.0, MAX_MOTOR_THRUST) / MAX_MOTOR_THRUST)
    lo = np.clip(motors_prev - MOTOR_MAX_DELTA, 0.0, 1.0)
    hi = np.clip(motors_prev + MOTOR_MAX_DELTA, 0.0, 1.0)
    return np.clip(u_raw, lo, hi)


class SymValTCPClient:
    def __init__(self, host: str = "127.0.0.1", port: int = 5555):
        self.sock = socket.create_connection((host, port), timeout=30.0)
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
    task_refs: dict,
    planner: str,
    payload_mass: float,
    thrust_eff: float,
    tau_m: float,
    wind_xy: Tuple[float, float],
    seed: int = 11,
) -> dict:
    """Run one 1:1 Genesis-matched episode in Gazebo Harmonic (DART 400 Hz)."""
    stretch0 = (payload_mass * G_ACC) / K_CABLE
    quad_z0 = 1.0 + L_CABLE + H_HOOK + stretch0
    sdf_xml = (
        SDF_TEMPLATE.read_text(encoding="utf-8")
        .replace("__PAYLOAD_MASS__", f"{payload_mass:.4f}")
        .replace("__QUAD_Z__", f"{quad_z0:.5f}")
    )
    with tempfile.NamedTemporaryFile("w", suffix=".sdf", delete=False, encoding="utf-8") as tf:
        tf.write(sdf_xml)
        sdf_path = tf.name

    ep_steps = int(task_refs["episode_steps"])
    p_refs = task_refs["p_ref"]
    v_refs = task_refs["v_ref"]
    a_refs = task_refs["a_ref"]
    previews = task_refs["ref_previews"]
    rng = np.random.default_rng(seed)
    u_hov = math.sqrt(M_NOM * G_ACC / 20.0)
    alpha_m = 1.0 - math.exp(-DT_SIM / max(tau_m, 1e-4))
    wind_vec = np.array([wind_xy[0], wind_xy[1], 0.0], dtype=np.float64)

    fixture = TestFixture(sdf_path)
    st: Dict[str, object] = {
        "inited": False,
        "quad_link": None,
        "load_link": None,
        "substep": 0,
        "prev_a_exec": np.zeros(3),
        "a_queue": [np.zeros(3)],  # 1-step (20 ms) actuation delay
        "motors_cmd": np.full(4, u_hov, dtype=np.float64),
        "motors_phys": np.full(4, u_hov, dtype=np.float64),
        "crashed": False,
        "latencies_ms": [],
        "pos_errs": [],
        "swing_degs": [],
        "slack_steps": 0,
        "hold_steps": 0,
        "settled": False,
        "settle_time_s": None,
    }

    def on_pre_update(info, ecm):
        if not st["inited"]:
            w_ent = world_entity(ecm)
            world = World(w_ent)
            ql = Link(Model(world.model_by_name(ecm, "quadrotor")).link_by_name(ecm, "base_link"))
            pl = Link(Model(world.model_by_name(ecm, "payload")).link_by_name(ecm, "payload_link"))
            ql.enable_velocity_checks(ecm, True)
            pl.enable_velocity_checks(ecm, True)
            st["quad_link"] = ql
            st["load_link"] = pl
            st["inited"] = True

        ql: Link = st["quad_link"]
        pl: Link = st["load_link"]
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
        substep = int(st["substep"])

        # 50 Hz outer-loop control
        if substep % SUBSTEPS == 0:
            k_step = min(substep // SUBSTEPS, ep_steps)
            p_ref = np.asarray(p_refs[k_step], dtype=np.float64)
            v_ref = np.asarray(v_refs[k_step], dtype=np.float64)
            a_ref = np.asarray(a_refs[k_step], dtype=np.float64)

            # Match RealisticSlungEnv.get_noisy_state_dict()
            pq_n = pq + 0.005 * rng.standard_normal(3)
            vq_n = vq + 0.020 * rng.standard_normal(3)
            wb_n = omega_b + 0.020 * rng.standard_normal(3)
            pp_n = pp + 0.008 * rng.standard_normal(3)
            vp_n = vp + 0.050 * rng.standard_normal(3)

            obs = {
                "quad_pos": pq_n.tolist(),
                "quad_vel": vq_n.tolist(),
                "quad_quat": qq.tolist(),
                "quad_omega": wb_n.tolist(),
                "omega_in_world": False,
                "payload_pos": pp_n.tolist(),
                "payload_vel": vp_n.tolist(),
                "p_ref": p_ref.tolist(),
                "v_ref": v_ref.tolist(),
                "a_ref": a_ref.tolist(),
                "yaw_ref": 0.0,
            }
            if substep == 0:
                client.call({"cmd": "reset", "planner": planner, "obs": obs, "seed": seed})
            resp = client.call({"cmd": "step", "obs": obs, "ref_preview": previews[k_step]})
            a_raw = np.asarray(resp["a_des"], dtype=np.float64)
            st["latencies_ms"].append(float(resp["latency_ms"]))

            # Exact action box + slew clamp + 1-step (20 ms) actuation delay
            lo_a = np.maximum(ACT_LOW, st["prev_a_exec"] - ACT_MAX_DELTA)
            hi_a = np.minimum(ACT_HIGH, st["prev_a_exec"] + ACT_MAX_DELTA)
            a_exec = np.clip(a_raw, lo_a, hi_a)
            st["prev_a_exec"] = a_exec
            a_applied = st["a_queue"].pop(0)
            st["a_queue"].append(a_exec)
            st["motors_cmd"] = inner_attitude_mixer(a_applied, R, omega_b, st["motors_cmd"])

            # Exact acceptance criteria from configs/slung_load.json
            r_hook_w = -H_HOOK * R[:, 2]
            p_hook = pq + r_hook_w
            v_hook = vq + np.cross(ww, r_hook_w)
            d_hp = pp - p_hook
            q_hat = d_hp / max(float(np.linalg.norm(d_hp)), 1e-6)
            dv = vp - v_hook
            q_hat_dot = (dv - np.dot(dv, q_hat) * q_hat) / L_CABLE
            swing_rad = math.acos(float(np.clip(-q_hat[2], -1.0, 1.0)))
            swing_vel = float(np.linalg.norm(np.cross(q_hat, q_hat_dot)))
            tilt_rad = math.acos(float(np.clip(R[2, 2], -1.0, 1.0)))
            pos_err = float(np.linalg.norm(pp - p_ref))
            vel_err = float(np.linalg.norm(vp - v_ref))

            st["pos_errs"].append(pos_err)
            st["swing_degs"].append(math.degrees(swing_rad))

            if (
                pq[2] < 0.5
                or pq[2] > 4.5
                or pp[2] < 0.15
                or tilt_rad > 1.3089969
                or float(np.linalg.norm(omega_b)) > 15.0
            ):
                st["crashed"] = True
            if (
                pos_err <= 0.15
                and vel_err <= 0.15
                and swing_rad <= 0.08726646
                and swing_vel <= 0.25
            ):
                st["hold_steps"] += 1
                if st["hold_steps"] >= 50 and not st["settled"]:
                    st["settled"] = True
                    st["settle_time_s"] = round(k_step * DT_CTRL, 2)
            else:
                st["hold_steps"] = 0

        # 400 Hz motor lag + 4-motor X-Mixer wrench with thrust efficiency eta
        u_phys = st["motors_phys"] + alpha_m * (st["motors_cmd"] - st["motors_phys"])
        st["motors_phys"] = np.clip(u_phys, 0.0, 1.0)
        f_eff = MAX_MOTOR_THRUST * (st["motors_phys"] ** 2) * thrust_eff
        wrench_b = B_MIX @ f_eff
        F_prop_w = wrench_b[0] * R[:, 2]
        tau_prop_w = R @ wrench_b[1:4]

        # 400 Hz unilateral Kelvin-Voigt cable (k_c=1200, c_c=25) + 5 cm hook torque
        r_hook_w = -H_HOOK * R[:, 2]
        p_hook = pq + r_hook_w
        v_hook = vq + np.cross(ww, r_hook_w)
        diff = pp - p_hook
        dist = float(np.linalg.norm(diff))
        q_c = diff / max(dist, 1e-6)
        if dist > L_CABLE:
            r_dot = float(np.dot(vp - v_hook, q_c))
            T = max(0.0, K_CABLE * (dist - L_CABLE) + C_CABLE * r_dot)
        else:
            T = 0.0
            st["slack_steps"] += 1
        F_q_cable = T * q_c
        F_p_cable = -T * q_c
        tau_hook_w = np.cross(r_hook_w, F_q_cable)

        # 400 Hz body-frame induced rotor drag + payload sphere drag
        vr_q = vq - wind_vec
        vr_p = vp - wind_vec
        vr_q_b = R.T @ vr_q
        F_drag_q = -R @ (np.array([0.25, 0.25, 0.15]) * vr_q_b) - 0.04 * float(np.linalg.norm(vr_q)) * vr_q
        F_drag_p = -0.0024 * float(np.linalg.norm(vr_p)) * vr_p

        ql.add_world_wrench(ecm, Vector3d(*(F_prop_w + F_q_cable + F_drag_q)), Vector3d(*(tau_prop_w + tau_hook_w)))
        pl.add_world_force(ecm, Vector3d(*(F_p_cable + F_drag_p)))
        st["substep"] = substep + 1

    fixture.on_pre_update(on_pre_update)
    fixture.finalize()
    total_substeps = ep_steps * SUBSTEPS
    fixture.server().run(True, total_substeps, False)
    Path(sdf_path).unlink(missing_ok=True)

    errs = np.asarray(st["pos_errs"], dtype=np.float64)
    swings = np.asarray(st["swing_degs"], dtype=np.float64)
    lats = np.asarray(st["latencies_ms"], dtype=np.float64)
    return {
        "task": task,
        "planner": planner,
        "payload_mass_kg": payload_mass,
        "thrust_eff": thrust_eff,
        "tau_m_s": tau_m,
        "wind_xy_mps": list(wind_xy),
        "success": bool(st["settled"] and not st["crashed"]),
        "crashed": bool(st["crashed"]),
        "settle_time_s": st["settle_time_s"],
        "rmse_m": round(float(np.sqrt(np.mean(errs**2))), 4),
        "final_err_m": round(float(errs[-1]), 4),
        "max_swing_deg": round(float(np.max(swings)), 2),
        "slack_frac_pct": round(100.0 * st["slack_steps"] / max(total_substeps, 1), 2),
        "ctrl_latency_p50_ms": round(float(np.median(lats)), 2),
        "ctrl_latency_p95_ms": round(float(np.percentile(lats, 95)), 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="1:1 Genesis-matched Gazebo Harmonic (Sim 8) benchmark")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=5555)
    ap.add_argument("--out", default=str(REPO_ROOT / "runs/v2_full/gazebo_sim_results.json"))
    args = ap.parse_args()

    client = SymValTCPClient(args.host, args.port)
    results = []
    try:
        for task in PAIRED_TASKS:
            task_refs = client.call({"cmd": "get_task_refs", "task": task})
            for idx, (mp, eta, tau_m, wind) in enumerate(PAIRED_CONDITIONS):
                for planner in ("lqr_flat", "cem"):
                    res = run_gazebo_episode(
                        client, task, task_refs, planner, mp, eta, tau_m, wind, seed=11 + idx
                    )
                    results.append(res)
                    print(
                        f"[Gazebo DART] {task:18s} mp={mp:.2f} eta={eta:.2f} | {planner:8s} | "
                        f"succ={str(res['success']):5s} crash={str(res['crashed']):5s} "
                        f"rmse={res['rmse_m']:.3f}m max_sw={res['max_swing_deg']:5.1f}deg "
                        f"lat={res['ctrl_latency_p50_ms']:.2f}ms",
                        flush=True,
                    )
    finally:
        try:
            client.call({"cmd": "shutdown"})
        except Exception:
            pass
        client.close()

    # Summarize per-task & overall
    summary_by_planner = {}
    for pl in ("lqr_flat", "cem"):
        sub = [r for r in results if r["planner"] == pl]
        summary_by_planner[pl] = {
            "overall_succ_pct": round(100.0 * sum(r["success"] for r in sub) / len(sub), 1),
            "overall_crash_pct": round(100.0 * sum(r["crashed"] for r in sub) / len(sub), 1),
            "mean_rmse_m": round(float(np.mean([r["rmse_m"] for r in sub])), 4),
            "mean_max_swing_deg": round(float(np.mean([r["max_swing_deg"] for r in sub])), 2),
            "per_task_succ_pct": {
                t: round(
                    100.0
                    * sum(r["success"] for r in sub if r["task"] == t)
                    / max(sum(1 for r in sub if r["task"] == t), 1),
                    1,
                )
                for t in PAIRED_TASKS
            },
        }
    print("\n=== GAZEBO SIM 8 (DART 400 Hz) 20-EPISODE SUMMARY ===", flush=True)
    print(json.dumps(summary_by_planner, indent=2), flush=True)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(
            {
                "simulator": "Gazebo Sim 8.15.0 (Harmonic, DART 400 Hz, 1:1 Genesis physics)",
                "control_rate_hz": 50,
                "summary": summary_by_planner,
                "episodes": results,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"[saved] {out_path}", flush=True)


if __name__ == "__main__":
    main()
