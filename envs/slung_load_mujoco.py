"""Independent MuJoCo RK4 slung-load quadrotor environment for cross-engine physics audit & Sim-to-Sim.

Supports two exact unilateral cable modes:
  - "native_tendon": MuJoCo native inextensible unilateral spatial tendon
      limited="true" range="0.0 L" stiffness="0" damping="0"
      (ZERO force and ZERO damping when slack r < L; true constraint solver tension when taut).
  - "kv_match": Explicit unilateral Kelvin-Voigt cable force applied in world frame ONLY when r > L,
      matching Genesis SlungLoadEnv/RealisticSlungEnv 1-to-1 for cross-engine dynamics verification.

Also supports optional Realistic 5-effect Sim-to-Real physics (hook offset, 400 Hz motor lag,
1-step action latency, body-frame induced rotor drag + quadratic aero drag + wind, thrust eff, obs noise).
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import mujoco
import numpy as np
import torch

from envs.slung_load import slung_reference, swing_metrics_from_cable


def _build_mj_xml(cfg: dict, hook_offset_m: float, use_native_tendon: bool) -> str:
    dt_phys = float(cfg["dt"]) / int(cfg["substeps"])
    g = float(cfg["gravity"])
    m_q = float(cfg["quad_mass"])
    m_p0 = float(cfg["nominal_payload_mass"])
    L = float(cfg["cable_length"])
    tendon_block = (
        f"""
  <tendon>
    <spatial name="cable" limited="true" range="0.0 {L:.6f}" stiffness="0" damping="0" solreflimit="0.005 1.0">
      <site site="hook"/>
      <site site="load_site"/>
    </spatial>
  </tendon>"""
        if use_native_tendon
        else ""
    )
    return f"""
<mujoco model="slung_quadrotor">
  <option timestep="{dt_phys:.8f}" gravity="0 0 -{g:.6f}" integrator="RK4"/>
  <worldbody>
    <body name="drone" pos="0 0 {1.0 + L + hook_offset_m:.6f}">
      <freejoint name="drone_jnt"/>
      <inertial pos="0 0 0" mass="{m_q:.6f}" diaginertia="0.02 0.02 0.035"/>
      <geom type="box" size="0.12 0.12 0.025" contype="0" conaffinity="0"/>
      <site name="hook" pos="0 0 {-hook_offset_m:.6f}" size="0.01"/>
    </body>
    <body name="payload" pos="0 0 1.0">
      <freejoint name="payload_jnt"/>
      <inertial pos="0 0 0" mass="{m_p0:.6f}" diaginertia="0.0002 0.0002 0.0002"/>
      <geom type="sphere" size="0.04" contype="0" conaffinity="0"/>
      <site name="load_site" pos="0 0 0" size="0.01"/>
    </body>
  </worldbody>{tendon_block}
</mujoco>
"""


class MuJoCoSlungEnv:
    """Independent MuJoCo RK4 slung-load simulator (Clean or Realistic, native tendon or KV match)."""

    def __init__(
        self,
        cfg: dict,
        device: torch.device | str = "cuda:0",
        yaw_rad: float = 0.0,
        cable_mode: str = "native_tendon",
        realistic: bool = False,
        hook_offset_m: float = 0.05,
        action_delay_steps: int = 1,
        motor_tau: float = 0.030,
        thrust_eff: float = 1.0,
        wind_xy: Tuple[float, float] = (0.0, 0.0),
        enable_obs_noise: bool = False,
        seed: int = 0,
    ):
        if cable_mode not in ("native_tendon", "kv_match"):
            raise ValueError(f"Unknown cable_mode: {cable_mode}")
        self.cfg = cfg
        self.device = torch.device(device)
        self.dt = float(cfg["dt"])
        self.substeps = int(cfg["substeps"])
        self.dt_phys = self.dt / self.substeps
        self.L = float(cfg["cable_length"])
        self.k_c = float(cfg["cable_stiffness"])
        self.c_c = float(cfg["cable_damping"])
        self.g = float(cfg["gravity"])
        self.m_q = float(cfg["quad_mass"])
        self.m_nom = self.m_q + float(cfg["nominal_payload_mass"])
        self.act_low = np.array(cfg["action"]["low"], dtype=np.float64)
        self.act_high = np.array(cfg["action"]["high"], dtype=np.float64)
        self.max_delta = float(cfg["action"]["max_delta_per_step"])
        self.motor_max_delta = float(cfg["action"]["motor_max_delta_per_step"])
        self.yaw_rad = float(yaw_rad)
        self.cable_mode = cable_mode
        self.realistic = bool(realistic)
        self.hook_offset_m = float(hook_offset_m) if self.realistic else 0.0
        self.action_delay_steps = int(action_delay_steps) if self.realistic else 0
        self.motor_tau = float(motor_tau)
        self.thrust_eff = float(thrust_eff)
        self.wind_vec = np.array([wind_xy[0], wind_xy[1], 0.0], dtype=np.float64) if self.realistic else np.zeros(3)
        self.enable_obs_noise = bool(enable_obs_noise) and self.realistic
        self.drag_lin_q = np.array([0.25, 0.25, 0.15], dtype=np.float64)
        self.drag_quad_q = 0.04
        self.drag_quad_p = 0.0024
        self.rng = np.random.default_rng(seed)

        xml = _build_mj_xml(cfg, self.hook_offset_m, use_native_tendon=(cable_mode == "native_tendon"))
        self.model = mujoco.MjModel.from_xml_string(xml)
        self.data = mujoco.MjData(self.model)
        self.drone_bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "drone")
        self.payload_bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "payload")

        d = 0.1414
        c = 0.02
        self.B = np.array([[1, 1, 1, 1], [d, d, -d, -d], [-d, d, d, -d], [c, -c, c, -c]], dtype=np.float64)
        self.B_inv = np.linalg.inv(self.B)
        self.inertia = np.array([0.02, 0.02, 0.035], dtype=np.float64)

        self.mass = float(cfg["nominal_payload_mass"])
        self.task_id = 0
        self.step_idx = 0
        self.motors = np.full(4, math.sqrt(self.m_nom * self.g / 20.0), dtype=np.float64)
        self.motor_u_phys = self.motors.copy()
        self.act_queue = np.zeros((max(self.action_delay_steps, 1), 3), dtype=np.float64)
        self.prev_action = np.zeros(3, dtype=np.float64)
        self.last_tension = self.mass * self.g
        self.last_tension_min = self.mass * self.g
        self.slack_consec = 0
        self.slack_total = 0
        self.slack_events = 0
        self.in_slack_event = False
        self.hold_steps = 0
        self.settled = False
        self.settle_step = -1
        self.failed = False

    def reset(
        self,
        mass_kg: float,
        task_id: int = 0,
        motor_tau: Optional[float] = None,
        thrust_eff: Optional[float] = None,
        wind_xy: Optional[Tuple[float, float]] = None,
        seed: Optional[int] = None,
    ) -> Dict[str, torch.Tensor]:
        mujoco.mj_resetData(self.model, self.data)
        self.mass = float(mass_kg)
        self.task_id = int(task_id)
        if motor_tau is not None:
            self.motor_tau = float(motor_tau)
        if thrust_eff is not None:
            self.thrust_eff = float(thrust_eff)
        if wind_xy is not None:
            self.wind_vec = np.array([wind_xy[0], wind_xy[1], 0.0], dtype=np.float64)
        if seed is not None:
            self.rng = np.random.default_rng(seed)

        self.model.body_mass[self.payload_bid] = self.mass
        mujoco.mj_setConst(self.model, self.data)

        task_key = "turn" if task_id == 1 else "straight"
        p_start = np.array(self.cfg["tasks"][task_key]["start_payload"], dtype=np.float64)
        stretch0 = (self.mass * self.g) / self.k_c if self.cable_mode == "kv_match" else 0.0
        pq0 = p_start.copy()
        pq0[2] += self.L + stretch0 + self.hook_offset_m
        qy = np.array([math.cos(0.5 * self.yaw_rad), 0.0, 0.0, math.sin(0.5 * self.yaw_rad)], dtype=np.float64)

        self.data.qpos[0:3] = pq0
        self.data.qpos[3:7] = qy
        self.data.qpos[7:10] = p_start
        self.data.qpos[10:14] = np.array([1.0, 0.0, 0.0, 0.0])
        self.data.qvel[:] = 0.0
        mujoco.mj_forward(self.model, self.data)

        self.step_idx = 0
        self.motors = np.full(4, math.sqrt(self.m_nom * self.g / 20.0), dtype=np.float64)
        self.motor_u_phys = self.motors.copy()
        self.act_queue = np.zeros((max(self.action_delay_steps, 1), 3), dtype=np.float64)
        self.prev_action = np.zeros(3, dtype=np.float64)
        self.last_tension = self.mass * self.g
        self.last_tension_min = self.mass * self.g
        self.slack_consec = 0
        self.slack_total = 0
        self.slack_events = 0
        self.in_slack_event = False
        self.hold_steps = 0
        self.settled = False
        self.settle_step = -1
        self.failed = False
        return self.get_state_dict()

    def _attitude_mixer(self, a_cmd: np.ndarray) -> np.ndarray:
        """Exact parity SO(3) attitude stabilizer + X-mixer using ONLY nominal mass m_nom."""
        R = self.data.xmat[self.drone_bid].reshape(3, 3)
        omega_b = self.data.qvel[3:6].copy()

        F_d = self.m_nom * np.array([a_cmd[0], a_cmd[1], a_cmd[2] + self.g])
        F_dz = max(F_d[2], 0.25 * self.m_nom * self.g)
        xy_n = max(np.linalg.norm(F_d[:2]), 1e-6)
        sc = min(1.0, F_dz / xy_n)
        F_d = np.array([F_d[0] * sc, F_d[1] * sc, F_dz])

        b3 = R[:, 2]
        T_d = float(np.clip(np.dot(F_d, b3), 1.0, 19.6))
        b3d = F_d / max(np.linalg.norm(F_d), 1e-6)
        b1c = np.array([math.cos(self.yaw_rad), math.sin(self.yaw_rad), 0.0])
        b2d = np.cross(b3d, b1c)
        b2d /= max(np.linalg.norm(b2d), 1e-6)
        b1d = np.cross(b2d, b3d)
        R_d = np.stack((b1d, b2d, b3d), axis=-1)

        err_mat = 0.5 * (R_d.T @ R - R.T @ R_d)
        e_R = np.array([err_mat[2, 1], err_mat[0, 2], err_mat[1, 0]])
        kR = np.array([1.8, 1.8, 0.5])
        kW = np.array([0.32, 0.32, 0.14])
        tau_d = -kR * e_R - kW * omega_b + np.cross(omega_b, self.inertia * omega_b)

        f_motor = self.B_inv @ np.concatenate(([T_d], tau_d))
        u_raw = np.sqrt(np.clip(f_motor, 0.0, 5.0) / 5.0)
        u_motor = np.clip(
            u_raw,
            np.clip(self.motors - self.motor_max_delta, 0.0, 1.0),
            np.clip(self.motors + self.motor_max_delta, 0.0, 1.0),
        )
        self.motors = u_motor
        return u_motor

    def step(self, a_cmd_t: torch.Tensor) -> Tuple[Dict[str, torch.Tensor], bool]:
        a_raw = a_cmd_t.detach().cpu().numpy().reshape(3).astype(np.float64)
        a_exec = np.clip(
            a_raw,
            np.maximum(self.act_low, self.prev_action - self.max_delta),
            np.minimum(self.act_high, self.prev_action + self.max_delta),
        )

        if self.action_delay_steps > 0:
            a_applied = self.act_queue[0].copy()
            if self.action_delay_steps > 1:
                self.act_queue[:-1] = self.act_queue[1:]
            self.act_queue[-1] = a_exec
        else:
            a_applied = a_exec

        u_cmd = self._attitude_mixer(a_applied)
        alpha_m = 1.0 - math.exp(-self.dt_phys / max(self.motor_tau, 1e-4)) if self.realistic else 1.0
        eff = self.thrust_eff if self.realistic else 1.0

        t_min = 1e9
        t_sum = 0.0
        for _ in range(self.substeps):
            self.motor_u_phys = np.clip(self.motor_u_phys + alpha_m * (u_cmd - self.motor_u_phys), 0.0, 1.0)
            f_exec = 5.0 * eff * (self.motor_u_phys ** 2)
            w_exec = self.B @ f_exec
            T_exec, tau_b = w_exec[0], w_exec[1:4]

            R = self.data.xmat[self.drone_bid].reshape(3, 3)
            pq = self.data.xpos[self.drone_bid]
            vq = self.data.qvel[0:3]
            omega_w = R @ self.data.qvel[3:6]
            pp = self.data.xpos[self.payload_bid]
            vp = self.data.qvel[6:9]

            F_q = R[:, 2] * T_exec
            tau_q_w = R @ tau_b
            F_p = np.zeros(3, dtype=np.float64)

            if self.cable_mode == "kv_match":
                r_hook_w = -self.hook_offset_m * R[:, 2]
                p_hook = pq + r_hook_w
                v_hook = vq + np.cross(omega_w, r_hook_w)
                d = pp - p_hook
                r = max(float(np.linalg.norm(d)), 1e-6)
                q_hat = d / r
                r_dot = float(np.dot(vp - v_hook, q_hat))
                T_c = max(self.k_c * max(r - self.L, 0.0) + self.c_c * r_dot, 0.0) if r > self.L else 0.0
                F_qc = T_c * q_hat
                F_q = F_q + F_qc
                F_p = F_p - F_qc
                tau_q_w = tau_q_w + np.cross(r_hook_w, F_qc)

            if self.realistic:
                vr_q = vq - self.wind_vec
                vr_p = vp - self.wind_vec
                vr_q_b = R.T @ vr_q
                F_q = F_q - (R @ (self.drag_lin_q * vr_q_b)) - self.drag_quad_q * np.linalg.norm(vr_q) * vr_q
                F_p = F_p - self.drag_quad_p * np.linalg.norm(vr_p) * vr_p

            self.data.xfrc_applied[:] = 0.0
            self.data.xfrc_applied[self.drone_bid, 0:3] = F_q
            self.data.xfrc_applied[self.drone_bid, 3:6] = tau_q_w
            self.data.xfrc_applied[self.payload_bid, 0:3] = F_p
            mujoco.mj_step(self.model, self.data)

            if self.cable_mode == "native_tendon":
                # Read exact unilateral tendon constraint force (0 when slack, >0 when taut)
                T_c = 0.0
                if self.data.nefc > 0:
                    for ci in range(self.data.nefc):
                        if self.data.efc_type[ci] == mujoco.mjtConstraint.mjCNSTR_LIMIT_TENDON:
                            T_c = max(T_c, abs(float(self.data.efc_force[ci])))
            t_min = min(t_min, T_c)
            t_sum += T_c

        self.last_tension = t_sum / self.substeps
        self.last_tension_min = t_min
        self.step_idx += 1
        self.prev_action = a_exec
        s = self.get_state_dict()

        acc = self.cfg["acceptance"]
        is_slack = t_min < float(acc["slack_tension_ratio"]) * self.mass * self.g
        if is_slack:
            self.slack_consec += 1
            self.slack_total += 1
            if (not self.in_slack_event) and self.slack_consec >= int(acc["slack_min_consec_steps"]):
                self.slack_events += 1
                self.in_slack_event = True
        else:
            self.slack_consec = 0
            self.in_slack_event = False
        severe_slack = (
            (self.slack_consec >= int(acc["severe_slack_single_steps"]))
            or (self.slack_total >= int(acc["severe_slack_total_steps"]))
            or (self.slack_events > int(acc["severe_slack_max_events"]))
        )

        tilt = float(torch.acos(s["drone_R"][0, 2, 2].clamp(-1.0, 1.0)).item())
        wn = float(s["drone_omega_body"][0].norm().item())
        perr_xy = float((s["payload_pos"][0, :2] - s["p_ref"][0, :2]).norm().item())
        pqz = float(s["drone_pos"][0, 2].item())
        ppz = float(s["payload_pos"][0, 2].item())
        if (
            (tilt > acc["max_tilt_rad"])
            or (wn > acc["max_omega_rps"])
            or (perr_xy > acc["corridor_xy_margin_m"])
            or (pqz < acc["z_drone_min_m"])
            or (pqz > acc["z_drone_max_m"])
            or (ppz < acc["z_payload_min_m"])
            or severe_slack
        ):
            self.failed = True

        p_goal, _, _ = slung_reference(torch.tensor([100.0], device=self.device), self.task_id, self.cfg)
        g_pos = float((s["payload_pos"] - p_goal).norm().item())
        g_vel = float(s["payload_vel"].norm().item())
        th = float(s["swing_angle"].item())
        swv = float(s["swing_vel"].item())
        if (
            (not self.failed)
            and (g_pos <= acc["settle_pos_m"])
            and (g_vel <= acc["settle_vel_mps"])
            and (th <= acc["settle_swing_rad"])
            and (swv <= acc["settle_swing_vel_rps"])
        ):
            self.hold_steps += 1
            if (not self.settled) and self.hold_steps >= int(acc["hold_steps"]):
                self.settled = True
                self.settle_step = self.step_idx - int(acc["hold_steps"]) + 1
        else:
            self.hold_steps = 0
        return s, self.failed

    def get_state_dict(self) -> Dict[str, torch.Tensor]:
        pq = torch.tensor(self.data.xpos[self.drone_bid], device=self.device, dtype=torch.float32)[None, :]
        vq = torch.tensor(self.data.qvel[0:3], device=self.device, dtype=torch.float32)[None, :]
        R = torch.tensor(self.data.xmat[self.drone_bid].reshape(3, 3), device=self.device, dtype=torch.float32)[None, :, :]
        omega_b = torch.tensor(self.data.qvel[3:6], device=self.device, dtype=torch.float32)[None, :]
        pp = torch.tensor(self.data.xpos[self.payload_bid], device=self.device, dtype=torch.float32)[None, :]
        vp = torch.tensor(self.data.qvel[6:9], device=self.device, dtype=torch.float32)[None, :]

        r_hook_w = -self.hook_offset_m * R[:, :, 2]
        omega_w = torch.einsum("bij,bj->bi", R, omega_b)
        p_hook = pq + r_hook_w
        v_hook = vq + torch.linalg.cross(omega_w, r_hook_w, dim=-1)

        d = pp - p_hook
        r = d.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        q_hat = d / r
        dv = vp - v_hook
        q_hat_dot = (dv - (dv * q_hat).sum(dim=-1, keepdim=True) * q_hat) / self.L
        th, swv = swing_metrics_from_cable(q_hat, q_hat_dot)

        t = torch.tensor([self.step_idx * self.dt], device=self.device, dtype=torch.float32)
        p_ref, v_ref, a_ref = slung_reference(t, self.task_id, self.cfg)
        return {
            "drone_pos": pq,
            "drone_vel": vq,
            "drone_R": R,
            "drone_omega_body": omega_b,
            "payload_pos": pp,
            "payload_vel": vp,
            "payload_pos_obs": p_hook + self.L * q_hat,
            "payload_vel_obs": v_hook + self.L * q_hat_dot,
            "cable_dir": q_hat,
            "cable_dir_rate": q_hat_dot,
            "cable_len": r.squeeze(-1),
            "swing_angle": th,
            "swing_vel": swv,
            "p_ref": p_ref,
            "v_ref": v_ref,
            "a_ref": a_ref,
            "prev_action": torch.tensor(self.prev_action, device=self.device, dtype=torch.float32)[None, :],
            "tension": torch.tensor([self.last_tension], device=self.device, dtype=torch.float32),
        }

    def get_noisy_state_dict(self) -> Dict[str, torch.Tensor]:
        s = self.get_state_dict()
        if not self.enable_obs_noise:
            return s
        sn = dict(s)
        def _n(sig: float) -> torch.Tensor:
            return torch.tensor(self.rng.normal(0.0, sig, size=(1, 3)), device=self.device, dtype=torch.float32)
        sn["drone_pos"] = s["drone_pos"] + _n(0.005)
        sn["drone_vel"] = s["drone_vel"] + _n(0.020)
        sn["drone_omega_body"] = s["drone_omega_body"] + _n(0.020)
        qh = s["cable_dir"] + _n(0.008)
        qh = qh / qh.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        qhd = s["cable_dir_rate"] + _n(0.050)
        qhd = qhd - (qhd * qh).sum(dim=-1, keepdim=True) * qh
        sn["cable_dir"] = qh
        sn["cable_dir_rate"] = qhd
        r_hook_w = -self.hook_offset_m * s["drone_R"][:, :, 2]
        omega_w = torch.einsum("bij,bj->bi", s["drone_R"], sn["drone_omega_body"])
        v_hook = sn["drone_vel"] + torch.linalg.cross(omega_w, r_hook_w, dim=-1)
        sn["payload_pos_obs"] = sn["drone_pos"] + r_hook_w + self.L * qh
        sn["payload_vel_obs"] = v_hook + self.L * qhd
        return sn

    def get_ref_preview(self, knot_offsets: torch.Tensor) -> torch.Tensor:
        t_cur = self.step_idx * self.dt
        t_fut = t_cur + (knot_offsets.to(self.device).float()[None, :] + 1.0) * self.dt
        p_r, v_r, a_r = slung_reference(t_fut, self.task_id, self.cfg)
        return torch.cat((p_r, v_r, a_r), dim=-1)
