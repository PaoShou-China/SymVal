#!/usr/bin/env python3
"""Standalone 50 Hz SymVal deployment runtime and lightweight localhost TCP inference server.

Supports:
  - Direct Python API (SymValDeployController) for in-process deployment or ROS 2 nodes.
  - Lightweight TCP JSON-lines server (--serve) for cross-environment bridges (e.g., Gazebo Sim 8
    on system Python 3.10 talking to PyTorch CUDA in conda Python 3.12, <0.1 ms localhost latency).
  - Planners: 'lqr_flat' (baseline chassis), 'mppi', 'hybrid' (CEM-MPPI), and 'cem'.
  - Zero-retraining Froude scaling when cable_length != L_0 (1.0 m).
"""
from __future__ import annotations

import argparse
import json
import math
import socket
import sys
import time
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from envs.slung_load import load_slung_config, slung_reference, swing_metrics_from_cable
from mbrl.scenarios import make_canonical_eval_cfg
from mbrl.minimal_v2 import (
    CrossAttnSequenceValueNet,
    MinimalResidualMPPI,
    NominalLQRFlatnessController,
    ObsV2Tracker,
    build_residual_future_tokens,
    extract_yaw_rot,
)
from mbrl.seq_value import HistoryBuffer
from mbrl.slung_control import KnotDecoder, compute_action_cost


def quat_wxyz_to_rotmat(q: np.ndarray) -> np.ndarray:
    """Convert unit quaternion [w, x, y, z] to 3x3 rotation matrix."""
    w, x, y, z = q / max(float(np.linalg.norm(q)), 1e-8)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float32,
    )


def rotmat_to_quat_wxyz(R: np.ndarray) -> np.ndarray:
    """Convert 3x3 rotation matrix to unit quaternion [w, x, y, z]."""
    tr = float(R[0, 0] + R[1, 1] + R[2, 2])
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        w = 0.25 * s
        x = (R[2, 1] - R[1, 2]) / s
        y = (R[0, 2] - R[2, 0]) / s
        z = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s
    q = np.array([w, x, y, z], dtype=np.float32)
    return q / max(float(np.linalg.norm(q)), 1e-8)


def accel_to_thrust_and_quat(
    a_des: np.ndarray, yaw_des: float = 0.0, m_nom: float = 1.35, g: float = 9.81, max_thrust_N: float = 19.6
) -> Tuple[float, np.ndarray, np.ndarray]:
    """Differential-flatness mapping from world desired acceleration to (thrust_N, quat_wxyz, R_des)."""
    F_d = m_nom * np.array([a_des[0], a_des[1], a_des[2] + g], dtype=np.float32)
    F_dz = max(float(F_d[2]), 0.25 * m_nom * g)
    xy_norm = float(np.linalg.norm(F_d[:2]))
    if xy_norm > F_dz:
        F_d[:2] *= F_dz / max(xy_norm, 1e-6)
    F_d[2] = F_dz
    thrust_N = float(np.clip(np.linalg.norm(F_d), 1.0, max_thrust_N))
    b3d = F_d / max(float(np.linalg.norm(F_d)), 1e-6)
    b1c = np.array([math.cos(yaw_des), math.sin(yaw_des), 0.0], dtype=np.float32)
    b2d = np.cross(b3d, b1c)
    b2d /= max(float(np.linalg.norm(b2d)), 1e-6)
    b1d = np.cross(b2d, b3d)
    R_d = np.stack((b1d, b2d, b3d), axis=-1)
    return thrust_N, rotmat_to_quat_wxyz(R_d), R_d


def so3_attitude_to_body_rates(
    R_cur: np.ndarray, R_des: np.ndarray, kp_att: Tuple[float, float, float] = (6.5, 6.5, 3.0)
) -> np.ndarray:
    """Geometric SO(3) attitude-to-body-rate mapping in FLU body frame (rad/s).

    For MAVROS (`setpoint_raw/attitude`), use FLU directly.
    For PX4 uXRCE-DDS (`px4_msgs/VehicleRatesSetpoint`, FRD body frame), negate pitch & yaw:
        omega_frd = [omega_flu[0], -omega_flu[1], -omega_flu[2]]
    """
    err_mat = 0.5 * (R_des.T @ R_cur - R_cur.T @ R_des)
    e_R = np.array([err_mat[2, 1], err_mat[0, 2], err_mat[1, 0]], dtype=np.float32)
    omega_des = -np.asarray(kp_att, dtype=np.float32) * e_R
    return np.clip(omega_des, -6.0, 6.0)


def flu_rates_to_frd(omega_flu: np.ndarray) -> np.ndarray:
    """Convert body angular rates [wx, wy, wz] from ROS FLU to PX4 FRD frame."""
    return np.array([omega_flu[0], -omega_flu[1], -omega_flu[2]], dtype=np.float32)


def battery_voltage_compensated_throttle(
    thrust_N: float, max_thrust_N: float, v_bat: Optional[float] = None, v_nom: float = 11.4
) -> float:
    """Compute normalized collective thrust [0, 1] with live battery voltage-sag feedforward."""
    u_nom = float(np.clip(thrust_N / max(max_thrust_N, 1e-3), 0.05, 1.0))
    if v_bat is None or v_bat <= 5.0:
        return u_nom
    comp = float(np.clip((v_nom / float(v_bat)) ** 2, 0.85, 1.25))
    return float(np.clip(u_nom * comp, 0.05, 1.0))


def enu_to_ned_vec(v: np.ndarray) -> np.ndarray:
    """Convert 3D vector from ENU (ROS/Mocap) to NED (PX4)."""
    return np.array([v[1], v[0], -v[2]], dtype=np.float32)


def enu_to_ned_quat_wxyz(q_enu: np.ndarray) -> np.ndarray:
    """Convert attitude quaternion [w,x,y,z] from ENU-FLU to PX4 NED-FRD."""
    R_enu = quat_wxyz_to_rotmat(q_enu)
    P_world = np.array([[0, 1, 0], [1, 0, 0], [0, 0, -1]], dtype=np.float32)
    P_body = np.diag([1.0, -1.0, -1.0]).astype(np.float32)
    R_ned = P_world @ R_enu @ P_body
    return rotmat_to_quat_wxyz(R_ned)


class MocapVelocityFilter:
    """Causal low-pass differentiator (default ~18 Hz at 50 Hz) to suppress mocap diff noise."""

    def __init__(self, alpha: float = 0.65):
        self.alpha = float(np.clip(alpha, 0.05, 1.0))
        self.v_q: Optional[np.ndarray] = None
        self.v_p: Optional[np.ndarray] = None

    def reset(self) -> None:
        self.v_q = None
        self.v_p = None

    def filter_pair(self, vq_raw: np.ndarray, vp_raw: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        if self.alpha >= 1.0:
            return vq_raw, vp_raw
        if self.v_q is None:
            self.v_q = vq_raw.copy()
            self.v_p = vp_raw.copy()
        else:
            self.v_q = self.v_q + self.alpha * (vq_raw - self.v_q)
            self.v_p = self.v_p + self.alpha * (vp_raw - self.v_p)
        return self.v_q.copy(), self.v_p.copy()


class SymValDeployController:
    """Single-drone 50 Hz deployment wrapper for SymVal (or LQR-Flat baseline)."""

    def __init__(
        self,
        cfg_path: str | Path = REPO_ROOT / "configs/airframes/indoor_quad_06m.json",
        ckpt_path: Optional[str | Path] = REPO_ROOT / "runs/f330_full/ckpts/rel_tilt_seed11.pt",
        planner: str = "cem",
        device: str = "cuda",
        cable_length: Optional[float] = None,
        seed: int = 0,
        alpha_res: float = 1.0,
        v_bat_nom: float = 11.4,
        vel_lpf_alpha: float = 0.70,
        kp_att: Tuple[float, float, float] = (6.5, 6.5, 3.0),
        use_fp16: bool = False,
    ):
        self.cfg_path = Path(cfg_path)
        self.ckpt_path = Path(ckpt_path) if ckpt_path is not None else None
        self.cfg = load_slung_config(self.cfg_path)
        self.planner_name = planner.lower()
        self.device = torch.device(device if (device == "cpu" or torch.cuda.is_available()) else "cpu")
        self.L0 = float(self.cfg["cable_length"])
        self.L_actual = float(self.L0 if cable_length is None else cable_length)
        self.lam_L = self.L_actual / self.L0
        self.lam_V = math.sqrt(self.lam_L)
        self.m_nom = float(self.cfg["quad_mass"]) + float(self.cfg["nominal_payload_mass"])
        self.g = float(self.cfg["gravity"])
        af = self.cfg.get("airframe", {})
        self.hook_offset_m = float(af.get("hook_offset_m", 0.04))
        self.max_thrust_N = 4.0 * float(af.get("max_motor_thrust_N", 5.2)) * 0.98
        self.alpha_res = float(np.clip(alpha_res, 0.0, 1.0))
        self.v_bat_nom = float(af.get("v_bat_nom", v_bat_nom))
        self.kp_att = tuple(float(x) for x in kp_att)
        self.vel_filter = MocapVelocityFilter(alpha=vel_lpf_alpha)
        self.use_fp16 = bool(use_fp16 and self.device.type == "cuda")

        # Match exact training/eval action box & per-step slew-rate limit
        self.act_low = torch.tensor(self.cfg["action"]["low"], dtype=torch.float32, device=self.device)
        self.act_high = torch.tensor(self.cfg["action"]["high"], dtype=torch.float32, device=self.device)
        self.act_max_delta = float(self.cfg["action"]["max_delta_per_step"])

        # Use actual physical cable length L_actual for LQR-Flatness chassis so pq_ref has zero z-bias
        lqr_cfg = dict(self.cfg)
        lqr_cfg["cable_length"] = self.L_actual
        self.lqr = NominalLQRFlatnessController(1, lqr_cfg, device=self.device)
        self.decoder = KnotDecoder(self.cfg, self.device)
        self.obs_tracker = ObsV2Tracker(1, float(self.cfg["dt"]), self.device)
        self.hist_buf = HistoryBuffer(1, int(self.cfg["history_len"]), 34, self.device)
        self.prev_action = torch.zeros((1, 3), device=self.device)
        self.gen = torch.Generator(device=self.device).manual_seed(seed)

        self.critic: Optional[CrossAttnSequenceValueNet] = None
        self.mppi: Optional[MinimalResidualMPPI] = None
        if self.planner_name != "lqr_flat":
            assert ckpt_path is not None and Path(ckpt_path).exists(), f"Missing checkpoint: {ckpt_path}"
            ck = torch.load(ckpt_path, map_location=self.device, weights_only=False)
            self.critic = CrossAttnSequenceValueNet(34, 16).to(self.device).eval()
            sd_weights = ck.get("state_dict", ck.get("model", ck)) if isinstance(ck, dict) else ck
            self.critic.load_state_dict(sd_weights)
            stage1_mode = "cem_elite" if self.planner_name in ("cem", "hybrid") else "mppi"
            stage2_mode = "cem_elite" if self.planner_name == "cem" else "mppi_pooled"
            self.mppi = MinimalResidualMPPI(
                self.cfg,
                self.decoder,
                device=self.device,
                ess_target=8.0,
                two_stage=True,
                refine_scale=0.40,
                top3_guard=True,
                stage1_mode=stage1_mode,
                stage2_mode=stage2_mode,
                elite_k=6,
            )

    def _to_state_dict(self, obs: dict) -> Dict[str, torch.Tensor]:
        vq_np = np.asarray(obs["quad_vel"], dtype=np.float32)
        vp_np = np.asarray(obs["payload_vel"], dtype=np.float32)
        vq_np, vp_np = self.vel_filter.filter_pair(vq_np, vp_np)
        pq = torch.tensor(obs["quad_pos"], dtype=torch.float32, device=self.device).view(1, 3)
        vq = torch.tensor(vq_np, dtype=torch.float32, device=self.device).view(1, 3)
        q_wxyz = np.asarray(obs["quad_quat"], dtype=np.float32)
        R_np = quat_wxyz_to_rotmat(q_wxyz)
        R = torch.tensor(R_np, dtype=torch.float32, device=self.device).view(1, 3, 3)
        q_t = torch.tensor(q_wxyz, dtype=torch.float32, device=self.device).view(1, 4)
        omega_w = np.asarray(obs["quad_omega"], dtype=np.float32)
        omega_b_np = R_np.T @ omega_w if obs.get("omega_in_world", True) else omega_w
        omega_b = torch.tensor(omega_b_np, dtype=torch.float32, device=self.device).view(1, 3)

        pp = torch.tensor(obs["payload_pos"], dtype=torch.float32, device=self.device).view(1, 3)
        vp = torch.tensor(vp_np, dtype=torch.float32, device=self.device).view(1, 3)

        # Match RealisticSlungEnv.get_state_dict() with airframe axial under-belly hook offset
        r_hook_w = -self.hook_offset_m * R[:, :, 2]
        omega_w_t = torch.tensor(omega_w if obs.get("omega_in_world", True) else (R_np @ omega_w), dtype=torch.float32, device=self.device).view(1, 3)
        p_hook = pq + r_hook_w
        v_hook = vq + torch.linalg.cross(omega_w_t, r_hook_w, dim=-1)
        d = pp - p_hook
        r = d.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        q_hat = d / r
        dv = vp - v_hook
        q_hat_dot = (dv - (dv * q_hat).sum(dim=-1, keepdim=True) * q_hat) / self.L_actual
        pp_obs = p_hook + self.L_actual * q_hat
        vp_obs = v_hook + self.L_actual * q_hat_dot
        theta, omega_sw = swing_metrics_from_cable(q_hat, q_hat_dot)

        p_ref = torch.tensor(obs["p_ref"], dtype=torch.float32, device=self.device).view(1, 3)
        v_ref = torch.tensor(obs["v_ref"], dtype=torch.float32, device=self.device).view(1, 3)
        a_ref = torch.tensor(obs["a_ref"], dtype=torch.float32, device=self.device).view(1, 3)

        return {
            "drone_pos": pq,
            "drone_vel": vq,
            "drone_quat": q_t,
            "drone_R": R,
            "drone_omega_body": omega_b,
            "payload_pos": pp,
            "payload_vel": vp,
            "payload_pos_obs": pp_obs,
            "payload_vel_obs": vp_obs,
            "cable_dir": q_hat,
            "cable_dir_rate": q_hat_dot,
            "cable_len": r.squeeze(-1),
            "swing_angle": theta,
            "swing_vel": omega_sw,
            "p_ref": p_ref,
            "v_ref": v_ref,
            "a_ref": a_ref,
            "prev_action": self.prev_action,
        }

    def _froude_scale_state(self, sd: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        if abs(self.lam_L - 1.0) < 1e-6:
            return sd
        out = dict(sd)
        for k in ("drone_pos", "payload_pos", "payload_pos_obs", "p_ref"):
            out[k] = sd[k] / self.lam_L
        for k in ("drone_vel", "payload_vel", "payload_vel_obs", "v_ref"):
            out[k] = sd[k] / self.lam_V
        out["cable_dir_rate"] = sd["cable_dir_rate"] * self.lam_V
        out["drone_omega_body"] = sd["drone_omega_body"] * self.lam_V
        return out

    @torch.no_grad()
    def reset(self, obs: dict) -> None:
        self.prev_action.zero_()
        self.vel_filter.reset()
        sd = self._to_state_dict(obs)
        self.lqr.reset()
        sd_sc = self._froude_scale_state(sd)
        o0 = self.obs_tracker.reset(sd_sc)
        self.hist_buf.reset()
        self.hist_buf.push(o0)

    @torch.no_grad()
    def observe_only(self, obs: dict) -> None:
        """Pre-warm velocity filter & 32-step history buffer during STANDBY (Pixhawk Position hover)."""
        sd = self._to_state_dict(obs)
        sd_sc = self._froude_scale_state(sd)
        o_t = self.obs_tracker.step_obs(sd_sc)
        self.hist_buf.push(o_t)

    @torch.no_grad()
    def step(self, obs: dict, ref_preview: Optional[np.ndarray] = None) -> dict:
        """Compute one 50 Hz control command from current telemetry + K=6 reference preview."""
        t0 = time.perf_counter()
        sd = self._to_state_dict(obs)
        a_fb = self.lqr.act(sd)

        delta_a = torch.zeros((1, 3), device=self.device)
        used_res = False

        if self.critic is not None and self.mppi is not None:
            sd_sc = self._froude_scale_state(sd)
            o_t = self.obs_tracker.step_obs(sd_sc)
            self.hist_buf.push(o_t)
            hist, pm = self.hist_buf.get()

            # ref_preview shape: [K, 9] -> (p_ref[3], v_ref[3], a_ref[3]) at knot offsets
            if ref_preview is None:
                K = self.decoder.num_knots
                rp = torch.cat((sd["p_ref"], sd["v_ref"], sd["a_ref"]), dim=-1).view(1, 1, 9).expand(1, K, 9).clone()
            else:
                rp = torch.tensor(ref_preview, dtype=torch.float32, device=self.device).view(1, -1, 9)
            if abs(self.lam_L - 1.0) >= 1e-6:
                rp = rp.clone()
                rp[..., 0:3] = rp[..., 0:3] / self.lam_L
                rp[..., 3:6] = rp[..., 3:6] / self.lam_V

            _, R_y2w = extract_yaw_rot(sd_sc["drone_R"])
            kv_cache, valid_mask_4d = self.critic.encode_history(hist, pm)

            def score_fn(dk: torch.Tensor, dU: torch.Tensor) -> torch.Tensor:
                fut = build_residual_future_tokens(
                    dk, rp, sd_sc["drone_pos"], self.decoder.knot_indices, float(self.cfg["dt"]), drone_R=sd_sc["drone_R"]
                )
                prev_zero = torch.zeros((1, dU.shape[1], 3), device=self.device)
                c_u = compute_action_cost(dU, prev_zero, self.cfg)
                out = self.critic.score_from_cache(kv_cache, valid_mask_4d, fut, c_u, self.cfg)
                return out["J_hat"]

            delta_a_yaw, info = self.mppi.select(1, score_fn, generator=self.gen, use_zero_anchor=True)
            delta_a = (R_y2w @ delta_a_yaw[..., None]).squeeze(-1)
            used_res = bool(info["use_res"].item() > 0.5)

        alpha_cur = float(np.clip(obs.get("alpha_res", self.alpha_res), 0.0, 1.0))
        a_raw = a_fb + alpha_cur * delta_a
        a_clean = torch.nan_to_num(a_raw, nan=0.0, posinf=0.0, neginf=0.0)
        lo = torch.maximum(self.act_low, self.prev_action - self.act_max_delta)
        hi = torch.minimum(self.act_high, self.prev_action + self.act_max_delta)
        a_des = a_clean.clamp(lo, hi)
        self.prev_action.copy_(a_des)
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        lat_ms = (time.perf_counter() - t0) * 1000.0

        a_des_np = a_des[0].cpu().numpy()
        thrust_N, quat_wxyz, R_des = accel_to_thrust_and_quat(
            a_des_np, yaw_des=float(obs.get("yaw_ref", 0.0)), m_nom=self.m_nom, g=self.g, max_thrust_N=self.max_thrust_N
        )
        R_cur = sd["drone_R"][0].cpu().numpy()
        # Geometric thrust projection onto current body z-axis (safer for Body-Rate mode under tilt error)
        F_d = self.m_nom * np.array([a_des_np[0], a_des_np[1], a_des_np[2] + self.g], dtype=np.float32)
        thrust_proj_N = float(np.clip(np.dot(F_d, R_cur[:, 2]), 0.25 * self.m_nom * self.g, self.max_thrust_N))
        body_rates_flu = so3_attitude_to_body_rates(R_cur, R_des, kp_att=self.kp_att)
        body_rates_frd = flu_rates_to_frd(body_rates_flu)
        v_bat = obs.get("battery_v", None)
        thrust_norm = battery_voltage_compensated_throttle(thrust_N, self.max_thrust_N, v_bat=v_bat, v_nom=self.v_bat_nom)
        thrust_norm_proj = battery_voltage_compensated_throttle(
            thrust_proj_N, self.max_thrust_N, v_bat=v_bat, v_nom=self.v_bat_nom
        )
        return {
            "a_des": a_des_np.tolist(),
            "a_fb": a_fb[0].cpu().numpy().tolist(),
            "delta_a": (alpha_cur * delta_a[0].cpu().numpy()).tolist(),
            "alpha_res": alpha_cur,
            "thrust_N": thrust_N,
            "thrust_proj_N": thrust_proj_N,
            "thrust_norm": thrust_norm,
            "thrust_norm_proj": thrust_norm_proj,
            "quat_wxyz": quat_wxyz.tolist(),
            "quat_ned_wxyz": enu_to_ned_quat_wxyz(quat_wxyz).tolist(),
            "body_rates_rad_s": body_rates_flu.tolist(),
            "body_rates_flu_rad_s": body_rates_flu.tolist(),
            "body_rates_frd_rad_s": body_rates_frd.tolist(),
            "used_residual": bool(used_res and alpha_cur > 0.0),
            "latency_ms": lat_ms,
        }


def serve_tcp(controller: SymValDeployController, host: str = "127.0.0.1", port: int = 5555) -> None:
    """Run a single-client-per-episode localhost JSON-lines TCP server for Gazebo / ROS 2."""
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind((host, port))
    srv.listen(4)
    print(f"[SymValServer] Listening on {host}:{port} (planner={controller.planner_name}, device={controller.device})", flush=True)
    try:
        while True:
            conn, _ = srv.accept()
            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            f_in = conn.makefile("r", encoding="utf-8")
            f_out = conn.makefile("w", encoding="utf-8")
            try:
                for line in f_in:
                    req = json.loads(line)
                    cmd = req.get("cmd", "step")
                    if cmd == "reset":
                        if "planner" in req and req["planner"] != controller.planner_name:
                            # Allow dynamic planner switch between benchmark episodes (preserving cfg & ckpt)
                            controller = SymValDeployController(
                                cfg_path=controller.cfg_path,
                                ckpt_path=controller.ckpt_path,
                                planner=req["planner"],
                                device=str(controller.device),
                                cable_length=float(req.get("cable_length", controller.L_actual)),
                                seed=int(req.get("seed", 0)),
                                kp_att=controller.kp_att,
                            )
                        controller.reset(req["obs"])
                        resp = {"ok": True}
                    elif cmd == "observe":
                        controller.observe_only(req["obs"])
                        resp = {"ok": True}
                    elif cmd == "step":
                        rp = req.get("ref_preview", None)
                        resp = controller.step(req["obs"], np.asarray(rp, dtype=np.float32) if rp is not None else None)
                    elif cmd == "get_task_refs":
                        task_name = str(req["task"])
                        c_ev, tm_ev = make_canonical_eval_cfg(controller.cfg, task_name)
                        tid = 1 if "turn" in tm_ev else 0
                        ep_steps = int(c_ev["tasks"]["turn" if tid == 1 else "straight"]["episode_steps"])
                        dt = float(c_ev["dt"])
                        knot_idx = c_ev["knots"]["indices"]
                        t_all = torch.arange(ep_steps + 1, dtype=torch.float32) * dt
                        tid_t = torch.full((ep_steps + 1,), tid, dtype=torch.long)
                        pr, vr, ar = slung_reference(t_all, tid_t, c_ev)
                        previews = []
                        for st in range(ep_steps + 1):
                            tk = torch.tensor([st + int(k) + 1 for k in knot_idx], dtype=torch.float32) * dt
                            pk, vk, ak = slung_reference(tk, torch.full((len(knot_idx),), tid, dtype=torch.long), c_ev)
                            previews.append(torch.cat((pk, vk, ak), dim=-1).tolist())
                        resp = {
                            "episode_steps": ep_steps,
                            "p_ref": pr.tolist(),
                            "v_ref": vr.tolist(),
                            "a_ref": ar.tolist(),
                            "ref_previews": previews,
                        }
                    elif cmd == "shutdown":
                        f_out.write(json.dumps({"ok": True}) + "\n")
                        f_out.flush()
                        return
                    else:
                        resp = {"error": f"Unknown cmd: {cmd}"}
                    f_out.write(json.dumps(resp) + "\n")
                    f_out.flush()
            finally:
                f_in.close()
                f_out.close()
                conn.close()
    finally:
        srv.close()


def main() -> None:
    ap = argparse.ArgumentParser(description="SymVal 50 Hz Deployment Runtime & TCP Server")
    ap.add_argument("--serve", action="store_true", help="Start localhost TCP server")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=5555)
    ap.add_argument("--planner", default="cem", choices=["lqr_flat", "mppi", "hybrid", "cem"])
    ap.add_argument("--cfg", default=str(REPO_ROOT / "configs/airframes/indoor_quad_06m.json"))
    ap.add_argument("--ckpt", default=str(REPO_ROOT / "runs/f330_full/ckpts/rel_tilt_seed11.pt"))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--cable-length", type=float, default=None)
    args = ap.parse_args()

    ctrl = SymValDeployController(
        cfg_path=args.cfg,
        ckpt_path=args.ckpt,
        planner=args.planner,
        device=args.device,
        cable_length=args.cable_length,
    )
    if args.serve:
        serve_tcp(ctrl, host=args.host, port=args.port)
    else:
        print("[SymValDeployController] Initialized successfully. Pass --serve to start TCP server.")


if __name__ == "__main__":
    main()
