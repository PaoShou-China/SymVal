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
    a_des: np.ndarray, yaw_des: float = 0.0, m_nom: float = 1.35, g: float = 9.81
) -> Tuple[float, np.ndarray]:
    """Differential-flatness mapping from world desired acceleration to (thrust_N, quat_wxyz)."""
    F_d = m_nom * np.array([a_des[0], a_des[1], a_des[2] + g], dtype=np.float32)
    F_dz = max(float(F_d[2]), 0.25 * m_nom * g)
    xy_norm = float(np.linalg.norm(F_d[:2]))
    if xy_norm > F_dz:
        F_d[:2] *= F_dz / max(xy_norm, 1e-6)
    F_d[2] = F_dz
    thrust_N = float(np.clip(np.linalg.norm(F_d), 1.0, 19.6))
    b3d = F_d / max(float(np.linalg.norm(F_d)), 1e-6)
    b1c = np.array([math.cos(yaw_des), math.sin(yaw_des), 0.0], dtype=np.float32)
    b2d = np.cross(b3d, b1c)
    b2d /= max(float(np.linalg.norm(b2d)), 1e-6)
    b1d = np.cross(b2d, b3d)
    R_d = np.stack((b1d, b2d, b3d), axis=-1)
    return thrust_N, rotmat_to_quat_wxyz(R_d)


class SymValDeployController:
    """Single-drone 50 Hz deployment wrapper for SymVal (or LQR-Flat baseline)."""

    def __init__(
        self,
        cfg_path: str | Path = REPO_ROOT / "configs/slung_load.json",
        ckpt_path: Optional[str | Path] = REPO_ROOT / "runs/v2_full/realistic/rel_tilt_seed11.pt",
        planner: str = "cem",
        device: str = "cuda",
        cable_length: float = 1.0,
        seed: int = 0,
    ):
        self.cfg = load_slung_config(cfg_path)
        self.planner_name = planner.lower()
        self.device = torch.device(device if (device == "cpu" or torch.cuda.is_available()) else "cpu")
        self.L_actual = float(cable_length)
        self.L0 = float(self.cfg["cable_length"])
        self.lam_L = self.L_actual / self.L0
        self.lam_V = math.sqrt(self.lam_L)
        self.m_nom = float(self.cfg["quad_mass"]) + float(self.cfg["nominal_payload_mass"])
        self.g = float(self.cfg["gravity"])

        self.lqr = NominalLQRFlatnessController(1, self.cfg, device=self.device)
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
        pq = torch.tensor(obs["quad_pos"], dtype=torch.float32, device=self.device).view(1, 3)
        vq = torch.tensor(obs["quad_vel"], dtype=torch.float32, device=self.device).view(1, 3)
        q_wxyz = np.asarray(obs["quad_quat"], dtype=np.float32)
        R_np = quat_wxyz_to_rotmat(q_wxyz)
        R = torch.tensor(R_np, dtype=torch.float32, device=self.device).view(1, 3, 3)
        q_t = torch.tensor(q_wxyz, dtype=torch.float32, device=self.device).view(1, 4)
        omega_w = np.asarray(obs["quad_omega"], dtype=np.float32)
        omega_b_np = R_np.T @ omega_w if obs.get("omega_in_world", True) else omega_w
        omega_b = torch.tensor(omega_b_np, dtype=torch.float32, device=self.device).view(1, 3)

        pp = torch.tensor(obs["payload_pos"], dtype=torch.float32, device=self.device).view(1, 3)
        vp = torch.tensor(obs["payload_vel"], dtype=torch.float32, device=self.device).view(1, 3)

        # Match RealisticSlungEnv.get_state_dict() with h = 0.05 m axial under-belly hook
        r_hook_w = -0.05 * R[:, :, 2]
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
        sd = self._to_state_dict(obs)
        self.lqr.reset()
        sd_sc = self._froude_scale_state(sd)
        o0 = self.obs_tracker.reset(sd_sc)
        self.hist_buf.reset()
        self.hist_buf.push(o0)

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

        a_des = (a_fb + delta_a).clamp(-8.0, 8.0)
        self.prev_action.copy_(a_des)
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        lat_ms = (time.perf_counter() - t0) * 1000.0

        a_des_np = a_des[0].cpu().numpy()
        thrust_N, quat_wxyz = accel_to_thrust_and_quat(
            a_des_np, yaw_des=float(obs.get("yaw_ref", 0.0)), m_nom=self.m_nom, g=self.g
        )
        return {
            "a_des": a_des_np.tolist(),
            "a_fb": a_fb[0].cpu().numpy().tolist(),
            "delta_a": delta_a[0].cpu().numpy().tolist(),
            "thrust_N": thrust_N,
            "quat_wxyz": quat_wxyz.tolist(),
            "used_residual": used_res,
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
                            # Allow dynamic planner switch between benchmark episodes
                            controller = SymValDeployController(
                                planner=req["planner"],
                                device=str(controller.device),
                                cable_length=float(req.get("cable_length", controller.L_actual)),
                                seed=int(req.get("seed", 0)),
                            )
                        controller.reset(req["obs"])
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
                            tk = torch.tensor([st + int(k) for k in knot_idx], dtype=torch.float32) * dt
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
    ap.add_argument("--ckpt", default=str(REPO_ROOT / "runs/v2_full/realistic/rel_tilt_seed11.pt"))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--cable-length", type=float, default=1.0)
    args = ap.parse_args()

    ctrl = SymValDeployController(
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
