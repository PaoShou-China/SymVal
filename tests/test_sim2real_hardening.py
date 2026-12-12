"""Unit tests for Sim-to-Real hardening upgrades:
1. Short-cable rotor downwash, asymmetric motor lag, delay jitter & velocity LPF in RealisticSlungEnv.
2. Zero-copy cached cost-weight buffers & CUDA Graph capture compatibility in CrossAttnSequenceValueNet.
3. Battery voltage feedforward, ENU->NED conversion, body-rate setpoints & alpha_res ramp-in gate in deploy/.
"""
from __future__ import annotations

import unittest
from pathlib import Path

import numpy as np
import torch

from deploy.symval_runtime import (
    MocapVelocityFilter,
    SymValDeployController,
    accel_to_thrust_and_quat,
    battery_voltage_compensated_throttle,
    enu_to_ned_quat_wxyz,
    so3_attitude_to_body_rates,
)
from envs.slung_load import load_slung_config
from envs.slung_load_realistic import RealisticSlungEnv
from mbrl.minimal_v2 import CrossAttnSequenceValueNet

REPO = Path(__file__).resolve().parent.parent


class TestSim2RealHardening(unittest.TestCase):
    def test_voltage_compensation_and_body_rates(self):
        # Nominal voltage -> unchanged; sagged voltage -> higher throttle command
        u_nom = battery_voltage_compensated_throttle(12.0, 20.0, v_bat=11.4, v_nom=11.4)
        u_sag = battery_voltage_compensated_throttle(12.0, 20.0, v_bat=10.5, v_nom=11.4)
        self.assertAlmostEqual(u_nom, 0.60, places=4)
        self.assertGreater(u_sag, u_nom)

        # Zero attitude error -> zero body rates
        t_n, q_enu, R_des = accel_to_thrust_and_quat(np.array([0.0, 0.0, 0.0], dtype=np.float32))
        rates = so3_attitude_to_body_rates(R_des, R_des)
        self.assertTrue(np.allclose(rates, 0.0, atol=1e-5))
        q_ned = enu_to_ned_quat_wxyz(q_enu)
        self.assertAlmostEqual(float(np.linalg.norm(q_ned)), 1.0, places=5)

    def test_mocap_lpf_and_alpha_res_gate(self):
        flt = MocapVelocityFilter(alpha=0.5)
        v1, p1 = flt.filter_pair(np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]))
        v2, _ = flt.filter_pair(np.array([3.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]))
        self.assertAlmostEqual(float(v2[0]), 2.0, places=5)

        ckpt = REPO / "runs/f330_full/ckpts/rel_tilt_seed11.pt"
        if ckpt.exists():
            ctrl = SymValDeployController(
                cfg_path=REPO / "configs/airframes/dji_f330_06m.json",
                ckpt_path=ckpt,
                planner="cem",
                device="cpu",
                cable_length=0.60,
                alpha_res=0.0,
            )
            obs = {
                "quad_pos": [0.0, 0.0, 1.64], "quad_vel": [0.0, 0.0, 0.0],
                "quad_quat": [1.0, 0.0, 0.0, 0.0], "quad_omega": [0.0, 0.0, 0.0],
                "payload_pos": [0.0, 0.0, 1.0], "payload_vel": [0.0, 0.0, 0.0],
                "p_ref": [1.0, 0.0, 1.0], "v_ref": [0.0, 0.0, 0.0], "a_ref": [0.0, 0.0, 0.0],
                "battery_v": 10.8,
            }
            ctrl.reset(obs)
            out0 = ctrl.step(obs)
            self.assertFalse(out0["used_residual"])
            self.assertTrue(np.allclose(out0["delta_a"], 0.0, atol=1e-6))
            self.assertEqual(len(out0["body_rates_rad_s"]), 3)
            self.assertEqual(len(out0["quat_ned_wxyz"]), 4)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required for Genesis & CUDAGraph tests")
    def test_cuda_graph_ready_critic_and_realistic_hardening(self):
        device = torch.device("cuda:0")
        cfg = load_slung_config(REPO / "configs/airframes/dji_f330_06m.json")

        # 1) Verify CUDA Graph capture on score_from_cache (zero CPU->GPU copy!)
        net = CrossAttnSequenceValueNet(34, 16, 32, 6).to(device).eval()
        h = torch.randn(1, 32, 34, device=device)
        pm = torch.zeros(1, 32, dtype=torch.bool, device=device)
        fut = torch.randn(1, 32, 6, 16, device=device)
        cu = torch.zeros(1, 32, device=device)
        with torch.no_grad():
            # Warmup syncs cached cost buffers once
            kv, vm = net.encode_history(h, pm)
            _ = net.score_from_cache(kv, vm, fut, cu, cfg)
            g = torch.cuda.CUDAGraph()
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                kv, vm = net.encode_history(h, pm)
                _ = net.score_from_cache(kv, vm, fut, cu, cfg)
            torch.cuda.current_stream().wait_stream(s)
            with torch.cuda.graph(g):
                kv_g, vm_g = net.encode_history(h, pm)
                out_g = net.score_from_cache(kv_g, vm_g, fut, cu, cfg)
            g.replay()
            torch.cuda.synchronize()
            self.assertTrue(torch.isfinite(out_g["J_hat"]).all().item())

        # 2) Verify RealisticSlungEnv with downwash, asymmetric lag, delay jitter & vel LPF
        env = RealisticSlungEnv(
            cfg, num_envs=8, device="cuda:0", mass_split="ood_all", task_mode="straight", seed=7,
            downwash_coeff_range=(0.01, 0.04), motor_tau_down_mult_range=(1.5, 2.5),
            delay_jitter_steps=1, obs_vel_lpf_alpha=0.65,
        )
        env.reset()
        self.assertTrue((env.motor_tau_down > env.motor_tau).all().item())
        self.assertTrue((env.downwash_coeff >= 0.01).all().item())
        for _ in range(10):
            _, _, info = env.step(torch.zeros((8, 3), device=device))
            sn = env.get_noisy_state_dict()
            self.assertTrue(torch.isfinite(sn["drone_vel"]).all().item())


if __name__ == "__main__":
    unittest.main()
