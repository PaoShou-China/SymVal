"""Rigorous cross-engine (Genesis 1.4.7 vs MuJoCo RK4) physics & baseline controller verification."""

from __future__ import annotations

import copy
import math
import unittest

import numpy as np
import torch

from envs.slung_load import SlungLoadEnv, load_slung_config
from envs.slung_load_mujoco import MuJoCoSlungEnv
from envs.slung_load_realistic import RealisticSlungEnv
from mbrl.minimal_v2 import (
    FlatnessGeometric3DIController,
    Geometric3DIController,
    NominalLQRFlatnessController,
    solve_nominal_slung_lqr,
)
from mbrl.slung_control import GeometricSlungController


class CrossEnginePhysicsAndControllerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.cfg = copy.deepcopy(load_slung_config())
        cls.cfg["cable_damping"] = 12.0
        cls.device = torch.device("cuda:0")

    def test_01_mujoco_native_tendon_unilateral_slack_and_pendulum_period(self) -> None:
        """MuJoCo native_tendon must have ZERO force/damping when slack and match 2-body pendulum theory."""
        env = MuJoCoSlungEnv(self.cfg, self.device, cable_mode="native_tendon", realistic=False)
        mp, mq, L, g = 0.35, 1.0, 1.0, 9.81

        # 1. Hover tension exact match
        env.reset(mp, task_id=0)
        a0 = torch.zeros((1, 3), device=self.device)
        for _ in range(25):
            env.step(a0)
        self.assertAlmostEqual(env.last_tension / (mp * g), 1.0, delta=0.015)

        # 2. Pure slack freefall: start payload 0.5 m below drone (r = 0.5 < L = 1.0)
        env.reset(mp, task_id=0)
        env.data.qpos[9] = env.data.qpos[2] - 0.50
        env.data.qvel[:] = 0.0
        import mujoco
        mujoco.mj_forward(env.model, env.data)
        z0 = float(env.data.qpos[9])
        for _ in range(8):  # 0.16 s -> freefall drop = 0.5*9.81*0.16^2 = 0.1256 m (stays r <= 0.63 < 1.0)
            env.step(a0)
            self.assertAlmostEqual(env.last_tension, 0.0, places=5)
        t_el = 8 * 0.02
        expected_drop = 0.5 * g * t_el * t_el
        actual_drop = z0 - float(env.data.qpos[9])
        self.assertAlmostEqual(actual_drop, expected_drop, delta=0.003)

        # 3. Coupled two-body pendulum period (theta0 = 8 deg)
        env.reset(mp, task_id=0)
        th0 = math.radians(8.0)
        pq = env.data.qpos[0:3].copy()
        env.data.qpos[7:10] = pq + np.array([L * math.sin(th0), 0.0, -L * math.cos(th0)])
        env.data.qvel[:] = 0.0
        mujoco.mj_forward(env.model, env.data)
        qx_hist = []
        for _ in range(200):
            s, _ = env.step(a0)
            qx_hist.append(float(s["cable_dir"][0, 0].item()))
        # Zero-crossings (positive -> negative)
        zc = [i for i in range(1, len(qx_hist)) if qx_hist[i - 1] > 0.0 and qx_hist[i] <= 0.0]
        self.assertGreaterEqual(len(zc), 2)
        T_meas = (zc[1] - zc[0]) * 0.02
        T_th = 2.0 * math.pi * math.sqrt((mq / (mq + mp)) * L / g)
        self.assertLess(abs(T_meas - T_th) / T_th, 0.025)

    def test_02_genesis_vs_mujoco_1to1_trajectory_match_clean_and_realistic(self) -> None:
        """Identical dynamic 3D commands from identical initial state must match between Genesis & MuJoCo."""
        mp = 0.42
        # Clean 1-to-1 match (100 steps = 2.0 s = 800 physics substeps)
        g_env = SlungLoadEnv(self.cfg, num_envs=1, device="cuda:0", mass_split="nominal", task_mode="straight", seed=1)
        g_env.reset(masses=torch.tensor([mp], device=self.device))
        m_env = MuJoCoSlungEnv(self.cfg, self.device, cable_mode="kv_match", realistic=False)
        m_env.reset(mp, task_id=0)

        max_dp, max_pp, max_sw = 0.0, 0.0, 0.0
        for k in range(100):
            t = k * 0.02
            a = torch.tensor([[2.2 * math.sin(2.0 * t), -1.6 * math.cos(1.7 * t), 0.7 * math.sin(1.3 * t)]], device=self.device)
            g_env.step(a)
            ms, _ = m_env.step(a)
            gs = g_env.get_state_dict()
            max_dp = max(max_dp, float((gs["drone_pos"] - ms["drone_pos"]).norm().item()))
            max_pp = max(max_pp, float((gs["payload_pos"] - ms["payload_pos"]).norm().item()))
            max_sw = max(max_sw, math.degrees(abs(float(gs["swing_angle"].item() - ms["swing_angle"].item()))))
        self.assertLess(max_dp, 0.015, f"Clean Genesis vs MuJoCo drone_pos drift {max_dp:.4f} m")
        self.assertLess(max_pp, 0.015, f"Clean Genesis vs MuJoCo payload_pos drift {max_pp:.4f} m")
        self.assertLess(max_sw, 0.6, f"Clean Genesis vs MuJoCo swing drift {max_sw:.2f} deg")

        # Full 5-effect Realistic 1-to-1 match (hook offset, motor lag, 1-step delay, body-frame drag, wind, eff)
        r_env = RealisticSlungEnv(
            self.cfg, num_envs=1, device="cuda:0", mass_split="nominal", task_mode="straight", seed=1,
            hook_offset_m=0.05, action_delay_steps=1, motor_tau_range=(0.030, 0.030),
            thrust_eff_range=(0.93, 0.93), enable_gust_noise=False, enable_obs_noise=False,
        )
        r_env._fixed_wind_override = torch.tensor([[1.8, -1.2, 0.0]], device=self.device)
        r_env.reset(masses=torch.tensor([0.35], device=self.device))
        mr_env = MuJoCoSlungEnv(
            self.cfg, self.device, cable_mode="kv_match", realistic=True,
            hook_offset_m=0.05, action_delay_steps=1, motor_tau=0.030,
            thrust_eff=0.93, wind_xy=(1.8, -1.2), enable_obs_noise=False,
        )
        mr_env.reset(0.35, task_id=0)

        max_dp_r, max_pp_r, max_sw_r = 0.0, 0.0, 0.0
        for k in range(100):
            t = k * 0.02
            a = torch.tensor([[2.0 * math.sin(2.0 * t), -1.5 * math.cos(1.7 * t), 1.0 + 0.5 * math.sin(1.3 * t)]], device=self.device)
            r_env.step(a)
            ms, _ = mr_env.step(a)
            gs = r_env.get_state_dict()
            max_dp_r = max(max_dp_r, float((gs["drone_pos"] - ms["drone_pos"]).norm().item()))
            max_pp_r = max(max_pp_r, float((gs["payload_pos"] - ms["payload_pos"]).norm().item()))
            max_sw_r = max(max_sw_r, math.degrees(abs(float(gs["swing_angle"].item() - ms["swing_angle"].item()))))
        self.assertFalse(bool(r_env.failed[0].item()))
        self.assertLess(max_dp_r, 0.010, f"Realistic Genesis vs MuJoCo drone_pos drift {max_dp_r:.4f} m")
        self.assertLess(max_pp_r, 0.010, f"Realistic Genesis vs MuJoCo payload_pos drift {max_pp_r:.4f} m")
        self.assertLess(max_sw_r, 0.25, f"Realistic Genesis vs MuJoCo swing drift {max_sw_r:.2f} deg")

    def test_02b_hook_coupling_torque_exact_sign_and_magnitude(self) -> None:
        """Under-belly hook lever arm torque tau_y = -h * T * sin(30 deg) must match theory in Genesis & MuJoCo."""
        import mujoco
        h_off, I_yy, th_h, stretch_t = 0.05, 0.02, math.radians(30.0), 0.005
        T_th = 1200.0 * stretch_t
        alpha_th = (-h_off * T_th * math.sin(th_h)) / I_yy  # -7.500 rad/s^2
        mp, mq, L, g = 0.35, 1.0, 1.0, 9.81

        re = RealisticSlungEnv(
            self.cfg, num_envs=1, device="cuda:0", mass_split="nominal", task_mode="straight", seed=1,
            hook_offset_m=h_off, action_delay_steps=0, motor_tau_range=(1e-4, 1e-4),
            thrust_eff_range=(1.0, 1.0), enable_gust_noise=False, enable_obs_noise=False,
        )
        re.drag_lin_q.zero_(); re.drag_quad_q = 0.0; re.drag_quad_p = 0.0
        re._fixed_wind_override = torch.zeros((1, 3), device=self.device)
        re.reset(masses=torch.tensor([mp], device=self.device))
        pq = re.backend.drone.get_pos().clone()
        pp = pq + torch.tensor([[(L + stretch_t) * math.sin(th_h), 0.0, -h_off - (L + stretch_t) * math.cos(th_h)]], device=self.device)
        re.backend.payload.set_pos(pp, zero_velocity=True)
        re.backend.drone.set_dofs_velocity(torch.zeros_like(re.backend.drone.get_dofs_velocity()))
        u_hov = torch.full((1, 4), math.sqrt((mq + mp) * g / 20.0), device=self.device)
        re.motor_u_phys.copy_(u_hov)
        re.backend.substeps = 1
        re._step_realistic_substeps(u_hov, torch.ones(1, dtype=torch.bool, device=self.device))
        wy_gen = re.backend.drone.get_ang()[0, 1].item() / 0.0025

        me = MuJoCoSlungEnv(
            self.cfg, self.device, cable_mode="kv_match", realistic=True,
            hook_offset_m=h_off, action_delay_steps=0, motor_tau=1e-4, thrust_eff=1.0, wind_xy=(0.0, 0.0),
        )
        me.drag_lin_q[:] = 0.0; me.drag_quad_q = 0.0; me.drag_quad_p = 0.0
        me.reset(mp, task_id=0)
        pq_m = me.data.qpos[0:3].copy()
        me.data.qpos[7:10] = pq_m + np.array([(L + stretch_t) * math.sin(th_h), 0.0, -h_off - (L + stretch_t) * math.cos(th_h)])
        me.data.qvel[:] = 0.0
        mujoco.mj_forward(me.model, me.data)
        F_qc = np.array([T_th * math.sin(th_h), 0.0, -T_th * math.cos(th_h)])
        me.data.xfrc_applied[:] = 0.0
        me.data.xfrc_applied[me.drone_bid, 0:3] = np.array([0.0, 0.0, (mq + mp) * g]) + F_qc
        me.data.xfrc_applied[me.drone_bid, 3:6] = np.cross(np.array([0.0, 0.0, -h_off]), F_qc)
        me.data.xfrc_applied[me.payload_bid, 0:3] = -F_qc
        mujoco.mj_step(me.model, me.data)
        wy_mj = float(me.data.qvel[4]) / 0.0025

        self.assertAlmostEqual(wy_gen, alpha_th, delta=0.05)
        self.assertAlmostEqual(wy_mj, alpha_th, delta=0.05)

    def test_03_lqr_care_linearization_matches_genesis_and_robust_stability(self) -> None:
        """Verify CARE (A,B) signs & magnitudes against Genesis finite-diff and closed-loop stability across OOD masses."""
        g_val = float(self.cfg["gravity"])
        L = float(self.cfg["cable_length"])
        m_q = float(self.cfg["quad_mass"])
        m_p0 = float(self.cfg["nominal_payload_mass"])

        # Finite-difference check on actual Genesis single-substep response to small swing q_x = +0.05
        env = SlungLoadEnv(self.cfg, num_envs=1, device="cuda:0", mass_split="nominal", task_mode="straight", seed=1)
        env.reset(masses=torch.tensor([m_p0], device=self.device))
        eps_q = 0.05
        pq0 = env.backend.drone.get_pos().clone()
        stretch0 = (m_p0 * g_val) / float(self.cfg["cable_stiffness"])
        pp_shift = pq0 + torch.tensor([[ (L + stretch0) * eps_q, 0.0, -(L + stretch0) * math.sqrt(1.0 - eps_q * eps_q) ]], device=self.device)
        env.backend.payload.set_pos(pp_shift, zero_velocity=True)
        env.backend.drone.set_dofs_velocity(torch.zeros_like(env.backend.drone.get_dofs_velocity()))
        # Step 1 physics substep at exact hover RPM
        u_hov = math.sqrt((m_q + m_p0) * g_val / 20.0)
        rpm = torch.full((1, 4), 20000.0 * u_hov, device=self.device)
        env.backend.drone.set_propellers_rpm(rpm)
        vq0 = env.backend.drone.get_vel()[0, 0].item()
        vp0 = env.backend.payload.get_vel()[0, 0].item()
        dt_p = env.backend.dt_phys
        # Apply cable force once and step 1 substep
        d = env.backend.payload.get_pos() - env.backend.drone.get_pos()
        r = d.norm(dim=-1, keepdim=True)
        qh = d / r
        T = float(self.cfg["cable_stiffness"]) * (r - L).clamp_min(0.0)
        env.backend.drone.apply_links_external_wrench(force=T * qh, links_idx_local=[0])
        env.backend.payload.apply_links_external_wrench(force=-T * qh, links_idx_local=[0])
        env.backend.scene.step()
        ax_q = (env.backend.drone.get_vel()[0, 0].item() - vq0) / dt_p
        ax_p = (env.backend.payload.get_vel()[0, 0].item() - vp0) / dt_p
        ddq_x = (ax_p - ax_q) / L
        # Compare against CARE A[1,2]*eps_q = (m_p0/m_q)*g*eps_q and A[3,2]*eps_q = -((m_q+m_p0)/m_q)*(g/L)*eps_q
        self.assertAlmostEqual(ax_q / eps_q, (m_p0 / m_q) * g_val, delta=0.25)
        self.assertAlmostEqual(ddq_x / eps_q, -((m_q + m_p0) / m_q) * (g_val / L), delta=0.35)

        # Verify closed-loop eigenvalues of A(m_p, tau) - B(tau) K are strictly Hurwitz across ALL OOD masses & lags
        gn = solve_nominal_slung_lqr(self.cfg)
        K = np.array([gn["kx"], gn["kv"], -gn["kq"], -gn["kqd"], gn["ka"]], dtype=np.float64)
        for mp in (0.08, 0.12, 0.25, 0.35, 0.45, 0.60, 0.65):
            for tau in (0.035, 0.065, 0.095):
                mu_act = (m_q + m_p0) / m_q  # mixer scales by nominal m_nom = m_q + m_p0
                rat_act = mp / m_q
                mu_pend = (m_q + mp) / m_q
                A_cl = np.array(
                    [
                        [0.0, 1.0, 0.0, 0.0, 0.0],
                        [0.0, 0.0, rat_act * g_val, 0.0, mu_act],
                        [0.0, 0.0, 0.0, 1.0, 0.0],
                        [0.0, 0.0, -mu_pend * g_val / L, 0.0, -mu_act / L],
                        [0.0, 0.0, 0.0, 0.0, -1.0 / tau],
                    ],
                    dtype=np.float64,
                )
                B_cl = np.array([[0.0], [0.0], [0.0], [0.0], [1.0 / tau]], dtype=np.float64)
                eigs = np.linalg.eigvals(A_cl - B_cl @ K[None, :])
                self.assertLess(float(np.max(np.real(eigs))), -0.60, f"Weak damping at mp={mp}, tau={tau}: {eigs}")

    def test_04_all_baselines_se2_so2_symmetry_and_masked_reset(self) -> None:
        """All 4 baseline controllers must be exact SE(2)/SO(2) equivariant and masked-reset isolated."""
        N = 4
        gen = torch.Generator(device=self.device).manual_seed(42)
        base_st = {
            "drone_pos": torch.randn((N, 3), device=self.device, generator=gen) + torch.tensor([1.0, -0.5, 2.0], device=self.device),
            "drone_vel": torch.randn((N, 3), device=self.device, generator=gen) * 0.5,
            "cable_dir": torch.tensor([[0.12, -0.08, -0.989], [-0.05, 0.15, -0.987], [0.2, 0.1, -0.974], [-0.1, -0.1, -0.990]], device=self.device),
            "cable_dir_rate": torch.randn((N, 3), device=self.device, generator=gen) * 0.3,
            "p_ref": torch.randn((N, 3), device=self.device, generator=gen) + torch.tensor([1.2, -0.4, 1.0], device=self.device),
            "v_ref": torch.randn((N, 3), device=self.device, generator=gen) * 0.4,
            "a_ref": torch.randn((N, 3), device=self.device, generator=gen) * 1.2,
            "prev_action": torch.randn((N, 3), device=self.device, generator=gen) * 0.8,
        }
        base_st["cable_dir"] = base_st["cable_dir"] / base_st["cable_dir"].norm(dim=-1, keepdim=True)
        base_st["payload_pos_obs"] = base_st["drone_pos"] + base_st["cable_dir"]

        ang = 1.234  # arbitrary SO(2) yaw angle
        c, s = math.cos(ang), math.sin(ang)
        Rz = torch.tensor([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], device=self.device)
        shift = torch.tensor([17.3, -9.4, 0.0], device=self.device)

        rot_st = {}
        shift_st = {}
        for k, v in base_st.items():
            rot_st[k] = v @ Rz.T
            shift_st[k] = v + shift if k in ("drone_pos", "p_ref", "payload_pos_obs") else v.clone()

        for cls in (GeometricSlungController, Geometric3DIController, FlatnessGeometric3DIController, NominalLQRFlatnessController):
            c1 = cls(N, self.cfg, self.device)
            c2 = cls(N, self.cfg, self.device)
            c3 = cls(N, self.cfg, self.device)
            for _ in range(3):
                a1 = c1.act(base_st)
                a2 = c2.act(rot_st)
                a3 = c3.act(shift_st)
            self.assertLess((a2 - (a1 @ Rz.T)).abs().max().item(), 1e-5, f"{cls.__name__} failed SO(2) equivariance")
            self.assertLess((a3 - a1).abs().max().item(), 1e-5, f"{cls.__name__} failed SE(2) shift invariance")

            # Partial masked reset must leave unmasked slots untouched
            c_ref = copy.deepcopy(c1)
            mask = torch.tensor([True, False, True, False], device=self.device)
            c1.reset(mask)
            a_after = c1.act(base_st)
            a_ref = c_ref.act(base_st)
            self.assertLess((a_after[~mask] - a_ref[~mask]).abs().max().item(), 1e-6, f"{cls.__name__} leaked masked reset")


if __name__ == "__main__":
    unittest.main()
