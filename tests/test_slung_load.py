"""G0 physics, state restoration, and isolation verification tests for SlungLoadEnv."""

from __future__ import annotations

import math
import unittest

import torch

from envs.slung_load import (
    SlungLoadEnv,
    load_slung_config,
    slung_reference,
    swing_metrics_from_cable,
)
from mbrl.utils import rotation


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required for Genesis G0 tests")
class SlungLoadG0Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = load_slung_config()
        cls.env = SlungLoadEnv(cls.cfg, num_envs=8, device="cuda:0", mass_split="train", task_mode="straight", seed=42)
        cls.device = cls.env.device

    def test_00_gravity_thrust_and_motor_torque_signs(self):
        # Free fall 10 steps (0.2s) with zero RPM
        self.env.reset(masses=torch.full((8,), 0.35, device=self.device))
        z0 = self.env.backend.drone.get_pos()[0, 2].item()
        zero_rpm = torch.zeros((8, 4), device=self.device)
        for _ in range(10):
            self.env.backend.step_substeps(zero_rpm)
        dz = self.env.backend.drone.get_pos()[0, 2].item() - z0
        expected_dz = -0.5 * 9.81 * (0.2 ** 2)
        self.assertAlmostEqual(dz, expected_dz, delta=0.015)

        # Differential motor torque signs: roll (+x: motors 0,1 > 2,3), pitch (+y: motors 1,2 > 0,3), yaw (+z: motors 0,2 > 1,3)
        base_rpm = torch.full((8, 4), 20000.0 * 0.7, device=self.device)
        for axis, idx_pos, idx_neg in [(0, (0, 1), (2, 3)), (1, (1, 2), (0, 3)), (2, (0, 2), (1, 3))]:
            self.env.reset(masses=torch.full((8,), 0.35, device=self.device))
            rpm = base_rpm.clone()
            for i in idx_pos:
                rpm[:, i] += 800.0
            for i in idx_neg:
                rpm[:, i] -= 800.0
            for _ in range(3):
                self.env.backend.step_substeps(rpm)
            ang = self.env.backend.drone.get_ang()[0, axis].item()
            self.assertGreater(ang, 0.01, f"Torque sign mismatch on axis {axis}: {ang}")

    def test_01_quaternion_frame_and_velocity_readwrite(self):
        # Non-identity quaternion (30 deg roll, 20 deg pitch)
        ang = torch.tensor([0.5236, 0.3491, -0.25], device=self.device)
        # Build unit quaternion via angle-axis
        theta = ang.norm()
        axis = ang / theta
        q = torch.cat((torch.cos(theta / 2)[None], axis * torch.sin(theta / 2)))
        R = rotation(q)
        self.assertLess((R.T @ R - torch.eye(3, device=self.device)).norm().item(), 1e-6)
        self.assertLess(abs(torch.linalg.det(R).item() - 1.0), 1e-6)

        # Write angular velocity to backend and read back immediately
        q_batch = q[None, :].repeat(8, 1)
        vel_in = torch.zeros((8, 6), device=self.device)
        vel_in[:, :3] = torch.tensor([0.3, -0.2, 0.1], device=self.device)
        vel_in[:, 3:] = torch.tensor([0.4, -0.5, 0.6], device=self.device)
        self.env.backend.drone.set_quat(q_batch, zero_velocity=False)
        self.env.backend.drone.set_dofs_velocity(vel_in)
        vel_out = self.env.backend.drone.get_dofs_velocity()
        self.assertLess((vel_out - vel_in).abs().max().item(), 1e-5)

    def test_02_hover_with_multiple_masses_and_tension(self):
        masses = torch.linspace(0.15, 0.55, 8, device=self.device)
        self.env.reset(masses=masses)
        g = float(self.cfg["gravity"])
        m_q = float(self.cfg["quad_mass"])
        m_nom = m_q + float(self.cfg["nominal_payload_mass"])
        # Exact hover acceleration command accounting for m_nom in inner mixer:
        # F_d_z = m_nom * (a_z + g) = (m_q + m_p) * g  =>  a_z = ((m_q + m_p)/m_nom - 1) * g
        a_hover = torch.zeros((8, 3), device=self.device)
        a_hover[:, 2] = ((m_q + masses) / m_nom - 1.0) * g
        for _ in range(50):
            _, _, info = self.env.step(a_hover)
        s = info["state"]
        z_err = (s["drone_pos"][:, 2] - (1.0 + self.env.L)).abs().max().item()
        t_rel = (info["tension_mean"] / (masses * g) - 1.0).abs().max().item()
        len_err = (s["cable_len"] - self.env.L).abs().max().item()
        self.assertLess(z_err, 0.015)
        self.assertLess(t_rel, 0.02)
        self.assertLess(len_err, 0.01)

    def test_03_unilateral_slack_freefall(self):
        masses = torch.full((8,), 0.35, device=self.device)
        self.env.reset(masses=masses)
        # Lift payload closer to drone so r = 0.7 m < L = 1.0 m
        st = self.env.get_full_state()
        st["payload_pos"][:, 2] = st["drone_pos"][:, 2] - 0.7
        self.env.set_full_state(st)
        a_zero = torch.zeros((8, 3), device=self.device)
        _, _, info = self.env.step(a_zero)
        self.assertEqual(info["tension_min"].max().item(), 0.0)
        self.assertEqual(info["tension_mean"].max().item(), 0.0)
        # Payload should free-fall: v_z ~ -g * dt = -0.1962 m/s
        vz = info["state"]["payload_vel"][:, 2].mean().item()
        self.assertAlmostEqual(vz, -9.81 * 0.02, delta=0.015)

    def test_04_small_pendulum_period(self):
        masses = torch.full((8,), 0.25, device=self.device)
        self.env.reset(masses=masses)
        theta0 = 0.12
        L = self.env.L
        st = self.env.get_full_state()
        pq = st["drone_pos"]
        st["payload_pos"][:, 0] = pq[:, 0] + L * math.sin(theta0)
        st["payload_pos"][:, 2] = pq[:, 2] - L * math.cos(theta0)
        self.env.set_full_state(st)

        g = float(self.cfg["gravity"])
        m_q = float(self.cfg["quad_mass"])
        u_hov = torch.sqrt((m_q + masses) * g / 20.0)[:, None].repeat(1, 4)
        rpm_hov = 20000.0 * u_hov

        xs = []
        for _ in range(180):
            self.env.backend.step_substeps(rpm_hov)
            d = self.env.backend.payload.get_pos()[0, 0] - self.env.backend.drone.get_pos()[0, 0]
            xs.append(d.item())
        crossings = [i * 0.02 for i in range(len(xs) - 1) if xs[i] > 0.0 and xs[i + 1] <= 0.0]
        self.assertGreaterEqual(len(crossings), 2)
        T_meas = crossings[1] - crossings[0]
        T_theory = 2.0 * math.pi * math.sqrt((m_q / (m_q + 0.25)) * L / g)
        self.assertLess(abs(T_meas - T_theory) / T_theory, 0.03)

    def test_05_masked_reset_isolation_and_full_state_replay(self):
        masses = torch.linspace(0.15, 0.55, 8, device=self.device)
        self.env.reset(masses=masses)
        act_seq = torch.zeros((60, 8, 3), device=self.device)
        act_seq[:, :, 0] = 1.0
        for k in range(20):
            self.env.step(act_seq[k])

        snap = self.env.get_full_state()
        # Run 40 more steps -> traj1
        for k in range(20, 60):
            _, _, info1 = self.env.step(act_seq[k])
        p1 = info1["state"]["payload_pos"].clone()
        q1 = info1["state"]["drone_pos"].clone()

        # Restore snapshot and replay same 40 steps -> traj2
        self.env.set_full_state(snap)
        for k in range(20, 60):
            _, _, info2 = self.env.step(act_seq[k])
        self.assertLess((p1 - info2["state"]["payload_pos"]).abs().max().item(), 1e-5)
        self.assertLess((q1 - info2["state"]["drone_pos"]).abs().max().item(), 1e-5)

        # Masked reset of first 4 envs must not touch last 4 envs
        before = self.env.get_full_state()
        mask = torch.tensor([True, True, True, True, False, False, False, False], device=self.device)
        self.env.reset(mask=mask)
        after = self.env.get_full_state()
        for k in ("drone_pos", "payload_pos", "drone_dofs_vel", "payload_dofs_vel", "payload_mass"):
            self.assertLess((before[k][4:] - after[k][4:]).abs().max().item(), 1e-6)

    def test_06_reference_continuity_and_obs_no_mass_leak(self):
        for tid in (0, 1):
            t = torch.linspace(0.0, 6.0, 301, device=self.device)
            p, v, a = slung_reference(t, tid, self.cfg)
            self.assertTrue(torch.isfinite(p).all() and torch.isfinite(v).all() and torch.isfinite(a).all())
            # Zero velocity and acceleration at start and after move duration
            self.assertLess(v[0].norm().item(), 1e-6)
            self.assertLess(v[-1].norm().item(), 1e-6)
            self.assertLess(a[-1].norm().item(), 1e-6)

        # Two envs with identical rigid state but different payload mass must produce identical obs
        self.env.reset(masses=torch.tensor([0.15, 0.55] * 4, device=self.device))
        st = self.env.get_full_state()
        st["drone_pos"][:] = st["drone_pos"][0:1]
        st["payload_pos"][:] = st["payload_pos"][0:1]
        self.env.set_full_state(st)
        obs = self.env.get_observations()
        self.assertLess((obs[0] - obs[1]).abs().max().item(), 1e-6)


class SlungValueAndControlUnitTests(unittest.TestCase):
    def setUp(self):
        self.cfg = load_slung_config()
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    def test_knot_decoder_respects_bounds_and_rate(self):
        from mbrl.slung_control import KnotDecoder

        dec = KnotDecoder(self.cfg, self.device)
        knots = torch.randn((4, dec.num_knots, 3), device=self.device) * 10.0
        prev = torch.zeros((4, 3), device=self.device)
        U = dec.decode(knots, prev)
        self.assertEqual(U.shape, (4, dec.horizon, 3))
        self.assertTrue((U >= dec.act_low - 1e-6).all() and (U <= dec.act_high + 1e-6).all())
        u_prev_seq = torch.cat((prev[:, None, :], U[:, :-1, :]), dim=1)
        max_du = (U - u_prev_seq).abs().max().item()
        self.assertLessEqual(max_du, dec.max_delta + 1e-5)

    def test_absorbing_failure_monotonicity(self):
        from mbrl.slung_control import compute_branch_labels

        H = int(self.cfg["knots"]["horizon"])
        step_comp = torch.full((3, H, 4), 0.2, device=self.device)
        step_fail = torch.zeros((3, H), dtype=torch.bool, device=self.device)
        step_fail[0, 2] = True   # early fail
        step_fail[1, 30] = True  # late fail
        # branch 2 is safe
        U = torch.zeros((3, H, 3), device=self.device)
        prev = torch.zeros((3, 3), device=self.device)
        lab = compute_branch_labels(step_comp, step_fail, U, prev, self.cfg)
        self.assertGreater(lab["J"][0].item(), lab["J"][1].item())
        self.assertGreater(lab["J"][1].item(), lab["J"][2].item())

    def test_history_buffer_reset_and_mask_invariance(self):
        from mbrl.seq_value import HistoryBuffer, SequenceValueNet

        L, D = 32, 33
        hb = HistoryBuffer(4, L, D, self.device)
        hb.push(torch.ones((4, D), device=self.device) * 5.0)
        hb.push(torch.ones((4, D), device=self.device) * 2.0)
        hb.reset(torch.tensor([True, False, False, False], device=self.device))
        hb.push(torch.ones((4, D), device=self.device) * 1.0)
        hist, pm = hb.get()
        # Env 0 has only 1 valid token (index L-1)
        self.assertEqual(int((~pm[0]).sum().item()), 1)
        self.assertEqual(hist[0, :-1].abs().max().item(), 0.0)

        # Mask invariance in encoder-only Transformer
        model = SequenceValueNet("hist_tf_decomp", D, 16, L, 6).to(self.device).eval()
        fut = torch.randn((4, 2, 6, 16), device=self.device)
        cu = torch.zeros((4, 2), device=self.device)
        with torch.no_grad():
            out1 = model(hist, pm, fut, cu, self.cfg)["J_hat"]
            hist_corrupt = hist.clone()
            hist_corrupt[pm] = 1e5
            out2 = model(hist_corrupt, pm, fut, cu, self.cfg)["J_hat"]
        self.assertLess((out1 - out2).abs().max().item(), 1e-5)


if __name__ == "__main__":
    unittest.main()
