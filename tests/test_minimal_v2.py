"""Unit tests for Minimal v2 (CrossAttnSequenceValueNet, D4 symmetry, SO(2) yaw frame, relative zero-anchor)."""

from __future__ import annotations

import math
import unittest

import torch

from envs.slung_load import load_slung_config
from mbrl.minimal_v2 import (
    CrossAttnSequenceValueNet,
    MinimalResidualMPPI,
    ObsV2Tracker,
    apply_d4,
    build_residual_future_tokens,
    d4_matrices,
    extract_yaw_rot,
)
from mbrl.slung_control import KnotDecoder


class MinimalV2UnitTests(unittest.TestCase):
    def setUp(self):
        self.cfg = load_slung_config()
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    def test_cross_attn_cache_matches_forward_and_mask_invariance(self):
        model = CrossAttnSequenceValueNet(hist_dim=34, fut_dim=16, history_len=32, num_knots=6).to(self.device).eval()
        B, L, M, K = 4, 32, 16, 6
        hist = torch.randn((B, L, 34), device=self.device)
        pm = torch.zeros((B, L), dtype=torch.bool, device=self.device)
        pm[0, :20] = True
        pm[1, :31] = True  # only 1 valid token
        hist[pm] = 0.0
        fut = torch.randn((B, M, K, 16), device=self.device)
        cu = torch.rand((B, M), device=self.device)

        with torch.no_grad():
            out_full = model(hist, pm, fut, cu, self.cfg)["J_hat"]
            kv, vm = model.encode_history(hist, pm)
            out_cached = model.score_from_cache(kv, vm, fut, cu, self.cfg)["J_hat"]
            self.assertLess((out_full - out_cached).abs().max().item(), 1e-5)

            # Corrupt padded history tokens with huge values -> output must be strictly invariant
            hist_corrupt = hist.clone()
            hist_corrupt[pm] = 1e5
            out_corrupt = model(hist_corrupt, pm, fut, cu, self.cfg)["J_hat"]
            self.assertLess((out_full - out_corrupt).abs().max().item(), 1e-5)

    def test_d4_group_closure_and_rot6d_conjugation(self):
        g_all = torch.arange(8, device=self.device)
        _, Q3, det = d4_matrices(g_all)
        # Valid SO(3) test matrix
        ang = torch.tensor([0.25, -0.35, 0.12], device=self.device)
        th = ang.norm()
        ax = ang / th
        Km = torch.tensor([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]], device=self.device)
        R = torch.eye(3, device=self.device) + math.sin(th) * Km + (1.0 - math.cos(th)) * (Km @ Km)

        h = torch.randn((8, 4, 34), device=self.device)
        h[:, :, 4:10] = R[:, :2].reshape(1, 1, 6)
        f = torch.randn((8, 2, 6, 16), device=self.device)
        h_tr, _ = apply_d4(h, f, g_all)
        R_conj = torch.einsum("bij,jk,bmk->bim", Q3, R, Q3)
        err = (h_tr[:, 0, 4:10].reshape(8, 3, 2) - R_conj[:, :, :2]).abs().max().item()
        self.assertLess(err, 1e-6)
        # Check det(R_conj) == +1 even for mirror elements
        self.assertLess((torch.linalg.det(R_conj) - 1.0).abs().max().item(), 1e-6)

    def test_yaw_aligned_frame_exact_so2_invariance(self):
        # Rotating an entire physical scenario by arbitrary continuous yaw psi=1.93 rad
        # must produce identical yaw-aligned ObsV2 and residual future tokens!
        psi = 1.93
        c, s_ang = math.cos(psi), math.sin(psi)
        Rz = torch.tensor([[c, -s_ang, 0.0], [s_ang, c, 0.0], [0.0, 0.0, 1.0]], device=self.device)
        # Pitch 15 deg at yaw=0 vs rotated by Rz(psi)
        a_p = 0.26
        R0 = torch.tensor([[math.cos(a_p), 0.0, math.sin(a_p)], [0.0, 1.0, 0.0], [-math.sin(a_p), 0.0, math.cos(a_p)]], device=self.device)
        R1 = Rz @ R0

        def _make_state(rot_mat, R_cur):
            def _r(v):
                return (rot_mat @ v)[None, :]
            return {
                "drone_pos": _r(torch.tensor([1.2, -0.5, 2.0], device=self.device)),
                "drone_vel": _r(torch.tensor([1.5, 0.3, -0.2], device=self.device)),
                "drone_R": R_cur[None, :, :],
                "drone_omega_body": torch.tensor([[0.1, -0.4, 0.05]], device=self.device),
                "cable_dir": _r(torch.tensor([-0.2, 0.1, -0.974679], device=self.device)),
                "cable_dir_rate": _r(torch.tensor([0.3, -0.2, 0.04], device=self.device)),
                "payload_pos_obs": _r(torch.tensor([1.0, -0.4, 1.02], device=self.device)),
                "payload_vel_obs": _r(torch.tensor([1.8, 0.1, -0.16], device=self.device)),
                "p_ref": _r(torch.tensor([1.3, -0.5, 1.0], device=self.device)),
                "v_ref": _r(torch.tensor([1.6, 0.0, 0.0], device=self.device)),
                "a_ref": _r(torch.tensor([0.8, 0.2, 0.0], device=self.device)),
                "prev_action": _r(torch.tensor([0.9, -0.1, 0.2], device=self.device)),
            }

        s0 = _make_state(torch.eye(3, device=self.device), R0)
        s1 = _make_state(Rz, R1)
        t0 = ObsV2Tracker(1, 0.02, self.device, yaw_aligned=True)
        t1 = ObsV2Tracker(1, 0.02, self.device, yaw_aligned=True)
        o0 = t0.reset(s0)
        o1 = t1.reset(s1)
        self.assertLess((o0 - o1).abs().max().item(), 1e-5)

        # Future tokens invariance
        dec = KnotDecoder(self.cfg, self.device)
        dk = torch.randn((1, 4, dec.num_knots, 3), device=self.device)
        rp0 = torch.randn((1, dec.num_knots, 9), device=self.device)
        rp1 = torch.cat(
            (
                torch.einsum("ij,bkj->bki", Rz, rp0[..., 0:3]),
                torch.einsum("ij,bkj->bki", Rz, rp0[..., 3:6]),
                torch.einsum("ij,bkj->bki", Rz, rp0[..., 6:9]),
            ),
            dim=-1,
        )
        ft0 = build_residual_future_tokens(dk, rp0, s0["drone_pos"], dec.knot_indices, 0.02, s0["drone_R"])
        ft1 = build_residual_future_tokens(dk, rp1, s1["drone_pos"], dec.knot_indices, 0.02, s1["drone_R"])
        self.assertLess((ft0 - ft1).abs().max().item(), 1e-5)

    def test_relative_zero_anchor_suppresses_tiny_noise_gains(self):
        dec = KnotDecoder(self.cfg, self.device)
        mppi = MinimalResidualMPPI(self.cfg, dec, self.device, num_samples=16)
        # Cost function where candidate 0 has cost 100.0 and others have 99.0 (only 1% lower)
        def _sc(dk, dU):
            M = dk.shape[1]
            c = torch.full((2, M), 99.0, device=self.device)
            if M > 1:
                c[:, 0] = 100.0
            else:
                c[:, 0] = 99.0  # mean is 1% better than 100.0
            return c
        da_2pct, dg = mppi.select(2, _sc, use_zero_anchor=True, rel_anchor_margin=0.02)
        self.assertEqual(da_2pct.abs().max().item(), 0.0)
        self.assertEqual(dg["use_res"].sum().item(), 0.0)

    def test_geometric_3di_d4_equivariance(self):
        from mbrl.minimal_v2 import Geometric3DIController

        g_all = torch.arange(8, device=self.device)
        _, Q3, _ = d4_matrices(g_all)
        ctrl = Geometric3DIController(8, self.cfg, self.device)
        base_s = {
            "drone_pos": torch.tensor([1.0, -0.4, 2.05], device=self.device),
            "drone_vel": torch.tensor([0.8, -0.3, 0.1], device=self.device),
            "cable_dir": torch.tensor([-0.15, 0.10, -0.9836], device=self.device),
            "cable_dir_rate": torch.tensor([0.2, -0.1, 0.02], device=self.device),
            "payload_pos_obs": torch.tensor([0.85, -0.30, 1.02], device=self.device),
            "p_ref": torch.tensor([1.1, -0.2, 1.0], device=self.device),
            "v_ref": torch.tensor([0.1, 0.05, 0.0], device=self.device),
            "a_ref": torch.tensor([0.3, -0.2, 0.0], device=self.device),
        }
        s_rot = {k: torch.einsum("bij,j->bi", Q3, v) for k, v in base_s.items()}
        a_out = ctrl.act(s_rot)
        a_exp = torch.einsum("bij,j->bi", Q3, a_out[0])
        self.assertLess((a_out - a_exp).abs().max().item(), 1e-5)

        from mbrl.minimal_v2 import FlatnessGeometric3DIController, NominalLQRFlatnessController
        fctrl = FlatnessGeometric3DIController(8, self.cfg, self.device)
        fa_out = fctrl.act(s_rot)
        fa_exp = torch.einsum("bij,j->bi", Q3, fa_out[0])
        self.assertLess((fa_out - fa_exp).abs().max().item(), 1e-5)

        s_rot_lqr = dict(s_rot)
        s_rot_lqr["prev_action"] = torch.einsum("bij,j->bi", Q3, torch.tensor([0.4, -0.2, 0.1], device=self.device))
        lctrl = NominalLQRFlatnessController(8, self.cfg, self.device)
        la_out = lctrl.act(s_rot_lqr)
        la_exp = torch.einsum("bij,j->bi", Q3, la_out[0])
        self.assertLess((la_out - la_exp).abs().max().item(), 1e-5)


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required for RealisticSlungEnv tests")
class RealisticSlungEnvTests(unittest.TestCase):
    def test_realistic_restore_determinism_and_d4_symmetry(self):
        import copy
        from envs.slung_load_realistic import RealisticSlungEnv
        from mbrl.slung_control import compute_step_components

        cfg = copy.deepcopy(load_slung_config())
        cfg["acceptance"]["corridor_xy_margin_m"] = 100.0
        device = torch.device("cuda:0")
        env = RealisticSlungEnv(
            cfg, num_envs=8, device="cuda:0", mass_split="train", task_mode="straight", seed=11,
            enable_gust_noise=False, enable_obs_noise=False,
        )
        # 1. Exact full-state restore determinism with lag + delay + hook + drag + wind + eff
        env.reset(masses=torch.linspace(0.15, 0.55, 8, device=device))
        a_seq = torch.randn((35, 8, 3), device=device, generator=torch.Generator(device=device).manual_seed(9))
        for k in range(10):
            env.step(a_seq[k])
        snap = env.get_full_state()
        for k in range(10, 35):
            _, _, i1 = env.step(a_seq[k])
        p1 = i1["state"]["payload_pos"].clone()
        env.set_full_state(snap)
        for k in range(10, 35):
            _, _, i2 = env.step(a_seq[k])
        self.assertLess((p1 - i2["state"]["payload_pos"]).abs().max().item(), 1e-5)

        # 2. 8-way D4 symmetry with all 5 realistic physical effects active
        g_all = torch.arange(8, device=device)
        _, Q3, _ = d4_matrices(g_all)
        env.reset(masses=torch.full((8,), 0.35, device=device))
        env.motor_tau.fill_(0.030)
        env.thrust_eff.fill_(0.94)
        env.wind_mean.copy_(torch.einsum("bij,j->bi", Q3, torch.tensor([2.0, -1.0, 0.0], device=device)))
        env.wind_gust.zero_()
        comps = []
        for step in range(40):
            ts = step * float(cfg["dt"])
            ab = torch.tensor([2.0 * math.sin(2.5 * ts), 1.2 * math.cos(3.0 * ts), 0.4 * math.sin(2.0 * ts)], device=device)
            _, _, info = env.step(torch.einsum("bij,j->bi", Q3, ab))
            s = info["state"]
            pr = torch.einsum("bij,j->bi", Q3, s["p_ref"][0])
            vr = torch.einsum("bij,j->bi", Q3, s["v_ref"][0])
            comps.append(compute_step_components(s["payload_pos"], s["payload_vel"], s["swing_angle"], s["swing_vel"], pr, vr, cfg))
        Jg = torch.stack(comps, dim=1).sum(dim=(1, 2))
        spread = ((Jg - Jg[0]).abs() / Jg[0].clamp_min(1e-6)).max().item()
        self.assertLess(spread, 0.005)


if __name__ == "__main__":
    unittest.main()
