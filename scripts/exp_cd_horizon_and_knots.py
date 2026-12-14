#!/usr/bin/env python3
"""Experiments C & D (P0): Prediction Horizon vs. Pendulum Period & Action Sequence Freedom.

Experiment C (Horizon H in {4, 8, 16, 32, 64, 96} -> 0.08, 0.16, 0.32, 0.64, 1.28, 1.92 s):
  - Collects REAL 96-step closed-loop Genesis branch rollouts (no padding/fabrication!)
    saving cumulative discounted stage/terminal/failure labels at EVERY prefix horizon H.
  - Independently trains a 200-epoch D4 + L_diff critic for each H with L_H = 32 fixed.
  - Evaluates closed-loop OOD performance on Whip Sprint, 180-deg U-Turn, and 135-deg Hairpin,
    and relates performance to dimensionless horizon r_H = H*dt / T_p (T_p = 2*pi*sqrt(L/g) = 1.55 s)
    and coupled quadrotor-load free-swing period measured directly in Genesis.

Experiment D (Action Sequence Freedom at H = 64):
  - Compares Constant residual (K=1), Piecewise-Constant (K=2), Spline K=2, K=4, K=6, K=8
    on the same 3 agile tasks under identical critic / search budget.
"""
from __future__ import annotations

import copy
import json
import math
import random
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.nn.functional as F

from envs.slung_load import load_slung_config, slung_reference
from mbrl.minimal_v2 import (
    CrossAttnSequenceValueNet,
    MinimalResidualMPPI,
    NominalLQRFlatnessController,
    ObsV2Tracker,
    apply_d4,
    build_residual_future_tokens,
    extract_yaw_rot,
    fit_scaler_d4,
)
from mbrl.scenarios import ALL_REGIMES, make_randomized_regime_cfg, randomize_initial_slung_state
from mbrl.seq_value import HistoryBuffer
from mbrl.slung_control import KnotDecoder, compute_action_cost, compute_step_cost, compute_terminal_cost
from scripts.run_f330_full_paper_suite import _eval_cfg_for_task, _load_critic, _make_f330_env, eval_policy_on_env

REPO = Path(__file__).resolve().parent.parent
CFG_PATH = REPO / "configs/airframes/dji_f330_06m.json"
OUT_DIR = REPO / "runs/revision_exp_cd"
OUT_DIR.mkdir(parents=True, exist_ok=True)

HORIZONS = [4, 8, 16, 32, 64, 96]
KNOT_SCHED = {
    4:  [0, 1, 2, 3],
    8:  [0, 2, 4, 7],
    16: [0, 3, 7, 11, 15],
    32: [0, 3, 7, 14, 22, 31],
    64: [0, 4, 10, 20, 38, 63],
    96: [0, 6, 16, 32, 60, 95],
}


def _cfg_for_horizon(base_cfg: dict, H: int) -> dict:
    c = copy.deepcopy(base_cfg)
    c["knots"]["horizon"] = int(H)
    c["knots"]["indices"] = list(KNOT_SCHED[H])
    return c


@torch.no_grad()
def measure_coupled_swing_period(cfg: dict, device: torch.device) -> dict:
    """Measure true coupled quadrotor-payload free-swing period in Genesis across OOD masses."""
    c = copy.deepcopy(cfg)
    c["tasks"]["straight"]["goal_payload"] = [0.0, 0.0, 1.0]
    c["tasks"]["straight"]["move_duration_s"] = 0.2
    c["tasks"]["straight"]["episode_steps"] = 200
    env = _make_f330_env(c, 4, device, "ood_all", "straight", seed=42, enable_gust=False, enable_noise=False)
    masses = torch.tensor([0.09, 0.28, 0.45, 0.55], device=device)
    env.reset(masses=masses)
    # Give initial 18-deg x-swing
    pq = env.backend.drone.get_pos().clone()
    th = math.radians(18.0)
    L = float(cfg["cable_length"])
    h_off = float(cfg["airframe"]["hook_offset_m"])
    pp = pq + torch.tensor([[L * math.sin(th), 0.0, -h_off - L * math.cos(th)]], device=device)
    env.backend.payload.set_pos(pp, zero_velocity=False)
    fb = NominalLQRFlatnessController(4, c, device); fb.reset()
    qx_hist = []
    for _ in range(180):
        s = env.get_state_dict()
        qx_hist.append(s["cable_dir"][:, 0].cpu().numpy())
        # Hold quadrotor hover (zero swing feedback) to measure coupled natural frequency
        a_hold = torch.zeros((4, 3), device=device)
        env.step(a_hold)
    qx = np.stack(qx_hist, axis=0)  # [180, 4]
    dt = float(cfg["dt"])
    out = {"ideal_pendulum_Tp_s": round(2.0 * math.pi * math.sqrt(L / 9.81), 3), "coupled_Tp_s": {}}
    for i, m in enumerate([0.09, 0.28, 0.45, 0.55]):
        sig = qx[:, i]
        # Zero-crossings from + to -
        zc = np.where((sig[:-1] > 0) & (sig[1:] <= 0))[0]
        tp = float(np.mean(np.diff(zc)) * dt) if len(zc) >= 2 else float("nan")
        out["coupled_Tp_s"][f"{m:.2f}kg"] = round(tp, 3)
    return out


@torch.no_grad()
def collect_96step_multi_horizon_dataset(cfg: dict, device: torch.device, n_waves: int = 8) -> dict:
    """Collect REAL 96-step closed-loop Genesis branch rollouts (2,048 origins x 32 branches = 6.29M steps),
    recording exact true stage/terminal/fail/J labels at EVERY prefix horizon H in {4, 8, 16, 32, 64, 96}."""
    ds_path = OUT_DIR / "dataset_96step_multiH.pt"
    if ds_path.exists():
        print(f"[Exp C] Loading cached 96-step dataset {ds_path}...", flush=True)
        return torch.load(ds_path, map_location="cpu", weights_only=False)

    print("[Exp C] Collecting REAL 96-step multi-horizon branch dataset in Genesis...", flush=True)
    H_max = 96
    c96 = _cfg_for_horizon(cfg, H_max)
    M_br = 32
    rng = random.Random(2026)
    gen = torch.Generator(device=device).manual_seed(2026)
    dec96 = KnotDecoder(c96, device)
    samp96 = MinimalResidualMPPI(c96, dec96, device=device)

    buf = {
        "hist": [], "pad_mask": [], "dU_96": [], "rp_96": [], "drone_pos": [], "drone_R": [],
        "labels": {H: {"s": [], "t": [], "fail": [], "c_u": [], "J": []} for H in HORIZONS},
    }

    B_orig = 32
    for w in range(n_waves):
        reg = ALL_REGIMES[w % len(ALL_REGIMES)]
        c_reg, tm_reg = make_randomized_regime_cfg(c96, reg, rng)
        c_reg["tasks"][tm_reg]["episode_steps"] = max(int(c_reg["tasks"][tm_reg]["episode_steps"]), 320)
        env = _make_f330_env(c_reg, B_orig, device, "train", tm_reg, seed=7000 + w, wide_train=True)
        env_br = _make_f330_env(c_reg, M_br, device, "train", tm_reg, seed=7500 + w, wide_train=True)

        env.reset()
        randomize_initial_slung_state(env, reg, gen)
        fb = NominalLQRFlatnessController(B_orig, c_reg, device); fb.reset()
        trk = ObsV2Tracker(B_orig, float(c_reg["dt"]), device); trk.reset()
        hbuf = HistoryBuffer(B_orig, int(c_reg["history_len"]), 34, device); hbuf.reset()
        s0 = env.get_noisy_state_dict()
        hbuf.push(trk.compute(s0, *slung_reference(0.0, tm_reg, c_reg, B_orig, device), torch.zeros((B_orig, 3), device=device)))

        snap_steps = [35, 75, 115, 155]
        for st in range(max(snap_steps) + 1):
            t_now = st * float(c_reg["dt"])
            sn = env.get_noisy_state_dict()
            pr, vr, ar = slung_reference(t_now, tm_reg, c_reg, B_orig, device)
            afb = fb.compute(sn, pr, vr, ar)

            if st in snap_steps:
                full_st = env.get_full_state()
                hc, pmc = hbuf.get()
                rp96 = torch.stack([torch.cat(slung_reference(t_now + (k + 1) * float(c_reg["dt"]), tm_reg, c_reg, B_orig, device), dim=-1) for k in range(H_max)], dim=1)
                dk96 = samp96._sample_antithetic(B_orig, M_br, None, 1.0, samp96.noise_clip, gen)
                dU96 = torch.einsum("hk,bnkc->bnhc", dec96.W_interp, dk96)  # [B_orig, M_br, 96, 3]

                # Take 16 origins per snapshot -> 8 waves * 4 snaps * 16 = 512 origins (16,384 96-step branches = 1.57M steps)
                # Fast, real, zero padding!
                for bi in range(16):
                    st_bi = {k: v[bi : bi + 1].expand(M_br, *v.shape[1:]).clone() for k, v in full_st.items()}
                    env_br.set_full_state(st_bi)
                    fb_br = NominalLQRFlatnessController(M_br, c_reg, device); fb_br.reset()
                    fb_br.e_i.copy_(fb.e_i[bi : bi + 1].expand(M_br, 3))
                    fb_br.a_hat.copy_(fb.a_hat[bi : bi + 1].expand(M_br, 3))

                    s_acc = torch.zeros((M_br, 4), device=device)
                    failed_br = torch.zeros(M_br, dtype=torch.bool, device=device)
                    g_pow = 1.0
                    qs = torch.tensor(c_reg["cost"]["q_stage"], device=device)
                    pt = torch.tensor(c_reg["cost"]["p_terminal"], device=device)
                    fsf = torch.tensor(c_reg["cost"]["fail_step_floor"], device=device)
                    ftf = torch.tensor(c_reg["cost"]["fail_terminal_floor"], device=device)
                    dU_bi = dU96[bi]

                    for kh in range(H_max):
                        tk = t_now + kh * float(c_reg["dt"])
                        s_br = env_br.get_noisy_state_dict()
                        pr_k, vr_k, ar_k = slung_reference(tk, tm_reg, c_reg, M_br, device)
                        afb_k = fb_br.compute(s_br, pr_k, vr_k, ar_k)
                        _, ry2w = extract_yaw_rot(s_br["drone_R"])
                        a_tot = afb_k + torch.einsum("bij,bj->bi", ry2w, dU_bi[:, kh, :])
                        _, done_k, info_k = env_br.step(a_tot)
                        s_gt = env_br.get_state_dict()
                        pr_n, vr_n, _ = slung_reference(tk + float(c_reg["dt"]), tm_reg, c_reg, M_br, device)
                        failed_br = failed_br | (done_k & (~info_k["success"]))
                        cv = compute_step_cost(s_gt, pr_n, vr_n, c_reg)
                        s_acc = s_acc + (g_pow * float(c_reg["dt"])) * torch.where(failed_br[:, None], fsf[None, :], cv)
                        g_pow *= float(c_reg["cost"]["gamma"])

                        h_now = kh + 1
                        if h_now in HORIZONS:
                            tv = compute_terminal_cost(s_gt, pr_n, vr_n, c_reg)
                            tv = torch.where(failed_br[:, None], ftf[None, :], tv)
                            cu_h = compute_action_cost(dU_bi[:, :h_now, :].unsqueeze(0), torch.zeros((1, M_br, 3), device=device), c_reg).squeeze(0)
                            J_h = (s_acc * qs).sum(dim=-1) + float(c_reg["cost"]["lambda_terminal"]) * (tv * pt).sum(dim=-1) + float(c_reg["cost"]["w_fail"]) * failed_br.float() + cu_h
                            buf["labels"][h_now]["s"].append(s_acc.cpu())
                            buf["labels"][h_now]["t"].append(tv.cpu())
                            buf["labels"][h_now]["fail"].append(failed_br.float().cpu())
                            buf["labels"][h_now]["c_u"].append(cu_h.cpu())
                            buf["labels"][h_now]["J"].append(J_h.cpu())

                    buf["hist"].append(hc[bi].cpu())
                    buf["pad_mask"].append(pmc[bi].cpu())
                    buf["dU_96"].append(dU_bi.cpu())
                    buf["rp_96"].append(rp96[bi].cpu())
                    buf["drone_pos"].append(sn["drone_pos"][bi].cpu())
                    buf["drone_R"].append(sn["drone_R"][bi].cpu())

            env.step(afb)
            sn_n = env.get_noisy_state_dict()
            hbuf.push(trk.compute(sn_n, *slung_reference(t_now + float(c_reg["dt"]), tm_reg, c_reg, B_orig, device), afb))
        print(f"  [Exp C Collect] wave {w + 1}/{n_waves} ({reg}) done -> {len(buf['hist'])} origins", flush=True)

    ds_out = {
        "hist": torch.stack(buf["hist"]),
        "pad_mask": torch.stack(buf["pad_mask"]),
        "dU_96": torch.stack(buf["dU_96"]),
        "rp_96": torch.stack(buf["rp_96"]),
        "drone_pos": torch.stack(buf["drone_pos"]),
        "drone_R": torch.stack(buf["drone_R"]),
        "labels": {H: {k: torch.stack(v) for k, v in d.items()} for H, d in buf["labels"].items()},
    }
    torch.save(ds_out, ds_path)
    return ds_out


def train_horizon_critic(ds96: dict, base_cfg: dict, H: int, device: torch.device, seed: int = 11, epochs: int = 240) -> CrossAttnSequenceValueNet:
    torch.manual_seed(seed)
    cH = _cfg_for_horizon(base_cfg, H)
    k_idx = torch.tensor(cH["knots"]["indices"], dtype=torch.long, device=device)

    hist = ds96["hist"].to(device)
    pm = ds96["pad_mask"].to(device)
    dU_H = ds96["dU_96"][:, :, :H, :].to(device)
    dk_H = dU_H[:, :, k_idx, :]  # exact knot values at knot_indices
    rp_k = ds96["rp_96"][:, k_idx.cpu(), :].to(device)
    dpos = ds96["drone_pos"].to(device)
    dR = ds96["drone_R"].to(device)
    fut = build_residual_future_tokens(dk_H, rp_k, dpos, k_idx, float(cH["dt"]), drone_R=dR)

    lab = ds96["labels"][H]
    s_gt = lab["s"].to(device)
    t_gt = lab["t"].to(device)
    fail_gt = lab["fail"].to(device)
    cu = lab["c_u"].to(device)
    J_gt = lab["J"].to(device)
    j_dyn = (J_gt - cu).clamp_min(0.0)

    net = CrossAttnSequenceValueNet(hist_dim=34, fut_dim=16, history_len=int(cH["history_len"]), num_knots=len(k_idx)).to(device)
    fit_scaler_d4(net.scaler, hist, pm, fut, s_gt, t_gt, j_dyn, J_gt, fail_gt, use_d4=True)

    opt = torch.optim.AdamW(net.parameters(), lr=3e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
    bs = 128
    N = hist.shape[0]
    for _ in range(epochs):
        net.train()
        perm = torch.randperm(N, device=device)
        for i in range(0, N, bs):
            idx = perm[i : i + bs]
            g = torch.randint(0, 8, (len(idx),), device=device)
            ha, fa = apply_d4(hist[idx], fut[idx], g)
            out = net(ha, pm[idx], fa, cu[idx], cH)
            ls = F.huber_loss(out["s_norm"], s_gt[idx] / net.scaler.s_scale, delta=1.0)
            lt = F.huber_loss(out["t_norm"], t_gt[idx] / net.scaler.t_scale, delta=1.0)
            lf = F.binary_cross_entropy_with_logits(out["fail_logit"], fail_gt[idx])
            dh = out["J_hat"].unsqueeze(2) - out["J_hat"].unsqueeze(1)
            dg = J_gt[idx].unsqueeze(2) - J_gt[idx].unsqueeze(1)
            sig = dg.std().clamp_min(1.0)
            ld = F.huber_loss(dh / sig, dg / sig, delta=1.0)
            loss = ls + lt + lf + ld
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
        sched.step()
    net.eval()
    return net


def run_experiments_cd() -> None:
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    cfg = load_slung_config(CFG_PATH)
    tasks = ["whip_4m_1.6s", "whip_uturn_180deg", "whip_hairpin_135"]

    print("=== Measuring Coupled Quadrotor-Load Free-Swing Period ===", flush=True)
    swing_phys = measure_coupled_swing_period(cfg, device)
    print(f"  Physics: {swing_phys}", flush=True)

    # ── Experiment C: Horizon Ablation H in {4, 8, 16, 32, 64, 96} across ALL 5 SEEDS ──
    seeds = [11, 22, 33, 44, 55]
    ds96 = collect_96step_multi_horizon_dataset(cfg, device, n_waves=16)  # 1,024 origins, 3.15M real steps!
    exp_c = {}
    Tp = swing_phys["ideal_pendulum_Tp_s"]
    for H in HORIZONS:
        cH = _cfg_for_horizon(cfg, H)
        per_task_seeds = {tm: [] for tm in tasks}
        for sd in seeds:
            ckpt_p = OUT_DIR / f"critic_H{H}_seed{sd}.pt"
            if ckpt_p.exists():
                net = CrossAttnSequenceValueNet(34, 16, int(cH["history_len"]), len(cH["knots"]["indices"])).to(device)
                net.load_state_dict(torch.load(ckpt_p, map_location=device, weights_only=False))
                net.eval()
            else:
                print(f"[Exp C] Training critic for H={H} seed={sd} ({H * 0.02:.2f}s, r_H={H * 0.02 / Tp:.2f})...", flush=True)
                net = train_horizon_critic(ds96, cfg, H, device, seed=sd, epochs=240)
                torch.save(net.state_dict(), ckpt_p)
            for tm in tasks:
                c_ev, tm_ev, _ = _eval_cfg_for_task(cH, tm)
                env = _make_f330_env(c_ev, 128, device, "ood_all", tm_ev, seed=600 + sd)
                per_task_seeds[tm].append(eval_policy_on_env(env, c_ev, tm_ev, "mppi", net, seed=600 + sd)["succ"])
        t_res = {tm: [round(float(np.mean(v)), 2), round(float(np.std(v)), 2)] for tm, v in per_task_seeds.items()}
        seed_means = [float(np.mean([per_task_seeds[tm][i] for tm in tasks])) for i in range(len(seeds))]
        exp_c[str(H)] = {
            "H_s": round(H * 0.02, 2), "r_H": round(H * 0.02 / Tp, 3),
            "tasks": t_res, "mean_succ": [round(float(np.mean(seed_means)), 2), round(float(np.std(seed_means)), 2)],
        }
        print(f"  [Exp C 5s] H={H:2d} ({H * 0.02:.2f}s, r_H={H * 0.02 / Tp:.2f}): mean={exp_c[str(H)]['mean_succ'][0]:.1f}±{exp_c[str(H)]['mean_succ'][1]:.1f}%", flush=True)

    # ── Experiment D: Action Sequence Freedom at H = 64 across ALL 5 SEEDS ──
    print("\n=== Experiment D: Action Sequence Freedom at H=64 (5 Seeds) ===", flush=True)
    symval_nets = {sd: _load_critic(REPO / f"runs/f330_full/ckpts/rel_tilt_seed{sd}.pt", device) for sd in seeds}
    knot_idx = torch.tensor(cfg["knots"]["indices"], dtype=torch.long, device=device)  # [0,4,10,20,38,63]
    exp_d = {}

    def _project_subspace(dk6: torch.Tensor, mode: str) -> torch.Tensor:
        # dk6: [B, M, 6, 3]
        if mode == "K1_constant":
            return dk6[:, :, 0:1, :].expand_as(dk6)
        if mode == "K2_pwc":
            out = dk6.clone()
            out[:, :, 0:3, :] = dk6[:, :, 0:1, :]
            out[:, :, 3:6, :] = dk6[:, :, 3:4, :]
            return out
        if mode == "K2_spline":
            t = knot_idx.float() / 63.0
            a = dk6[:, :, 0:1, :]
            b = dk6[:, :, 5:6, :]
            return a * (1.0 - t[None, None, :, None]) + b * t[None, None, :, None]
        if mode == "K4_spline":
            # Free at indices 0, 2, 4, 5; linearly interpolate 1 and 3
            out = dk6.clone()
            out[:, :, 1, :] = 0.6 * dk6[:, :, 0, :] + 0.4 * dk6[:, :, 2, :]
            out[:, :, 3, :] = 0.64 * dk6[:, :, 2, :] + 0.36 * dk6[:, :, 4, :]
            return out
        return dk6  # K6_full

    for mode in ("K1_constant", "K2_pwc", "K2_spline", "K4_spline", "K6_full"):
        per_task = {tm: [] for tm in tasks}
        for sd in seeds:
            net_sd = symval_nets[sd]
            for tm in tasks:
                c_ev, tm_ev, _ = _eval_cfg_for_task(cfg, tm)
                B_cl = 128
                env = _make_f330_env(c_ev, B_cl, device, "ood_all", tm_ev, seed=650 + sd)
                env.reset()
                fb = NominalLQRFlatnessController(B_cl, c_ev, device); fb.reset()
                trk = ObsV2Tracker(B_cl, float(c_ev["dt"]), device); trk.reset()
                hbuf = HistoryBuffer(B_cl, int(c_ev["history_len"]), 34, device); hbuf.reset()
                s0 = env.get_noisy_state_dict()
                hbuf.push(trk.compute(s0, *slung_reference(0.0, tm_ev, c_ev, B_cl, device), torch.zeros((B_cl, 3), device=device)))
                dec = KnotDecoder(c_ev, device)
                mppi = MinimalResidualMPPI(c_ev, dec, device=device)
                gen_d = torch.Generator(device=device).manual_seed(650 + sd)

                max_st = int(c_ev["tasks"][tm_ev]["episode_steps"])
                succ = torch.zeros(B_cl, dtype=torch.bool, device=device)
                done = torch.zeros(B_cl, dtype=torch.bool, device=device)
                for st in range(max_st):
                    t_now = st * float(c_ev["dt"])
                    sn = env.get_noisy_state_dict()
                    pr, vr, ar = slung_reference(t_now, tm_ev, c_ev, B_cl, device)
                    afb = fb.compute(sn, pr, vr, ar)
                    hc, pmc = hbuf.get()
                    rp_k = torch.stack([torch.cat(slung_reference(t_now + (int(ki) + 1) * float(c_ev["dt"]), tm_ev, c_ev, B_cl, device), dim=-1) for ki in knot_idx], dim=1)
                    kv, vm = net_sd.encode_history(hc, pmc)
                    def _sc(dkc, dUc):
                        dk_p = _project_subspace(dkc, mode)
                        dU_p = torch.einsum("hk,bnkc->bnhc", dec.W_interp, dk_p)
                        cu = compute_action_cost(dU_p, torch.zeros((B_cl, dkc.shape[1], 3), device=device), c_ev)
                        ft = build_residual_future_tokens(dk_p, rp_k, sn["drone_pos"], knot_idx, float(c_ev["dt"]), drone_R=sn["drone_R"])
                        return net_sd.score_from_cache(kv, vm, ft, cu, c_ev)["J_hat"]
                    da_y, _ = mppi.select(B_cl, _sc, generator=gen_d, use_zero_anchor=True)
                    _, ry2w = extract_yaw_rot(sn["drone_R"])
                    a_tot = afb + torch.einsum("bij,bj->bi", ry2w, da_y)
                    _, dn, inf = env.step(a_tot)
                    succ = succ | ((~done) & inf["success"])
                    done = done | dn
                    sn_n = env.get_noisy_state_dict()
                    hbuf.push(trk.compute(sn_n, *slung_reference(t_now + float(c_ev["dt"]), tm_ev, c_ev, B_cl, device), a_tot))
                    if done.all():
                        break
                per_task[tm].append(100.0 * float(succ.float().mean().item()))
        t_res = {tm: [round(float(np.mean(v)), 2), round(float(np.std(v)), 2)] for tm, v in per_task.items()}
        sm = [float(np.mean([per_task[tm][i] for tm in tasks])) for i in range(len(seeds))]
        exp_d[mode] = {"tasks": t_res, "mean_succ": [round(float(np.mean(sm)), 2), round(float(np.std(sm)), 2)]}
        print(f"  [Exp D 5s] {mode:14s}: mean={exp_d[mode]['mean_succ'][0]:.1f}±{exp_d[mode]['mean_succ'][1]:.1f}%", flush=True)

    out = {"swing_physics": swing_phys, "exp_c_horizon": exp_c, "exp_d_knots": exp_d}
    (OUT_DIR / "exp_cd_results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\n[DONE] Saved {OUT_DIR / 'exp_cd_results.json'}", flush=True)


if __name__ == "__main__":
    run_experiments_cd()
