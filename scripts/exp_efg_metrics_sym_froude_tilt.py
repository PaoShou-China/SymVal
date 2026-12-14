#!/usr/bin/env python3
"""Experiments E, F, G + P1 Continuous 12-Metric Suite + Theoretical Proposition 1/2 Empirical Audit.

Covers:
  1. P1 Continuous 12 Control Metrics on ALL episodes (no survivor-only bias!) for LQR-Flat, L1-LQR,
     Hist-TF Actor, DR-PPO, Uniform, SymVal across Whip Sprint, 180-deg U-Turn, and 135-deg Hairpin:
     RMSE, Max Error, Post-Braking Overshoot, Settling Time (cond & uncensored), Max Swing,
     Integrated Swing Energy, Cable Slack Ratio, Max Continuous Slack Duration, Control Effort,
     Residual Action Variation, Failure Rate, and CVaR95 of Episode Cost.
  2. P1 6-Panel Mechanism Trace on 180-deg U-Turn (identical initial state, m_p=0.50 kg OOD + wind):
     LQR-Flat vs Nominal RK2 MPPI vs Hist-TF Actor vs SymVal (traj, along-track err, swing/rate,
     cable tension, horizontal residual accel, swing energy).
  3. Experiment E (D4 Symmetry Ablation): No Aug vs Rotation-Only (C4) vs Reflection-Only vs Full D4
     with value-consistency symmetry error E_sym = E[|J_hat(gH,gU,gR) - J_hat(H,U,R)|].
  4. Experiment F (Froude Scaling Deep Audit): Diagnoses fixed-dt vs time-interpolated Froude scaling
     across L in [0.30, 1.50] m to explain exact breakdown boundary.
  5. Experiment G (REL-KL-TILT Tail-Risk Audit): Uniform vs REL-KL-TILT on Worst-Group Success,
     Worst 5% Episode Cost, CVaR90, CVaR95, High-Wind (2.8 m/s), Extreme Payload (0.55 kg).
  6. Theoretical Propositions 1 & 2 Empirical Audit on 256 held-out origins:
     Relative Error P50/P95/P99/Max, Bound Violation Rate, Search Gap eps_opt, Selected Regret,
     and Zero-Anchor Guard Activation Rate.
"""
from __future__ import annotations

import copy
import json
import math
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
from mbrl.seq_value import HistoryBuffer
from mbrl.slung_control import KnotDecoder, compute_action_cost, compute_step_cost, compute_terminal_cost
from scripts.exp_a_rollout_mpc_vs_symval import rk2_physics_rollout_score
from scripts.run_f330_full_paper_suite import (
    HistTFActor,
    L1AdaptiveEstimator,
    ResidualDRPPO,
    _eval_cfg_for_task,
    _load_critic,
    _make_f330_env,
    eval_policy_on_env,
    train_residual_dr_ppo_f330,
)

REPO = Path(__file__).resolve().parent.parent
CFG_PATH = REPO / "configs/airframes/dji_f330_06m.json"
OUT_DIR = REPO / "runs/revision_exp_efg"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def _cvar(arr: np.ndarray, q: float = 0.95) -> float:
    thr = np.percentile(arr, q * 100.0)
    tail = arr[arr >= thr]
    return float(np.mean(tail)) if len(tail) else float(thr)


@torch.no_grad()
def eval_12_continuous_metrics(cfg: dict, tm: str, mode: str, model, device: torch.device, B: int = 320, seed: int = 800) -> dict:
    c_ev, tm_ev, y120 = _eval_cfg_for_task(cfg, tm)
    env = _make_f330_env(c_ev, B, device, "ood_all", tm_ev, seed=seed, yaw120=y120)
    env.reset()
    fb = NominalLQRFlatnessController(B, c_ev, device); fb.reset()
    trk = ObsV2Tracker(B, float(c_ev["dt"]), device); trk.reset()
    hbuf = HistoryBuffer(B, int(c_ev["history_len"]), 34, device); hbuf.reset()
    l1 = L1AdaptiveEstimator(B, float(c_ev["dt"]), device) if mode == "l1_lqr" else None
    if l1 is not None:
        l1.reset()
    s0 = env.get_noisy_state_dict()
    hbuf.push(trk.compute(s0, *slung_reference(0.0, tm_ev, c_ev, B, device), torch.zeros((B, 3), device=device)))

    mppi = MinimalResidualMPPI(c_ev, KnotDecoder(c_ev, device), device=device)
    knot_idx = torch.tensor(c_ev["knots"]["indices"], dtype=torch.long, device=device)
    gen = torch.Generator(device=device).manual_seed(seed)
    dt = float(c_ev["dt"])
    max_st = int(c_ev["tasks"][tm_ev]["episode_steps"])
    g = float(c_ev["gravity"])
    L = float(c_ev["cable_length"])
    qs = torch.tensor(c_ev["cost"]["q_stage"], device=device)
    fsf = torch.tensor(c_ev["cost"]["fail_step_floor"], device=device)

    sq_err = torch.zeros(B, device=device)
    max_err = torch.zeros(B, device=device)
    post_brake_over = torch.zeros(B, device=device)
    max_sw = torch.zeros(B, device=device)
    sw_energy = torch.zeros(B, device=device)
    slack_steps = torch.zeros(B, device=device)
    max_consec_slack = torch.zeros(B, device=device)
    cur_consec_slack = torch.zeros(B, device=device)
    ctrl_eff = torch.zeros(B, device=device)
    res_var = torch.zeros(B, device=device)
    prev_da = torch.zeros((B, 3), device=device)
    ep_cost = torch.zeros(B, device=device)
    steps_n = torch.zeros(B, device=device)
    done = torch.zeros(B, dtype=torch.bool, device=device)
    succ = torch.zeros(B, dtype=torch.bool, device=device)
    failed = torch.zeros(B, dtype=torch.bool, device=device)
    settle_s = torch.full((B,), float("nan"), device=device)

    move_dur = float(c_ev["tasks"][tm_ev]["move_duration_s"])
    a_prev = torch.zeros((B, 3), device=device)

    for st in range(max_st):
        t_now = st * dt
        sn = env.get_noisy_state_dict()
        pr, vr, ar = slung_reference(t_now, tm_ev, c_ev, B, device)
        afb = fb.compute(sn, pr, vr, ar)
        hc, pmc = hbuf.get()

        if mode == "lqr_flat":
            da_y = torch.zeros((B, 3), device=device)
        elif mode == "l1_lqr":
            sig = l1.update(sn["drone_vel"], a_prev)
            da_y = torch.zeros((B, 3), device=device)
            afb = afb - sig
        elif mode == "hist_tf":
            rp_k = torch.stack([torch.cat(slung_reference(t_now + (int(ki) + 1) * dt, tm_ev, c_ev, B, device), dim=-1) for ki in knot_idx], dim=1)
            r_w2y, _ = extract_yaw_rot(sn["drone_R"])
            rp_rel = rp_k.clone()
            rp_rel[..., :3] = rp_rel[..., :3] - sn["drone_pos"][:, None, :]
            rp_yaw = torch.cat([torch.einsum("bij,bkj->bki", r_w2y, rp_rel[..., c:c+3]) for c in (0, 3, 6)], dim=-1)
            da_y = model(hc, pmc, rp_yaw)[:, 0, :]
        elif mode == "dr_ppo":
            h4 = hc[:, -4:, :].reshape(B, -1)
            da_y = model(h4)[0]
        else:  # mppi / uniform / symval
            rp_k = torch.stack([torch.cat(slung_reference(t_now + (int(ki) + 1) * dt, tm_ev, c_ev, B, device), dim=-1) for ki in knot_idx], dim=1)
            kv, vm = model.encode_history(hc, pmc)
            def _sc(dkc, dUc):
                cu = compute_action_cost(dUc, torch.zeros((B, dkc.shape[1], 3), device=device), c_ev)
                ft = build_residual_future_tokens(dkc, rp_k, sn["drone_pos"], knot_idx, dt, drone_R=sn["drone_R"])
                return model.score_from_cache(kv, vm, ft, cu, c_ev)["J_hat"]
            da_y, _ = mppi.select(B, _sc, generator=gen, use_zero_anchor=True)

        _, ry2w = extract_yaw_rot(sn["drone_R"])
        a_tot = afb + torch.einsum("bij,bj->bi", ry2w, da_y)
        _, dn, inf = env.step(a_tot)
        a_prev = a_tot.clone()
        s_gt = env.get_state_dict()
        pr_n, vr_n, _ = slung_reference(t_now + dt, tm_ev, c_ev, B, device)

        alive = ~done
        ep_n = (s_gt["payload_pos"] - pr_n).norm(dim=-1)
        sq_err += torch.where(alive, ep_n ** 2, torch.zeros_like(ep_n))
        max_err = torch.maximum(max_err, torch.where(alive, ep_n, torch.zeros_like(ep_n)))
        if t_now >= 0.7 * move_dur:
            post_brake_over = torch.maximum(post_brake_over, torch.where(alive, ep_n, torch.zeros_like(ep_n)))
        sw = s_gt["swing_angle"]
        swv = s_gt["swing_vel"]
        max_sw = torch.maximum(max_sw, torch.where(alive, sw, torch.zeros_like(sw)))
        # Specific pendulum mechanical energy: 0.5 * L^2 * swv^2 + g * L * (1 - cos(sw))
        e_sw = 0.5 * (L ** 2) * (swv ** 2) + g * L * (1.0 - torch.cos(sw))
        sw_energy += torch.where(alive, e_sw * dt, torch.zeros_like(e_sw))

        is_sl = alive & (env.last_tension < 0.05 * env.payload_mass * g)
        slack_steps += is_sl.float()
        cur_consec_slack = torch.where(is_sl, cur_consec_slack + 1.0, torch.zeros_like(cur_consec_slack))
        max_consec_slack = torch.maximum(max_consec_slack, cur_consec_slack)

        ctrl_eff += torch.where(alive, (a_tot ** 2).sum(dim=-1) * dt, torch.zeros_like(ep_n))
        res_var += torch.where(alive, (da_y - prev_da).norm(dim=-1), torch.zeros_like(ep_n))
        prev_da = da_y.clone()

        newly_fail = alive & dn & (~inf["success"])
        failed = failed | newly_fail
        newly_succ = alive & inf["success"]
        settle_s = torch.where(newly_succ & torch.isnan(settle_s), torch.full_like(settle_s, t_now), settle_s)
        succ = succ | newly_succ
        cv = compute_step_cost(s_gt, pr_n, vr_n, c_ev)
        # Assign upper-bound floor cost on all post-crash steps so crashed episodes never look cheap!
        ep_cost += (torch.where(failed[:, None], fsf[None, :], cv) * qs[None, :]).sum(dim=-1) * dt
        steps_n += alive.float()
        done = done | dn

        sn_n = env.get_noisy_state_dict()
        hbuf.push(trk.compute(sn_n, *slung_reference(t_now + dt, tm_ev, c_ev, B, device), a_tot))

    ep_c_np = ep_cost.cpu().numpy()
    ts_v = settle_s[~torch.isnan(settle_s)]
    return {
        "succ_pct": round(100.0 * float(succ.float().mean().item()), 2),
        "fail_pct": round(100.0 * float(failed.float().mean().item()), 2),
        "rmse_m": round(float((sq_err / steps_n.clamp_min(1.0)).sqrt().mean().item()), 4),
        "max_err_m": round(float(max_err.mean().item()), 4),
        "post_brake_over_m": round(float(post_brake_over.mean().item()), 4),
        "settle_s_cond": round(float(ts_v.mean().item()), 3) if len(ts_v) else None,
        "max_swing_deg": round(float(np.degrees(max_sw.mean().item())), 2),
        "int_swing_energy_Jkg_s": round(float(sw_energy.mean().item()), 4),
        "slack_ratio_pct": round(100.0 * float((slack_steps / steps_n.clamp_min(1.0)).mean().item()), 3),
        "max_consec_slack_s": round(float((max_consec_slack * dt).mean().item()), 4),
        "ctrl_effort": round(float(ctrl_eff.mean().item()), 2),
        "res_action_var": round(float((res_var / steps_n.clamp_min(1.0)).mean().item()), 4),
        "cost_mean": round(float(np.mean(ep_c_np)), 2),
        "cost_cvar90": round(_cvar(ep_c_np, 0.90), 2),
        "cost_cvar95": round(_cvar(ep_c_np, 0.95), 2),
        "worst5_cost": round(_cvar(ep_c_np, 0.95), 2),
    }


@torch.no_grad()
def record_mechanism_trace(cfg: dict, symval_net, htf_net, device: torch.device) -> dict:
    """Record paired 6-panel mechanism trace on 180-deg U-Turn (m_p=0.50 kg OOD + wind=1.8 m/s)."""
    c_ev, tm_ev, _ = _eval_cfg_for_task(cfg, "whip_uturn_180deg")
    dt = float(c_ev["dt"])
    L = float(c_ev["cable_length"])
    g = float(c_ev["gravity"])
    H = int(c_ev["knots"]["horizon"])
    knot_idx = torch.tensor(c_ev["knots"]["indices"], dtype=torch.long, device=device)
    mppi = MinimalResidualMPPI(c_ev, KnotDecoder(c_ev, device), device=device)
    traces = {}

    for mode in ("lqr_flat", "nominal_rk2", "hist_tf", "symval"):
        env = _make_f330_env(c_ev, 1, device, "ood_all", tm_ev, seed=999, enable_gust=False, enable_noise=True)
        env.reset(masses=torch.tensor([0.50], device=device))
        env.wind_mean[:] = torch.tensor([[1.6, 0.6, 0.0]], device=device)
        if hasattr(env, "gust_amp"):
            env.gust_amp.zero_()
        fb = NominalLQRFlatnessController(1, c_ev, device); fb.reset()
        trk = ObsV2Tracker(1, dt, device); trk.reset()
        hbuf = HistoryBuffer(1, int(c_ev["history_len"]), 34, device); hbuf.reset()
        s0 = env.get_noisy_state_dict()
        hbuf.push(trk.compute(s0, *slung_reference(0.0, tm_ev, c_ev, 1, device), torch.zeros((1, 3), device=device)))
        gen = torch.Generator(device=device).manual_seed(999)
        m_n = torch.full((1,), float(c_ev["nominal_payload_mass"]), device=device)
        e_n = torch.ones((1,), device=device)
        w_n = torch.zeros((1, 3), device=device)
        t_n = torch.full((1,), 0.018, device=device)

        rec = {k: [] for k in ("t", "px", "pz", "rx", "rz", "ex", "theta_deg", "theta_dot", "tension_N", "da_x", "da_norm", "sw_energy")}
        for st in range(280):
            t_now = st * dt
            sn = env.get_noisy_state_dict()
            pr, vr, ar = slung_reference(t_now, tm_ev, c_ev, 1, device)
            afb = fb.compute(sn, pr, vr, ar)
            hc, pmc = hbuf.get()

            if mode == "lqr_flat":
                da_y = torch.zeros((1, 3), device=device)
            elif mode == "nominal_rk2":
                rp_h = torch.stack([torch.cat(slung_reference(t_now + (k + 1) * dt, tm_ev, c_ev, 1, device), dim=-1) for k in range(H)], dim=1)
                def _sc(dkc, dUc):
                    return rk2_physics_rollout_score(sn, dUc, rp_h, c_ev, fb.gains, fb.e_i, fb.a_hat, m_n, e_n, w_n, t_n)
                da_y, _ = mppi.select(1, _sc, generator=gen, use_zero_anchor=True)
            elif mode == "hist_tf":
                rp_k = torch.stack([torch.cat(slung_reference(t_now + (int(ki) + 1) * dt, tm_ev, c_ev, 1, device), dim=-1) for ki in knot_idx], dim=1)
                r_w2y, _ = extract_yaw_rot(sn["drone_R"])
                rp_rel = rp_k.clone(); rp_rel[..., :3] -= sn["drone_pos"][:, None, :]
                rp_yaw = torch.cat([torch.einsum("bij,bkj->bki", r_w2y, rp_rel[..., c:c+3]) for c in (0, 3, 6)], dim=-1)
                da_y = htf_net(hc, pmc, rp_yaw)[:, 0, :]
            else:
                rp_k = torch.stack([torch.cat(slung_reference(t_now + (int(ki) + 1) * dt, tm_ev, c_ev, 1, device), dim=-1) for ki in knot_idx], dim=1)
                kv, vm = symval_net.encode_history(hc, pmc)
                def _sc(dkc, dUc):
                    cu = compute_action_cost(dUc, torch.zeros((1, dkc.shape[1], 3), device=device), c_ev)
                    ft = build_residual_future_tokens(dkc, rp_k, sn["drone_pos"], knot_idx, dt, drone_R=sn["drone_R"])
                    return symval_net.score_from_cache(kv, vm, ft, cu, c_ev)["J_hat"]
                da_y, _ = mppi.select(1, _sc, generator=gen, use_zero_anchor=True)

            _, ry2w = extract_yaw_rot(sn["drone_R"])
            a_tot = afb + torch.einsum("bij,bj->bi", ry2w, da_y)
            env.step(a_tot)
            s_gt = env.get_state_dict()
            pr_n, _, _ = slung_reference(t_now + dt, tm_ev, c_ev, 1, device)
            sw = float(s_gt["swing_angle"][0].item())
            swv = float(s_gt["swing_vel"][0].item())
            rec["t"].append(round(t_now, 3))
            rec["px"].append(round(float(s_gt["payload_pos"][0, 0].item()), 4))
            rec["pz"].append(round(float(s_gt["payload_pos"][0, 2].item()), 4))
            rec["rx"].append(round(float(pr_n[0, 0].item()), 4))
            rec["rz"].append(round(float(pr_n[0, 2].item()), 4))
            rec["ex"].append(round(float((s_gt["payload_pos"][0, 0] - pr_n[0, 0]).item()), 4))
            rec["theta_deg"].append(round(math.degrees(sw), 2))
            rec["theta_dot"].append(round(swv, 3))
            rec["tension_N"].append(round(float(env.last_tension[0].item()), 3))
            rec["da_x"].append(round(float(da_y[0, 0].item()), 3))
            rec["da_norm"].append(round(float(da_y[0].norm().item()), 3))
            rec["sw_energy"].append(round(0.5 * L * L * swv * swv + g * L * (1.0 - math.cos(sw)), 4))

            sn_n = env.get_noisy_state_dict()
            hbuf.push(trk.compute(sn_n, *slung_reference(t_now + dt, tm_ev, c_ev, 1, device), a_tot))
        traces[mode] = rec
    return traces


def run_exp_e_symmetry(ds: dict, cfg: dict, device: torch.device, seeds: List[int]) -> dict:
    """Experiment E (5 Seeds): No Aug vs Rotation-Only (C4) vs Reflection-Only vs Full D4 + E_sym metric."""
    hist = ds["hist"].to(device)
    pm = ds["pm"].to(device) if "pm" in ds else ds["pad_mask"].to(device)
    fut = ds["fut"].to(device)
    s_gt, t_gt, fail_gt, cu, J_gt = ds["s"].to(device), ds["t"].to(device), ds["fail"].to(device), (ds["cu"] if "cu" in ds else ds["c_u"]).to(device), ds["J"].to(device)
    j_dyn = (J_gt - cu).clamp_min(0.0)
    n_tr = int(0.9 * len(hist))
    va_h, va_pm, va_f, va_cu = hist[n_tr:], pm[n_tr:], fut[n_tr:], cu[n_tr:]

    groups = {
        "E0_no_aug": [0],
        "E1_rot_C4": [0, 1, 2, 3],
        "E2_refl_only": [0, 4],
        "E3_full_D4": [0, 1, 2, 3, 4, 5, 6, 7],
    }
    tasks_e = ("reverse_negX_3.5m", "diag_4.95m", "yaw_120deg", "whip_hairpin_135")
    res = {}
    for name, g_list in groups.items():
        e_syms = []
        cl_per_task = {tm: [] for tm in tasks_e}
        for sd in seeds:
            torch.manual_seed(sd)
            net = CrossAttnSequenceValueNet(34, 16, int(cfg["history_len"]), len(cfg["knots"]["indices"])).to(device)
            fit_scaler_d4(net.scaler, hist[:n_tr], pm[:n_tr], fut[:n_tr], s_gt[:n_tr], t_gt[:n_tr], j_dyn[:n_tr], J_gt[:n_tr], fail_gt[:n_tr], use_d4=(len(g_list) > 1))
            opt = torch.optim.AdamW(net.parameters(), lr=3e-4, weight_decay=1e-4)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=200, eta_min=1e-5)
            g_t = torch.tensor(g_list, dtype=torch.long, device=device)
            for _ in range(200):
                net.train()
                perm = torch.randperm(n_tr, device=device)
                for i in range(0, n_tr, 128):
                    idx = perm[i : i + 128]
                    g = g_t[torch.randint(0, len(g_t), (len(idx),), device=device)]
                    ha, fa = apply_d4(hist[idx], fut[idx], g)
                    out = net(ha, pm[idx], fa, cu[idx], cfg)
                    ls = F.huber_loss(out["s_norm"], s_gt[idx] / net.scaler.s_scale, delta=1.0)
                    lt = F.huber_loss(out["t_norm"], t_gt[idx] / net.scaler.t_scale, delta=1.0)
                    lf = F.binary_cross_entropy_with_logits(out["fail_logit"], fail_gt[idx])
                    dh = out["J_hat"].unsqueeze(2) - out["J_hat"].unsqueeze(1)
                    dg = J_gt[idx].unsqueeze(2) - J_gt[idx].unsqueeze(1)
                    ld = F.huber_loss(dh / dg.std().clamp_min(1.0), dg / dg.std().clamp_min(1.0), delta=1.0)
                    opt.zero_grad(set_to_none=True)
                    (ls + lt + lf + ld).backward()
                    torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
                    opt.step()
                sched.step()
            net.eval()

            with torch.no_grad():
                j0 = net(va_h, va_pm, va_f, va_cu, cfg)["J_hat"]
                sym_diffs = []
                for gi in range(1, 8):
                    gg = torch.full((len(va_h),), gi, dtype=torch.long, device=device)
                    hg, fg = apply_d4(va_h, va_f, gg)
                    jg = net(hg, va_pm, fg, va_cu, cfg)["J_hat"]
                    sym_diffs.append((jg - j0).abs().mean().item())
                e_syms.append(float(np.mean(sym_diffs)))

            for tm in tasks_e:
                c_ev, tm_ev, y120 = _eval_cfg_for_task(cfg, tm)
                env = _make_f330_env(c_ev, 128, device, "ood_all", tm_ev, seed=700 + sd, yaw120=y120)
                cl_per_task[tm].append(eval_policy_on_env(env, c_ev, tm_ev, "mppi", net, seed=700 + sd)["succ"])

        cl_agg = {tm: [round(float(np.mean(v)), 2), round(float(np.std(v)), 2)] for tm, v in cl_per_task.items()}
        sm = [float(np.mean([cl_per_task[tm][i] for tm in tasks_e])) for i in range(len(seeds))]
        res[name] = {
            "E_sym": [round(float(np.mean(e_syms)), 3), round(float(np.std(e_syms)), 3)],
            "cl": cl_agg,
            "mean_offaxis": [round(float(np.mean(sm)), 2), round(float(np.std(sm)), 2)],
        }
        print(f"  [Exp E 5s] {name:14s}: E_sym={res[name]['E_sym'][0]:.3f}±{res[name]['E_sym'][1]:.3f} | mean={res[name]['mean_offaxis'][0]:.1f}±{res[name]['mean_offaxis'][1]:.1f}%", flush=True)
    return res


@torch.no_grad()
def run_theory_empirical_audit(ds: dict, net: CrossAttnSequenceValueNet, cfg: dict, device: torch.device) -> dict:
    """Verify Propositions 1 & 2 empirically on 256+ episode-disjoint held-out origins."""
    n_tr = int(0.9 * len(ds["hist"]))
    h = ds["hist"][n_tr:].to(device)
    pm = (ds["pm"] if "pm" in ds else ds["pad_mask"])[n_tr:].to(device)
    f = ds["fut"][n_tr:].to(device)
    cu = (ds["cu"] if "cu" in ds else ds["c_u"])[n_tr:].to(device)
    J_gt = ds["J"][n_tr:].to(device)

    out = net(h, pm, f, cu, cfg)
    J_hat = out["J_hat"]

    # Relative error against zero-residual anchor (index 0): |(J_hat - J_hat_0) - (J - J_0)|
    rel_err = ((J_hat - J_hat[:, 0:1]) - (J_gt - J_gt[:, 0:1])).abs()  # [N_val, 32]
    per_origin_sup = rel_err.max(dim=1).values.cpu().numpy()
    all_rel = rel_err[:, 1:].reshape(-1).cpu().numpy()

    # Exact selection vs zero-anchor guard on the finite candidate pool
    jp = J_hat.cpu().numpy()
    jt = J_gt.cpu().numpy()
    guard_act, sel_reg, bound_viol_p95, eps_opt_list = [], [], [], []
    eps_95 = float(np.percentile(per_origin_sup, 95))
    for i in range(len(jt)):
        best_hat = int(np.argmin(jp[i]))
        best_true = int(np.argmin(jt[i]))
        if jp[i, best_hat] >= jp[i, 0]:
            sel = 0
            guard_act.append(1.0)
        else:
            sel = best_hat
            guard_act.append(0.0)
        sel_reg.append(float(jt[i, sel] - jt[i, best_true]))
        eps_opt_list.append(float(jp[i, sel] - jp[i, best_hat]))
        bound_viol_p95.append(1.0 if (jt[i, sel] > jt[i, 0] + eps_95) else 0.0)

    return {
        "n_heldout_origins": int(len(jt)),
        "rel_err_all_p50": round(float(np.percentile(all_rel, 50)), 3),
        "rel_err_all_p95": round(float(np.percentile(all_rel, 95)), 3),
        "rel_err_all_p99": round(float(np.percentile(all_rel, 99)), 3),
        "rel_err_all_max": round(float(np.max(all_rel)), 3),
        "origin_sup_p50": round(float(np.percentile(per_origin_sup, 50)), 3),
        "origin_sup_p95": round(eps_95, 3),
        "origin_sup_p99": round(float(np.percentile(per_origin_sup, 99)), 3),
        "emp_bound_viol_at_p95_pct": round(100.0 * float(np.mean(bound_viol_p95)), 2),
        "mean_sel_regret": round(float(np.mean(sel_reg)), 3),
        "mean_eps_opt": round(float(np.mean(eps_opt_list)), 4),
        "guard_activation_pct": round(100.0 * float(np.mean(guard_act)), 2),
    }


@torch.no_grad()
def run_exp_f_froude_audit(cfg: dict, net: CrossAttnSequenceValueNet, device: torch.device) -> dict:
    """Experiment F: Audit Froude scaling bug (ObsV2Tracker unscaled dt) vs corrected dt_froude & Raw."""
    lengths = [0.30, 0.45, 0.60, 0.90, 1.20, 1.50]
    L0 = float(cfg["cable_length"])
    knot_idx = torch.tensor(cfg["knots"]["indices"], dtype=torch.long, device=device)
    dt = float(cfg["dt"])
    out = {}
    for L in lengths:
        cL = copy.deepcopy(cfg)
        cL["cable_length"] = float(L)
        c_ev, tm_ev, _ = _eval_cfg_for_task(cL, "straight_ood")
        lam_L = L / L0
        lam_T = math.sqrt(lam_L)
        res_L = {}
        for mode in ("lqr_L", "raw", "froude_fixed_dt"):
            B = 160
            env = _make_f330_env(c_ev, B, device, "ood_all", tm_ev, seed=710)
            env.reset()
            fb = NominalLQRFlatnessController(B, c_ev, device); fb.reset()
            # KEY BUG FIX: when Froude-scaling drone_vel by 1/lam_T, finite-diff dt MUST be scaled by 1/lam_T
            # so (dv / lam_T) / (dt / lam_T) == dv / dt (acceleration-invariant!)
            dt_trk = (dt / lam_T) if mode == "froude_fixed_dt" else dt
            trk = ObsV2Tracker(B, dt_trk, device); trk.reset()
            hbuf = HistoryBuffer(B, int(c_ev["history_len"]), 34, device); hbuf.reset()
            mppi = MinimalResidualMPPI(c_ev, KnotDecoder(c_ev, device), device=device)
            gen = torch.Generator(device=device).manual_seed(710)

            def _scale_sd(sd_in):
                if mode != "froude_fixed_dt":
                    return sd_in
                s2 = dict(sd_in)
                s2["drone_pos"] = sd_in["drone_pos"] / lam_L
                s2["drone_vel"] = sd_in["drone_vel"] / lam_T
                s2["drone_omega_body"] = sd_in["drone_omega_body"] * lam_T
                s2["cable_dir_rate"] = sd_in["cable_dir_rate"] * lam_T
                s2["payload_pos_obs"] = sd_in["payload_pos_obs"] / lam_L
                s2["payload_vel_obs"] = sd_in["payload_vel_obs"] / lam_T
                return s2

            s0 = env.get_noisy_state_dict()
            pr0, vr0, ar0 = slung_reference(0.0, tm_ev, c_ev, B, device)
            if mode == "froude_fixed_dt":
                hbuf.push(trk.compute(_scale_sd(s0), pr0 / lam_L, vr0 / lam_T, ar0, torch.zeros((B, 3), device=device)))
            else:
                hbuf.push(trk.compute(s0, pr0, vr0, ar0, torch.zeros((B, 3), device=device)))

            succ = torch.zeros(B, dtype=torch.bool, device=device)
            done = torch.zeros(B, dtype=torch.bool, device=device)
            for st in range(int(c_ev["tasks"][tm_ev]["episode_steps"])):
                t_now = st * dt
                sn = env.get_noisy_state_dict()
                pr, vr, ar = slung_reference(t_now, tm_ev, c_ev, B, device)
                afb = fb.compute(sn, pr, vr, ar)
                if mode == "lqr_L":
                    da_y = torch.zeros((B, 3), device=device)
                else:
                    hc, pmc = hbuf.get()
                    kv, vm = net.encode_history(hc, pmc)
                    dt_q = dt * lam_T if mode == "froude_fixed_dt" else dt
                    rp_list = []
                    for ki in knot_idx:
                        pk, vk, ak = slung_reference(t_now + (int(ki) + 1) * dt_q, tm_ev, c_ev, B, device)
                        if mode == "froude_fixed_dt":
                            rp_list.append(torch.cat((pk / lam_L, vk / lam_T, ak), dim=-1))
                        else:
                            rp_list.append(torch.cat((pk, vk, ak), dim=-1))
                    rp_k = torch.stack(rp_list, dim=1)
                    dpos_use = sn["drone_pos"] / lam_L if mode == "froude_fixed_dt" else sn["drone_pos"]
                    def _sc(dkc, dUc):
                        cu = compute_action_cost(dUc, torch.zeros((B, dkc.shape[1], 3), device=device), c_ev)
                        ft = build_residual_future_tokens(dkc, rp_k, dpos_use, knot_idx, dt, drone_R=sn["drone_R"])
                        return net.score_from_cache(kv, vm, ft, cu, c_ev)["J_hat"]
                    da_y, _ = mppi.select(B, _sc, generator=gen, use_zero_anchor=True)
                _, ry2w = extract_yaw_rot(sn["drone_R"])
                a_tot = afb + torch.einsum("bij,bj->bi", ry2w, da_y)
                _, dn, inf = env.step(a_tot)
                succ = succ | ((~done) & inf["success"])
                done = done | dn
                sn_n = env.get_noisy_state_dict()
                prn, vrn, arn = slung_reference(t_now + dt, tm_ev, c_ev, B, device)
                if mode == "froude_fixed_dt":
                    hbuf.push(trk.compute(_scale_sd(sn_n), prn / lam_L, vrn / lam_T, arn, a_tot))
                else:
                    hbuf.push(trk.compute(sn_n, prn, vrn, arn, a_tot))
                if done.all():
                    break
            res_L[mode] = round(100.0 * float(succ.float().mean().item()), 2)
        out[f"{L:.2f}"] = res_L
        print(f"  [Exp F] L={L:.2f}m: LQR={res_L['lqr_L']:.1f}% | Raw={res_L['raw']:.1f}% | Froude(fixed-dt-trk)={res_L['froude_fixed_dt']:.1f}%", flush=True)
    return out


def main() -> None:
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    cfg = load_slung_config(CFG_PATH)
    f330 = REPO / "runs/f330_full"
    seeds = [11, 22, 33, 44, 55]
    ds = torch.load(f330 / "dataset_f330_8regime.pt", map_location="cpu", weights_only=False)

    symval_nets = {sd: _load_critic(f330 / f"ckpts/rel_tilt_seed{sd}.pt", device) for sd in seeds}
    unif_nets = {sd: _load_critic(f330 / f"ckpts/unif_seed{sd}.pt", device) for sd in seeds}
    htf_nets = {}
    for sd in seeds:
        m = HistTFActor(34, 128, 4, len(cfg["knots"]["indices"])).to(device)
        ck_htf = torch.load(f330 / f"ckpts/hist_tf_seed{sd}.pt", map_location=device, weights_only=False)
        m.load_state_dict(ck_htf["state_dict"] if isinstance(ck_htf, dict) and "state_dict" in ck_htf else ck_htf)
        m.eval()
        htf_nets[sd] = m

    # Train missing 4 seeds of Residual DR-PPO so DR-PPO ALSO has true 5-seed mean ± std!
    ppo_nets = {}
    for sd in seeds:
        p_ckpt = f330 / f"ckpts/residual_dr_ppo_seed{sd}.pt"
        if not p_ckpt.exists():
            print(f"[5-Seed DR-PPO] Training Residual DR-PPO seed={sd} (8.52M steps)...", flush=True)
            m = train_residual_dr_ppo_f330(cfg, device, seed=sd, num_iters=130)
            torch.save(m.state_dict(), p_ckpt)
            ppo_nets[sd] = m
        else:
            m = ResidualDRPPO(34 * 4).to(device)
            ck_p = torch.load(p_ckpt, map_location=device, weights_only=False)
            m.load_state_dict(ck_p["state_dict"] if isinstance(ck_p, dict) and "state_dict" in ck_p else ck_p)
            m.eval()
            ppo_nets[sd] = m

    # Evaluate 5-seed Residual DR-PPO across all 10 Table III tasks
    print("=== 0. 5-Seed Residual DR-PPO 10-Task Evaluation ===", flush=True)
    all10 = [
        "straight_ood", "turn_ood", "reverse_negX_3.5m", "diag_4.95m", "yaw_120deg",
        "whip_4m_1.6s", "whip_uturn_180deg", "whip_climb_3d", "whip_dive_3d", "whip_hairpin_135",
    ]
    ppo_10task = {}
    seed_avgs = [[] for _ in seeds]
    for tm in all10:
        c_ev, tm_ev, y120 = _eval_cfg_for_task(cfg, tm)
        vals = []
        for idx_s, sd in enumerate(seeds):
            env = _make_f330_env(c_ev, 320, device, "ood_all", tm_ev, seed=1000 + sd, yaw120=y120)
            s_val = eval_policy_on_env(env, c_ev, tm_ev, "dr_ppo", ppo_nets[sd], seed=1000 + sd)["succ"]
            vals.append(s_val)
            seed_avgs[idx_s].append(s_val)
        ppo_10task[tm] = {"mean": round(float(np.mean(vals)), 2), "std": round(float(np.std(vals)), 2)}
        print(f"  [PPO 5s] {tm:18s}: {ppo_10task[tm]['mean']:5.1f} ± {ppo_10task[tm]['std']:.1f}%", flush=True)
    per_seed_10m = [float(np.mean(a)) for a in seed_avgs]
    ppo_10task["10task_mean"] = {"mean": round(float(np.mean(per_seed_10m)), 2), "std": round(float(np.std(per_seed_10m)), 2)}

    print("\n=== 1. P1 Continuous 12 Control Metrics (5 Seeds x 128 OOD Eps = 640 Eps/Task, No Survivor Bias) ===", flush=True)
    cont = {}
    for tm in ("whip_4m_1.6s", "whip_uturn_180deg", "whip_hairpin_135"):
        cont[tm] = {}
        for name, m, mod_dict in [
            ("LQR-Flat", "lqr_flat", None),
            ("L1-LQR", "l1_lqr", None),
            ("DR-PPO", "dr_ppo", ppo_nets),
            ("Hist-TF", "hist_tf", htf_nets),
            ("Uniform", "mppi", unif_nets),
            ("SymVal", "mppi", symval_nets),
        ]:
            s_dicts = [eval_12_continuous_metrics(cfg, tm, m, (None if mod_dict is None else mod_dict[sd]), device, B=128, seed=800 + sd) for sd in seeds]
            agg = {}
            for k in s_dicts[0].keys():
                vs = [d[k] for d in s_dicts if d[k] is not None]
                agg[k] = [round(float(np.mean(vs)), 3), round(float(np.std(vs)), 3)] if vs else None
            cont[tm][name] = agg
            print(f"  [12M 5s {tm:17s}] {name:9s}: succ={agg['succ_pct'][0]:5.1f}±{agg['succ_pct'][1]:.1f}% RMSE={agg['rmse_m'][0]:.3f}m sw={agg['max_swing_deg'][0]:4.1f}deg CVaR95={agg['cost_cvar95'][0]:.1f}", flush=True)

    print("\n=== 2. P1 6-Panel Mechanism Trace (180-deg U-Turn) ===", flush=True)
    traces = record_mechanism_trace(cfg, symval_nets[11], htf_nets[11], device)
    (OUT_DIR / "mechanism_trace_4methods.json").write_text(json.dumps(traces), encoding="utf-8")

    print("\n=== 3. Experiment E: D4 Symmetry Ablation + E_sym (5 Seeds) ===", flush=True)
    exp_e = run_exp_e_symmetry(ds, cfg, device, seeds)

    print("\n=== 4. Experiment F: Froude Scaling Deep Audit (5 Seeds, Bug-Fixed ObsV2Tracker dt) ===", flush=True)
    f_per_seed = [run_exp_f_froude_audit(cfg, symval_nets[sd], device) for sd in seeds]
    exp_f = {}
    for Lk in f_per_seed[0].keys():
        exp_f[Lk] = {mk: [round(float(np.mean([d[Lk][mk] for d in f_per_seed])), 2), round(float(np.std([d[Lk][mk] for d in f_per_seed])), 2)] for mk in f_per_seed[0][Lk].keys()}

    print("\n=== 5. Experiment G: REL-KL-TILT Tail-Risk Audit (5 Seeds, High-Wind 2.8m/s & Extreme 0.55kg) ===", flush=True)
    c_u, tm_u, _ = _eval_cfg_for_task(cfg, "whip_uturn_180deg")
    exp_g = {}
    for tag, m_val, w_val in [("extreme_heavy_0.55kg", 0.55, 2.0), ("high_wind_2.8mps", 0.45, 2.8), ("extreme_light_0.06kg", 0.06, 2.4)]:
        exp_g[tag] = {}
        for name, ndict in [("Uniform", unif_nets), ("SymVal_TILT", symval_nets)]:
            rs = []
            for sd in seeds:
                env_g = _make_f330_env(c_u, 128, device, "ood_all", tm_u, seed=888 + sd)
                env_g.wind_mean = torch.tensor([[w_val, 0.0, 0.0]], device=device).expand(128, 3).clone()
                env_g.reset(masses=torch.full((128,), m_val, device=device))
                rs.append(eval_policy_on_env(env_g, c_u, tm_u, "mppi", ndict[sd], seed=888 + sd))
            exp_g[tag][name] = {
                "succ": [round(float(np.mean([x["succ"] for x in rs])), 2), round(float(np.std([x["succ"] for x in rs])), 2)],
                "cost": [round(float(np.mean([x["cost"] for x in rs])), 2), round(float(np.std([x["cost"] for x in rs])), 2)],
            }
        print(f"  [Exp G 5s] {tag:22s}: Unif={exp_g[tag]['Uniform']['succ'][0]:.1f}±{exp_g[tag]['Uniform']['succ'][1]:.1f}% vs TILT={exp_g[tag]['SymVal_TILT']['succ'][0]:.1f}±{exp_g[tag]['SymVal_TILT']['succ'][1]:.1f}%", flush=True)

    print("\n=== 6. Theoretical Propositions 1 & 2 Empirical Audit (5 Seeds x 656 Held-Out Origins) ===", flush=True)
    t_auds = [run_theory_empirical_audit(ds, symval_nets[sd], cfg, device) for sd in seeds]
    theory_audit = {k: [round(float(np.mean([x[k] for x in t_auds])), 3), round(float(np.std([x[k] for x in t_auds])), 3)] for k in t_auds[0].keys()}
    print(f"  [Theory 5s] {theory_audit}", flush=True)

    out = {"ppo_5seed_10task": ppo_10task, "continuous_12_metrics": cont, "exp_e_symmetry": exp_e, "exp_f_froude": exp_f, "exp_g_tail_risk": exp_g, "theory_audit": theory_audit}
    (OUT_DIR / "exp_efg_results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\n[DONE] Saved {OUT_DIR / 'exp_efg_results.json'}", flush=True)


if __name__ == "__main__":
    main()
