#!/usr/bin/env python3
"""Master Full 5-Seed SOTA Benchmark & Ablation Suite on RTX 3090 (Unified eta in [0.90, 1.05]).
All results incrementally saved to runs/v2_full/full_5seed_sota_benchmark.json.
Resumable across stages: skips any stage/seed already completed in JSON/checkpoints.

Stages:
  Stage 1: SOTA Analytical & Sampling-MPC Baselines (5 eval seeds, 320 eps/seed = 1,600 eps/task):
           - L1-Adaptive + LQR-Flat (Hanover/Scaramuzza RA-L/T-RO style L1 predictor + LPF)
           - L1-Adaptive Online RK2 Rollout MPPI (64 candidates x 64 steps + synchronized latency)
  Stage 2: Strong 5-Seed Learning & Unified Planners (5 training seeds {11,22,33,44,55}, 300 epochs):
           - Hist-TF Actor (32-step History Transformer + D4, 5 seeds x 300 ep)
           - Unified 5-Seed SymVal Planners (MPPI, CEM-MPPI Hybrid, CEM) under eta in [0.90, 1.05]
  Stage 3: Full 5-Seed Controlled 300-Epoch + D4 Ablations (Table IV: 5 seeds x 300 ep):
           - Scalar Critic, +Decomp, +L_diff (unif), +Rel-KL-TILT (Full)
           - Both offline held-out ranking (r_sel, rho, Top-3, 0-Anc) AND closed-loop U-Turn & Whip Sprint
  Stage 4: Full 5-Seed Mechanism Proofs (5 seeds x 320 OOD eps = 1,600 eps/task):
           - History-Length L_H in {1, 4, 16, 32} closed-loop ablation + 5-seed Slack/Snap stats
           - Independent w/o D4 (5 seeds x 300 ep) directional generalization (Reverse, Diagonal, 120-deg Yaw, Hairpin)
"""
from __future__ import annotations

import copy
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import spearmanr

REPO = Path("/home/ubuntu/桌面/cdh/quadrotor-clf-mppi")
sys.path.insert(0, str(REPO))

from envs.slung_load import load_slung_config
from envs.slung_load_realistic import RealisticSlungEnv, attach_fixed_yaw
from mbrl.minimal_v2 import (
    CrossAttnSequenceValueNet,
    MinimalResidualMPPI,
    NominalLQRFlatnessController,
    ObsV2Tracker,
    apply_d4,
    build_residual_future_tokens,
    extract_yaw_rot,
    fit_scaler_d4,
    train_cross_attn_bf16,
)
from mbrl.scenarios import make_canonical_eval_cfg
from mbrl.seq_value import HistoryBuffer
from mbrl.slung_control import KnotDecoder, compute_action_cost, compute_step_components
from slung_pipeline import evaluate_controller

OUT_PATH = REPO / "runs/v2_full/full_5seed_sota_benchmark.json"
CKPT_DIR = REPO / "runs/v2_full/sota_5seed_ckpts"
CKPT_DIR.mkdir(parents=True, exist_ok=True)
SEEDS = [11, 22, 33, 44, 55]


def _load_out() -> dict:
    if OUT_PATH.exists():
        return json.loads(OUT_PATH.read_text(encoding="utf-8"))
    return {"started_at": time.strftime("%Y-%m-%d %H:%M:%S")}


def _save_out(d: dict) -> None:
    OUT_PATH.write_text(json.dumps(d, indent=2), encoding="utf-8")
    print(f"[saved] {OUT_PATH}", flush=True)


def _eval_cfg_for_task(cfg: dict, tm: str):
    if tm == "yaw_120deg":
        c_ev, tm_ev = make_canonical_eval_cfg(cfg, "straight_ood")
        return c_ev, tm_ev, True
    c_ev, tm_ev = make_canonical_eval_cfg(cfg, tm)
    return c_ev, tm_ev, False


# ── SOTA Baseline 1: L1-Adaptive + LQR-Flat (Hanover/Scaramuzza RA-L/T-RO) ───
class L1AdaptiveDisturbanceEstimator:
    """Piecewise-constant L1 adaptive translational disturbance estimator + 1st-order LPF."""

    def __init__(self, num_envs: int, dt: float, device: torch.device,
                 alpha_s: float = 10.0, omega_c: float = 12.0, sig_clip: float = 3.5):
        self.B = num_envs
        self.dt = float(dt)
        self.device = device
        self.alpha_s = float(alpha_s)
        self.lpf_alpha = 1.0 - math.exp(-float(omega_c) * self.dt)
        self.phi_inv = -self.alpha_s / (math.exp(self.alpha_s * self.dt) - 1.0)
        self.sig_clip = float(sig_clip)
        self.v_hat = torch.zeros((num_envs, 3), device=device)
        self.sigma_hat = torch.zeros((num_envs, 3), device=device)
        self.sigma_filt = torch.zeros((num_envs, 3), device=device)
        self.a_prev = torch.zeros((num_envs, 3), device=device)
        self.inited = False

    def reset(self):
        self.v_hat.zero_()
        self.sigma_hat.zero_()
        self.sigma_filt.zero_()
        self.a_prev.zero_()
        self.inited = False

    @torch.no_grad()
    def update(self, v_obs: torch.Tensor, a_cmd_prev: torch.Tensor) -> torch.Tensor:
        if not self.inited:
            self.v_hat.copy_(v_obs)
            self.sigma_hat.zero_()
            self.sigma_filt.zero_()
            self.a_prev.copy_(a_cmd_prev)
            self.inited = True
            return self.sigma_filt
        # Propagate predictor over previous step using applied acceleration a_prev
        e_a = math.exp(-self.alpha_s * self.dt)
        k_int = (1.0 - e_a) / self.alpha_s
        v_pred = e_a * self.v_hat + (1.0 - e_a) * v_obs + k_int * (self.a_prev + self.sigma_hat)
        # Piecewise-constant L1 adaptation law
        v_tilde = v_pred - v_obs
        self.sigma_hat = (self.phi_inv * v_tilde).clamp(-self.sig_clip, self.sig_clip)
        self.sigma_filt = (1.0 - self.lpf_alpha) * self.sigma_filt + self.lpf_alpha * self.sigma_hat
        self.v_hat = v_obs.clone()
        self.a_prev = a_cmd_prev.clone()
        return self.sigma_filt


# ── SOTA Baseline 2: L1-Adaptive Online RK2 Rollout MPPI (2024-2026) ─────────
@torch.no_grad()
def l1_rk2_rollout_score(
    s_obs: dict,
    sigma_l1: torch.Tensor,
    dk: torch.Tensor,
    dU: torch.Tensor,
    rp_full: torch.Tensor,
    cfg: dict,
    gains: dict,
    e_i_init: torch.Tensor,
) -> torch.Tensor:
    """Vectorized GPU RK2 rollout of coupled taut-pendulum quadrotor-load dynamics
    augmented with online L1 disturbance estimate sigma_l1 (N=64 candidates x H=64 steps).
    """
    B, N, H, _ = dU.shape
    device = dU.device
    dt = float(cfg["dt"])
    L = float(cfg["cable_length"])
    g = float(cfg["gravity"])
    m_q = float(cfg["quad_mass"])
    m_p = float(cfg["nominal_payload_mass"])
    mu_r = (m_q + m_p) / m_q
    rat = m_p / m_q

    # Expand initial states [B, N, 3]
    pq = s_obs["drone_pos"][:, None, :].expand(B, N, 3).clone()
    vq = s_obs["drone_vel"][:, None, :].expand(B, N, 3).clone()
    qh = s_obs["cable_dir"][:, None, :].expand(B, N, 3).clone()
    qhd = s_obs["cable_dir_rate"][:, None, :].expand(B, N, 3).clone()
    sig = sigma_l1[:, None, :].expand(B, N, 3)
    ei = e_i_init[:, None, :].expand(B, N, 3).clone()
    _, r_y2w = extract_yaw_rot(s_obs["drone_R"])  # [B, 3, 3]
    dU_w = torch.einsum("bij,bnhj->bnhi", r_y2w, dU)  # world residual [B, N, H, 3]

    sc = cfg["cost"]["scales"]
    qs = cfg["cost"]["q_stage"]
    w_p = float(qs[0]) / (float(sc["pos"]) ** 2)
    w_v = float(qs[1]) / (float(sc["vel"]) ** 2)
    w_s = float(qs[2]) / (float(sc["swing"]) ** 2)
    w_sv = float(qs[3]) / (float(sc["swing_vel"]) ** 2)

    tot = torch.zeros((B, N), device=device)
    kx, kv, kq, kqd = gains["kx"], gains["kv"], gains["kq"], gains["kqd"]
    kzp, kzv = gains["kzp"], gains["kzv"]

    def _deriv(p_q, v_q, q_h, q_hd, a_cmd):
        # Effective quad accel includes L1 estimated disturbance
        a_eff = a_cmd + sig
        # Coupled taut pendulum acceleration: L*q_ddot + L*|q_dot|^2 q = (I - q q^T)(g e3 - a_eff)
        e3 = torch.zeros_like(a_eff); e3[..., 2] = g
        rhs = e3 - a_eff
        proj = rhs - (rhs * q_h).sum(dim=-1, keepdim=True) * q_h
        q_dot_sq = (q_hd * q_hd).sum(dim=-1, keepdim=True)
        q_dd = proj / L - q_dot_sq * q_h
        # Back-reaction on quadrotor from payload swing
        a_q = a_eff + rat * (g * q_h[..., :3] * 0.0)  # net thrust accel already includes m_p0 in a_cmd
        return v_q, a_eff, q_hd, q_dd

    for k in range(H):
        pr = rp_full[:, None, k, 0:3]
        vr = rp_full[:, None, k, 3:6]
        ar = rp_full[:, None, k, 6:9]

        pp = pq + L * qh
        vp = vq + L * qhd
        ep = pp - pr
        ev = vp - vr
        # Simplified closed-loop LQR-Flat + L1 compensation + candidate residual
        ax_fb = ar[..., 0] - kx * ep[..., 0] - kv * ev[..., 0] + kq * qh[..., 0] + kqd * qhd[..., 0] - 0.55 * ei[..., 0]
        ay_fb = ar[..., 1] - kx * ep[..., 1] - kv * ev[..., 1] + kq * qh[..., 1] + kqd * qhd[..., 1] - 0.55 * ei[..., 1]
        az_fb = ar[..., 2] - kzp * ep[..., 2] - kzv * ev[..., 2] - 3.2 * ei[..., 2]
        a_cmd = torch.stack((ax_fb, ay_fb, az_fb), dim=-1) - sig + dU_w[:, :, k, :]
        a_cmd = a_cmd.clamp(-12.0, 12.0)

        # RK2 midpoint step
        dp1, dv1, dq1, dqd1 = _deriv(pq, vq, qh, qhd, a_cmd)
        pq_m = pq + 0.5 * dt * dp1
        vq_m = vq + 0.5 * dt * dv1
        qh_m = F.normalize(qh + 0.5 * dt * dq1, dim=-1)
        qhd_m = qhd + 0.5 * dt * dqd1
        dp2, dv2, dq2, dqd2 = _deriv(pq_m, vq_m, qh_m, qhd_m, a_cmd)

        pq = pq + dt * dp2
        vq = vq + dt * dv2
        qh = F.normalize(qh + dt * dq2, dim=-1)
        qhd = qhd + dt * dqd2
        qhd = qhd - (qhd * qh).sum(dim=-1, keepdim=True) * qh

        pp_n = pq + L * qh
        vp_n = vq + L * qhd
        ep_n = pp_n - pr
        ev_n = vp_n - vr
        sw = torch.acos((-qh[..., 2]).clamp(-1.0, 1.0))
        sw_v = qhd.norm(dim=-1)
        step_c = (
            w_p * (ep_n * ep_n).sum(dim=-1)
            + w_v * (ev_n * ev_n).sum(dim=-1)
            + w_s * (sw * sw)
            + w_sv * (sw_v * sw_v)
        )
        tot = tot + step_c * dt

    # Terminal cost + action cost
    tot = tot + 5.0 * step_c * dt + compute_action_cost(dU, torch.zeros((B, N, 3), device=device), cfg)
    return tot


# ── SOTA Baseline 3: 32-Step History Transformer Reactive Actor (5 seeds) ────
class HistTFActor(nn.Module):
    """Exact same 2-layer 32-step History Transformer capacity as SymVal, outputting residual action directly."""

    def __init__(self, hist_dim: int = 34, L: int = 32, d_model: int = 128, nhead: int = 4):
        super().__init__()
        self.base = CrossAttnSequenceValueNet(hist_dim, 16, L, 6, d_model=d_model, nhead=nhead)
        self.in_proj = nn.Linear(hist_dim, d_model)
        self.pos_emb = nn.Parameter(torch.randn(1, L, d_model) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=2 * d_model,
            dropout=0.05, activation="gelu", batch_first=True, norm_first=True,
        )
        self.enc = nn.TransformerEncoder(enc_layer, num_layers=2)
        self.head = nn.Sequential(
            nn.LayerNorm(d_model + 9),
            nn.Linear(d_model + 9, 128),
            nn.GELU(),
            nn.Linear(128, 3),
        )

    def forward(self, hist: torch.Tensor, pm: torch.Tensor, ref0: torch.Tensor) -> torch.Tensor:
        L = hist.shape[1]
        x = (hist - self.base.scaler.hist_mean) / self.base.scaler.hist_std.clamp_min(1e-3)
        x = self.in_proj(x) + self.pos_emb[:, :L, :]
        x = self.enc(x, src_key_padding_mask=pm)
        valid = (~pm).float().unsqueeze(-1)
        h_pool = (x * valid).sum(dim=1) / valid.sum(dim=1).clamp_min(1.0)
        return 2.5 * torch.tanh(self.head(torch.cat((h_pool, ref0), dim=-1)))


def train_hist_tf_actor(ds: dict, cfg: dict, device: torch.device, seed: int, epochs: int = 300) -> HistTFActor:
    hist_g, pm_g, fut_g, J_g, ep_g = ds["hist"].to(device), ds["pm"].to(device), ds["fut"].to(device), ds["J"].to(device), ds["ep"].to(device)
    s_g, t_g, fail_g, cu_g = ds["s"].to(device), ds["t"].to(device), ds["fail"].to(device), ds["cu"].to(device)
    ue = torch.unique(ep_g)
    pe = ue[torch.randperm(len(ue), generator=torch.Generator().manual_seed(seed + 77)).to(device)]
    tr_e = set(pe[: int(0.85 * len(pe))].cpu().tolist())
    m_tr = torch.tensor([int(e) in tr_e for e in ep_g.cpu().tolist()], device=device, dtype=torch.bool)
    tr_idx = m_tr.nonzero(as_tuple=False).squeeze(-1)
    va_idx = (~m_tr).nonzero(as_tuple=False).squeeze(-1)

    # Best-branch target action (first knot delta_a0 = fut[:, best_m, 0, 0:3]) and ref0 (fut[:, 0, 0, 6:15])
    best_m = J_g.argmin(dim=-1)
    b_ar = torch.arange(len(J_g), device=device)
    target_a0 = fut_g[b_ar, best_m, 0, 0:3].clone()
    ref0_all = fut_g[:, 0, 0, 6:15].clone()

    torch.manual_seed(seed)
    actor = HistTFActor(34, hist_g.shape[1]).to(device)
    fit_scaler_d4(
        actor.base.scaler, hist_g[tr_idx], pm_g[tr_idx], fut_g[tr_idx], s_g[tr_idx], t_g[tr_idx],
        J_g[tr_idx] - cu_g[tr_idx], J_g[tr_idx], fail_g[tr_idx], use_d4=True,
    )
    opt = torch.optim.AdamW(actor.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    aug_gen = torch.Generator(device=device).manual_seed(seed + 999)
    samp_gen = torch.Generator(device=device).manual_seed(seed + 2025)
    best_loss, best_st = 1e18, None

    for ep in range(epochs):
        actor.train()
        perm = tr_idx[torch.randperm(len(tr_idx), device=device, generator=samp_gen)]
        for i in range(0, len(perm), 64):
            b = perm[i : i + 64]
            g = torch.randint(0, 8, (len(b),), device=device, generator=aug_gen)
            hb, fb = apply_d4(hist_g[b], fut_g[b], g)
            bm = best_m[b]
            yb = fb[torch.arange(len(b), device=device), bm, 0, 0:3]
            rb = fb[:, 0, 0, 6:15]
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                pred = actor(hb, pm_g[b], rb)
                loss = F.huber_loss(pred, yb, delta=0.5)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(actor.parameters(), 2.0)
            opt.step()
        sched.step()
        if (ep + 1) % 20 == 0 or ep == epochs - 1:
            actor.eval()
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                pv = actor(hist_g[va_idx], pm_g[va_idx], ref0_all[va_idx]).float()
                vl = float(F.huber_loss(pv, target_a0[va_idx], delta=0.5).item())
            if vl < best_loss:
                best_loss = vl
                best_st = copy.deepcopy(actor.state_dict())
    if best_st is not None:
        actor.load_state_dict(best_st)
    actor.eval()
    return actor


def train_scalar_300ep_d4(ds: dict, cfg: dict, device: torch.device, seed: int, epochs: int = 300):
    hist_g, pm_g, fut_g = ds["hist"].to(device), ds["pm"].to(device), ds["fut"].to(device)
    s_g, t_g, fail_g, cu_g, J_g, ep_g = ds["s"].to(device), ds["t"].to(device), ds["fail"].to(device), ds["cu"].to(device), ds["J"].to(device), ds["ep"].to(device)
    L, K = hist_g.shape[1], fut_g.shape[2]
    ue = torch.unique(ep_g)
    pe = ue[torch.randperm(len(ue), generator=torch.Generator().manual_seed(seed + 77)).to(device)]
    tr_e = set(pe[: int(0.85 * len(pe))].cpu().tolist())
    m_tr = torch.tensor([int(e) in tr_e for e in ep_g.cpu().tolist()], device=device, dtype=torch.bool)
    tr_idx = m_tr.nonzero(as_tuple=False).squeeze(-1)
    va_idx = (~m_tr).nonzero(as_tuple=False).squeeze(-1)

    torch.manual_seed(seed)
    model = CrossAttnSequenceValueNet(34, 16, L, K).to(device)
    fit_scaler_d4(
        model.scaler, hist_g[tr_idx], pm_g[tr_idx], fut_g[tr_idx], s_g[tr_idx], t_g[tr_idx],
        J_g[tr_idx] - cu_g[tr_idx], J_g[tr_idx], fail_g[tr_idx], use_d4=True,
    )
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    aug_gen = torch.Generator(device=device).manual_seed(seed + 999)
    samp_gen = torch.Generator(device=device).manual_seed(seed + 2025)
    j_scale = float(J_g[tr_idx].float().std().clamp_min(1.0).item())
    best_v, best_st = 1e18, None

    for ep in range(epochs):
        model.train()
        perm = tr_idx[torch.randperm(len(tr_idx), device=device, generator=samp_gen)]
        for i in range(0, len(perm), 64):
            b = perm[i : i + 64]
            g = torch.randint(0, 8, (len(b),), device=device, generator=aug_gen)
            hb, fb = apply_d4(hist_g[b], fut_g[b], g)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                pred = model(hb, pm_g[b], fb, cu_g[b], cfg)["J_hat"]
                loss = F.huber_loss((pred - J_g[b]) / j_scale, torch.zeros_like(pred), delta=1.0)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()
        if (ep + 1) % 20 == 0 or ep == epochs - 1:
            model.eval()
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                jh = torch.cat(
                    [model(hist_g[va_idx[i : i + 64]], pm_g[va_idx[i : i + 64]], fut_g[va_idx[i : i + 64]], cu_g[va_idx[i : i + 64]], cfg)["J_hat"].float()
                     for i in range(0, len(va_idx), 64)], dim=0,
                )
                jt = J_g[va_idx].float()
                sel = jh.argmin(dim=-1)
                reg = float((jt[torch.arange(len(sel), device=device), sel] - jt.min(dim=-1).values).mean().item())
            if reg < best_v:
                best_v = reg
                best_st = copy.deepcopy(model.state_dict())
    if best_st is not None:
        model.load_state_dict(best_st)
    model.eval()
    return model


@torch.no_grad()
def eval_ranking(model, ds, cfg, device, seed):
    hist_g, pm_g, fut_g, cu_g, J_g, ep_g = ds["hist"].to(device), ds["pm"].to(device), ds["fut"].to(device), ds["cu"].to(device), ds["J"].to(device), ds["ep"].to(device)
    ue = torch.unique(ep_g)
    pe = ue[torch.randperm(len(ue), generator=torch.Generator().manual_seed(seed + 77)).to(device)]
    tr_e = set(pe[: int(0.85 * len(pe))].cpu().tolist())
    m_tr = torch.tensor([int(e) in tr_e for e in ep_g.cpu().tolist()], device=device, dtype=torch.bool)
    va_idx = (~m_tr).nonzero(as_tuple=False).squeeze(-1)

    model.eval()
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        jh = torch.cat(
            [model(hist_g[va_idx[i : i + 64]], pm_g[va_idx[i : i + 64]], fut_g[va_idx[i : i + 64]], cu_g[va_idx[i : i + 64]], cfg)["J_hat"].float().cpu()
             for i in range(0, len(va_idx), 64)], dim=0,
        ).numpy()
    jt = J_g[va_idx].float().cpu().numpy()
    rhos, top3, regs, fa, acc = [], [], [], 0, 0
    for i in range(len(jt)):
        r, _ = spearmanr(jh[i], jt[i])
        if np.isfinite(r):
            rhos.append(float(r))
        pb = int(np.argmin(jh[i]))
        ord_t = np.argsort(jt[i])
        top3.append(1.0 if pb in ord_t[:3] else 0.0)
        regs.append(float(jt[i, pb] - jt[i, ord_t[0]]))
        if jh[i, pb] < jh[i, 0]:
            acc += 1
            if jt[i, pb] > jt[i, 0]:
                fa += 1
    return {
        "r_sel": float(np.mean(regs)),
        "rho": float(np.mean(rhos)),
        "top3_pct": 100.0 * float(np.mean(top3)),
        "zero_anc_pct": 100.0 * fa / max(acc, 1),
    }


@torch.no_grad()
def eval_policy_on_env(env, c_ev, tm_ev, cfg, mode, device, seed, model=None, stage1="mppi", stage2="mppi_pooled", hist_window=32, measure_slack=False):
    B = env.num_envs
    L, dt = int(cfg["history_len"]), float(cfg["dt"])
    L_cab = float(cfg["cable_length"])
    decoder = KnotDecoder(cfg, device)
    knot_idx = decoder.knot_indices
    H = int(decoder.W_interp.shape[0])
    full_idx = torch.arange(H, device=device, dtype=torch.long)

    fb = NominalLQRFlatnessController(B, cfg, device)
    l1 = L1AdaptiveDisturbanceEstimator(B, dt, device, alpha_s=10.0, omega_c=12.0, sig_clip=3.5)
    tr = ObsV2Tracker(B, dt, device, ema_beta=0.40, yaw_aligned=True)
    hb = HistoryBuffer(B, L, 34, device)
    mppi = MinimalResidualMPPI(
        cfg, decoder, device, noise_std=(1.1, 1.1, 0.8), noise_clip=2.5,
        temperature=0.50, num_samples=64, ess_target=8.0, two_stage=True,
        refine_scale=0.40, top3_guard=True, stage1_mode=stage1, stage2_mode=stage2, elite_k=6,
    )
    mg = torch.Generator(device=device).manual_seed(91777)

    slack_steps = torch.zeros(B, device=device)
    active_steps = torch.zeros(B, device=device)
    snap_events = torch.zeros(B, device=device)
    prev_slack = torch.zeros(B, dtype=torch.bool, device=device)
    a_prev_cmd = torch.zeros((B, 3), device=device)

    def _pol(obs33, e, step):
        nonlocal prev_slack, a_prev_cmd
        s = e.get_noisy_state_dict()
        if step == 0:
            fb.reset(); l1.reset(); hb.reset(); ov = tr.reset(s)
            prev_slack.zero_(); a_prev_cmd.zero_()
        else:
            ov = tr.step_obs(s, e.active)
        hb.push(ov)

        if measure_slack:
            st_true = e.get_state_dict()
            hook_w = st_true["drone_pos"] + torch.einsum("bij,j->bi", st_true["drone_R"], torch.tensor([0.0, 0.0, -0.05], device=device))
            dist = (st_true["payload_pos"] - hook_w).norm(dim=-1)
            act = e.active.bool()
            is_sl = (dist < (L_cab - 0.015)) & act
            slack_steps.add_(is_sl.float())
            active_steps.add_(act.float())
            snap_events.add_((prev_slack & (~is_sl) & act).float())
            prev_slack = is_sl

        a_fb = fb.act(s)
        if mode == "lqr":
            a_out = a_fb
        elif mode == "l1_lqr":
            sig = l1.update(s["drone_vel"], a_prev_cmd)
            a_out = a_fb - sig
        elif mode == "l1_mppi":
            sig = l1.update(s["drone_vel"], a_prev_cmd)
            rp_full = e.get_ref_preview(full_idx)
            def _sc_rk2(dkc, dUc):
                return l1_rk2_rollout_score(s, sig, dkc, dUc, rp_full, c_ev, fb.gains, fb.e_i)
            da_y, _ = mppi.select(B, _sc_rk2, generator=mg, use_zero_anchor=True)
            _, r_y2w = extract_yaw_rot(s["drone_R"])
            a_out = a_fb - sig + torch.einsum("bij,bj->bi", r_y2w, da_y)
        elif mode == "hist_tf_actor":
            rp = e.get_ref_preview(knot_idx)
            hc, pmc = hb.get()
            dp, dR = s["drone_pos"], s["drone_R"]
            ft0 = build_residual_future_tokens(torch.zeros((B, 1, 6, 3), device=device), rp, dp, knot_idx, dt, drone_R=dR)
            da_y = model(hc, pmc, ft0[:, 0, 0, 6:15])
            _, r_y2w = extract_yaw_rot(dR)
            a_out = a_fb + torch.einsum("bij,bj->bi", r_y2w, da_y)
        else:  # symval critic
            rp = e.get_ref_preview(knot_idx)
            hc, pmc = hb.get()
            if hist_window < L:
                pmc = pmc.clone()
                pmc[:, : L - hist_window] = True
            kv, vm = model.encode_history(hc, pmc)
            dp, dR = s["drone_pos"], s["drone_R"]
            def _sc(dkc, dUc):
                ft = build_residual_future_tokens(dkc, rp, dp, knot_idx, dt, drone_R=dR)
                cu = compute_action_cost(dUc, torch.zeros((B, dUc.shape[1], 3), device=device), c_ev)
                return model.score_from_cache(kv, vm, ft, cu, c_ev)["J_hat"]
            da_y, _ = mppi.select(B, _sc, generator=mg, use_zero_anchor=True)
            _, r_y2w = extract_yaw_rot(dR)
            a_out = a_fb + torch.einsum("bij,bj->bi", r_y2w, da_y)

        a_prev_cmd = a_out.detach().clone()
        return a_out

    m, _ = evaluate_controller(env, _pol, c_ev, "ood_all", tm_ev, seed=seed)
    res = {
        "succ_pct": round(100.0 * float(m["success_rate"]), 2),
        "fail_pct": round(100.0 * float(m["physical_fail_rate"]), 2),
        "cost": round(float(m["fixed_horizon_cost"]), 1),
    }
    if measure_slack:
        res["slack_ep_pct"] = round(float((slack_steps > 0).float().mean().item()) * 100.0, 2)
        res["slack_time_pct"] = round(float((slack_steps / active_steps.clamp_min(1.0)).mean().item()) * 100.0, 3)
        res["snap_per_ep"] = round(float(snap_events.mean().item()), 3)
    return res


def _agg(runs: list[dict]) -> dict:
    return {
        "succ_mean": round(float(np.mean([r["succ_pct"] for r in runs])), 2),
        "succ_std":  round(float(np.std([r["succ_pct"] for r in runs])), 2),
        "fail_mean": round(float(np.mean([r["fail_pct"] for r in runs])), 2),
        "cost_mean": round(float(np.mean([r["cost"] for r in runs])), 1),
    }


def main():
    t0 = time.time()
    device = torch.device("cuda:0")
    cfg = copy.deepcopy(load_slung_config(str(REPO / "configs/slung_load.json")))
    cfg["cable_damping"] = 12.0
    L, K = int(cfg["history_len"]), len(cfg["knots"]["indices"])
    out = _load_out()

    tasks5 = ["straight_ood", "turn_ood", "whip_4m_1.6s", "whip_uturn_180deg", "whip_climb_3d"]

    # ── STAGE 1: SOTA Analytical & Sampling-MPC (L1-LQR + L1-MPPI, 5 seeds) ──
    if "stage1_sota_classical" not in out:
        print("=== STAGE 1: L1-Adaptive LQR & L1-Adaptive Online RK2 MPPI (5 seeds, eta=[0.90,1.05]) ===", flush=True)
        st1 = {"l1_lqr": {}, "l1_mppi": {}}
        for tm in tasks5:
            c_ev, tm_ev, is_yaw = _eval_cfg_for_task(cfg, tm)
            env = RealisticSlungEnv(
                c_ev, num_envs=320, device=str(device), mass_split="ood_all",
                task_mode=tm_ev, seed=2000, thrust_eff_range=(0.90, 1.05),
                wind_speed_max=2.5, gust_std=0.4, enable_gust_noise=True, enable_obs_noise=True,
            )
            r_l1 = [eval_policy_on_env(env, c_ev, tm_ev, cfg, "l1_lqr", device, 2000 + sd) for sd in SEEDS]
            r_mp = [eval_policy_on_env(env, c_ev, tm_ev, cfg, "l1_mppi", device, 2000 + sd) for sd in SEEDS]
            st1["l1_lqr"][tm] = _agg(r_l1)
            st1["l1_mppi"][tm] = _agg(r_mp)
            print(f"  {tm}: L1-LQR={st1['l1_lqr'][tm]['succ_mean']}±{st1['l1_lqr'][tm]['succ_std']}%, L1-MPPI={st1['l1_mppi'][tm]['succ_mean']}±{st1['l1_mppi'][tm]['succ_std']}%", flush=True)
            del env
            torch.cuda.empty_cache()

        # Benchmark B=1 GPU latency for L1-MPPI
        c_ev, tm_ev, _ = _eval_cfg_for_task(cfg, "straight_ood")
        env1 = RealisticSlungEnv(c_ev, num_envs=1, device=str(device), mass_split="ood_all", task_mode=tm_ev, seed=42, thrust_eff_range=(0.90, 1.05))
        s1 = env1.get_noisy_state_dict()
        decoder = KnotDecoder(cfg, device)
        H = int(decoder.W_interp.shape[0])
        rp_f = env1.get_ref_preview(torch.arange(H, device=device, dtype=torch.long))
        fb1 = NominalLQRFlatnessController(1, cfg, device)
        sig1 = torch.zeros((1, 3), device=device)
        mppi1 = MinimalResidualMPPI(cfg, decoder, device, num_samples=64, ess_target=8.0, two_stage=True, refine_scale=0.40, top3_guard=True)
        mg1 = torch.Generator(device=device).manual_seed(42)
        def _sc1(dkc, dUc):
            return l1_rk2_rollout_score(s1, sig1, dkc, dUc, rp_f, c_ev, fb1.gains, fb1.e_i)
        for _ in range(5):
            mppi1.select(1, _sc1, generator=mg1, use_zero_anchor=True)
        torch.cuda.synchronize()
        lats = []
        for _ in range(40):
            t_s = time.perf_counter()
            mppi1.select(1, _sc1, generator=mg1, use_zero_anchor=True)
            torch.cuda.synchronize()
            lats.append((time.perf_counter() - t_s) * 1000.0)
        st1["l1_mppi_gpu_b1_ms"] = {"p50": round(float(np.median(lats)), 2), "p95": round(float(np.percentile(lats, 95)), 2)}
        print(f"  L1-MPPI B=1 GPU latency: {st1['l1_mppi_gpu_b1_ms']}", flush=True)
        del env1
        torch.cuda.empty_cache()

        for mname in ("l1_lqr", "l1_mppi"):
            st1[mname]["mean_5task"] = round(float(np.mean([st1[mname][t]["succ_mean"] for t in tasks5])), 2)
        out["stage1_sota_classical"] = st1
        _save_out(out)

    # ── STAGE 2: 5-Seed Hist-TF Actor (300 ep + D4) & Unified 5-Seed Planners ─
    if "stage2_unified_5seed_planners" not in out:
        print("=== STAGE 2: 5-Seed Hist-TF Actor (300 ep) & Unified 5-Seed Planners ===", flush=True)
        ds = torch.load(REPO / "runs/v2_full/realistic/dataset_realistic_8regime.pt", map_location="cpu", weights_only=False)
        actors = []
        for sd in SEEDS:
            cp = CKPT_DIR / f"hist_tf_actor_seed{sd}.pt"
            if cp.exists():
                act = HistTFActor(34, L).to(device)
                act.load_state_dict(torch.load(cp, map_location=device, weights_only=False))
                act.eval()
            else:
                print(f"  Training Hist-TF Actor seed={sd} (300 ep + D4)...", flush=True)
                act = train_hist_tf_actor(ds, cfg, device, seed=sd, epochs=300)
                torch.save(act.state_dict(), cp)
            actors.append((sd, act))
        del ds
        torch.cuda.empty_cache()

        critics = []
        for sd in SEEDS:
            mod = CrossAttnSequenceValueNet(34, 16, L, K).to(device)
            mod.load_state_dict(torch.load(REPO / f"runs/v2_full/realistic/rel_tilt_seed{sd}.pt", map_location=device, weights_only=False)["state_dict"])
            mod.eval()
            critics.append((sd, mod))

        st2 = {"hist_tf_5seed": {}, "mppi_2stage": {}, "cem_mppi_hybrid": {}, "cem_2stage": {}}
        for tm in tasks5:
            c_ev, tm_ev, _ = _eval_cfg_for_task(cfg, tm)
            env = RealisticSlungEnv(
                c_ev, num_envs=320, device=str(device), mass_split="ood_all",
                task_mode=tm_ev, seed=2000, thrust_eff_range=(0.90, 1.05),
                wind_speed_max=2.5, gust_std=0.4, enable_gust_noise=True, enable_obs_noise=True,
            )
            r_act = [eval_policy_on_env(env, c_ev, tm_ev, cfg, "hist_tf_actor", device, 2000 + sd, model=a) for sd, a in actors]
            r_mppi = [eval_policy_on_env(env, c_ev, tm_ev, cfg, "symval", device, 2000 + sd, model=m, stage1="mppi", stage2="mppi_pooled") for sd, m in critics]
            r_hyb  = [eval_policy_on_env(env, c_ev, tm_ev, cfg, "symval", device, 2000 + sd, model=m, stage1="cem_elite", stage2="mppi_stage2") for sd, m in critics]
            r_cem  = [eval_policy_on_env(env, c_ev, tm_ev, cfg, "symval", device, 2000 + sd, model=m, stage1="cem_elite", stage2="cem_elite") for sd, m in critics]
            st2["hist_tf_5seed"][tm]   = _agg(r_act)
            st2["mppi_2stage"][tm]     = _agg(r_mppi)
            st2["cem_mppi_hybrid"][tm] = _agg(r_hyb)
            st2["cem_2stage"][tm]      = _agg(r_cem)
            print(f"  {tm}: HistTF={st2['hist_tf_5seed'][tm]['succ_mean']}%, MPPI={st2['mppi_2stage'][tm]['succ_mean']}%, Hyb={st2['cem_mppi_hybrid'][tm]['succ_mean']}%, CEM={st2['cem_2stage'][tm]['succ_mean']}%", flush=True)
            del env
            torch.cuda.empty_cache()

        for k in st2:
            st2[k]["mean_5task"] = round(float(np.mean([st2[k][t]["succ_mean"] for t in tasks5])), 2)
        out["stage2_unified_5seed_planners"] = st2
        _save_out(out)

    # ── STAGE 3: Full 5-Seed Controlled 300-Epoch + D4 Ablations (Table IV) ──
    if "stage3_table4_5seed" not in out:
        print("=== STAGE 3: Full 5-Seed Controlled 300-ep + D4 Table IV Ablation ===", flush=True)
        ds = torch.load(REPO / "runs/v2_full/realistic/dataset_realistic_8regime.pt", map_location="cpu", weights_only=False)
        mods = {"scalar": [], "decomp": [], "ldiff": [], "full": []}
        rank_acc = {k: [] for k in mods}

        for sd in SEEDS:
            # Scalar 300ep+D4
            cp_s = CKPT_DIR / f"scalar_300ep_d4_seed{sd}.pt"
            if cp_s.exists():
                ms = CrossAttnSequenceValueNet(34, 16, L, K).to(device)
                ms.load_state_dict(torch.load(cp_s, map_location=device, weights_only=False))
                ms.eval()
            else:
                print(f"  Training Scalar seed={sd} (300 ep + D4)...", flush=True)
                ms = train_scalar_300ep_d4(ds, cfg, device, seed=sd, epochs=300)
                torch.save(ms.state_dict(), cp_s)
            mods["scalar"].append((sd, ms))

            # Decomp Only 300ep+D4
            cp_d = CKPT_DIR / f"decomp_300ep_d4_seed{sd}.pt"
            if cp_d.exists():
                md = CrossAttnSequenceValueNet(34, 16, L, K).to(device)
                md.load_state_dict(torch.load(cp_d, map_location=device, weights_only=False))
                md.eval()
            else:
                print(f"  Training Decomp-Only seed={sd} (300 ep + D4)...", flush=True)
                md, _ = train_cross_attn_bf16(
                    ds["hist"].to(device), ds["pm"].to(device), ds["fut"].to(device),
                    ds["s"].to(device), ds["t"].to(device), ds["fail"].to(device),
                    ds["cu"].to(device), ds["J"].to(device), ds["ep"].to(device),
                    cfg, device, epochs=300, seed=sd, use_d4=True, lam_diff=0.0, use_tilt=False,
                )
                md.eval()
                torch.save(md.state_dict(), cp_d)
            mods["decomp"].append((sd, md))

            # Uniform (+L_diff) & Full (+Rel-KL-TILT)
            mu = CrossAttnSequenceValueNet(34, 16, L, K).to(device)
            mu.load_state_dict(torch.load(REPO / f"runs/v2_full/realistic/unif_seed{sd}.pt", map_location=device, weights_only=False)["state_dict"])
            mu.eval()
            mods["ldiff"].append((sd, mu))

            mf = CrossAttnSequenceValueNet(34, 16, L, K).to(device)
            mf.load_state_dict(torch.load(REPO / f"runs/v2_full/realistic/rel_tilt_seed{sd}.pt", map_location=device, weights_only=False)["state_dict"])
            mf.eval()
            mods["full"].append((sd, mf))

            for k, mobj in [("scalar", ms), ("decomp", md), ("ldiff", mu), ("full", mf)]:
                rank_acc[k].append(eval_ranking(mobj, ds, cfg, device, sd))
            print(f"  Offline ranking seed={sd} done.", flush=True)

        del ds
        torch.cuda.empty_cache()

        # Closed-loop U-Turn & Whip Sprint across all 5 seeds
        cl_acc = {k: {"whip_uturn_180deg": [], "whip_4m_1.6s": []} for k in mods}
        for tm in ["whip_uturn_180deg", "whip_4m_1.6s"]:
            c_ev, tm_ev, _ = _eval_cfg_for_task(cfg, tm)
            env = RealisticSlungEnv(
                c_ev, num_envs=320, device=str(device), mass_split="ood_all",
                task_mode=tm_ev, seed=2000, thrust_eff_range=(0.90, 1.05),
                wind_speed_max=2.5, gust_std=0.4, enable_gust_noise=True, enable_obs_noise=True,
            )
            for k in mods:
                cl_acc[k][tm] = [eval_policy_on_env(env, c_ev, tm_ev, cfg, "symval", device, 2000 + sd, model=m) for sd, m in mods[k]]
            del env
            torch.cuda.empty_cache()

        st3 = {}
        for k in mods:
            st3[k] = {
                "r_sel_mean": round(float(np.mean([x["r_sel"] for x in rank_acc[k]])), 2),
                "r_sel_std":  round(float(np.std([x["r_sel"] for x in rank_acc[k]])), 2),
                "rho_mean":   round(float(np.mean([x["rho"] for x in rank_acc[k]])), 3),
                "top3_mean":  round(float(np.mean([x["top3_pct"] for x in rank_acc[k]])), 1),
                "zanc_mean":  round(float(np.mean([x["zero_anc_pct"] for x in rank_acc[k]])), 1),
                "uturn_cl":   _agg(cl_acc[k]["whip_uturn_180deg"]),
                "sprint_cl":  _agg(cl_acc[k]["whip_4m_1.6s"]),
            }
            print(f"  Table IV 5-seed {k}: r_sel={st3[k]['r_sel_mean']}±{st3[k]['r_sel_std']}, rho={st3[k]['rho_mean']}, top3={st3[k]['top3_mean']}%, 0-anc={st3[k]['zanc_mean']}%, UTurn={st3[k]['uturn_cl']['succ_mean']}±{st3[k]['uturn_cl']['succ_std']}%", flush=True)
        out["stage3_table4_5seed"] = st3
        _save_out(out)

    # ── STAGE 4: Full 5-Seed L_H, 5-Seed Slack, & 5-Seed w/o D4 ──────────────
    if "stage4_mechanisms_5seed" not in out:
        print("=== STAGE 4: Full 5-Seed L_H, Slack, & w/o D4 Directional Ablation ===", flush=True)
        ds = torch.load(REPO / "runs/v2_full/realistic/dataset_realistic_8regime.pt", map_location="cpu", weights_only=False)
        nod4_mods = []
        for sd in SEEDS:
            cp = CKPT_DIR / f"nod4_300ep_seed{sd}.pt"
            if cp.exists():
                mn = CrossAttnSequenceValueNet(34, 16, L, K).to(device)
                mn.load_state_dict(torch.load(cp, map_location=device, weights_only=False))
                mn.eval()
            else:
                print(f"  Training w/o D4 seed={sd} (300 ep)...", flush=True)
                mn, _ = train_cross_attn_bf16(
                    ds["hist"].to(device), ds["pm"].to(device), ds["fut"].to(device),
                    ds["s"].to(device), ds["t"].to(device), ds["fail"].to(device),
                    ds["cu"].to(device), ds["J"].to(device), ds["ep"].to(device),
                    cfg, device, epochs=300, seed=sd, use_d4=False, lam_diff=0.5, use_tilt=False,
                )
                mn.eval()
                torch.save(mn.state_dict(), cp)
            nod4_mods.append((sd, mn))
        del ds
        torch.cuda.empty_cache()

        unif_mods, full_mods = [], []
        for sd in SEEDS:
            mu = CrossAttnSequenceValueNet(34, 16, L, K).to(device)
            mu.load_state_dict(torch.load(REPO / f"runs/v2_full/realistic/unif_seed{sd}.pt", map_location=device, weights_only=False)["state_dict"])
            mu.eval(); unif_mods.append((sd, mu))
            mf = CrossAttnSequenceValueNet(34, 16, L, K).to(device)
            mf.load_state_dict(torch.load(REPO / f"runs/v2_full/realistic/rel_tilt_seed{sd}.pt", map_location=device, weights_only=False)["state_dict"])
            mf.eval(); full_mods.append((sd, mf))

        # 5-seed w/o D4 vs with D4
        d4_5seed = {}
        for tm in ["reverse_negX_3.5m", "diag_4.95m", "yaw_120deg", "whip_hairpin_135"]:
            c_ev, tm_ev, is_yaw = _eval_cfg_for_task(cfg, tm)
            env = RealisticSlungEnv(
                c_ev, num_envs=320, device=str(device), mass_split="ood_all",
                task_mode=tm_ev, seed=2000, thrust_eff_range=(0.90, 1.05),
                wind_speed_max=2.5, gust_std=0.4, enable_gust_noise=True, enable_obs_noise=True,
            )
            if is_yaw:
                attach_fixed_yaw(env, float(np.deg2rad(120.0)))
            r_no  = [eval_policy_on_env(env, c_ev, tm_ev, cfg, "symval", device, 2000 + sd, model=m) for sd, m in nod4_mods]
            r_yes = [eval_policy_on_env(env, c_ev, tm_ev, cfg, "symval", device, 2000 + sd, model=m) for sd, m in unif_mods]
            d4_5seed[tm] = {"no_d4": _agg(r_no), "with_d4": _agg(r_yes)}
            print(f"  D4 5-seed {tm}: no_d4={d4_5seed[tm]['no_d4']['succ_mean']}±{d4_5seed[tm]['no_d4']['succ_std']}% vs with_d4={d4_5seed[tm]['with_d4']['succ_mean']}±{d4_5seed[tm]['with_d4']['succ_std']}%", flush=True)
            del env
            torch.cuda.empty_cache()

        # 5-seed L_H & 5-seed Slack/Snap
        lh_5seed, slack_5seed = {}, {}
        for tm in ["straight_ood", "whip_uturn_180deg", "whip_4m_1.6s"]:
            c_ev, tm_ev, _ = _eval_cfg_for_task(cfg, tm)
            env = RealisticSlungEnv(
                c_ev, num_envs=320, device=str(device), mass_split="ood_all",
                task_mode=tm_ev, seed=2000, thrust_eff_range=(0.90, 1.05),
                wind_speed_max=2.5, gust_std=0.4, enable_gust_noise=True, enable_obs_noise=True,
            )
            lh_5seed[tm] = {}
            for lh in [1, 4, 16, 32]:
                runs = [eval_policy_on_env(env, c_ev, tm_ev, cfg, "symval", device, 2000 + sd, model=m, hist_window=lh, measure_slack=(lh == 32 and tm == "whip_4m_1.6s")) for sd, m in full_mods]
                lh_5seed[tm][str(lh)] = _agg(runs)
                if lh == 32 and tm == "whip_4m_1.6s":
                    lqr_r = [eval_policy_on_env(env, c_ev, tm_ev, cfg, "lqr", device, 2000 + sd, measure_slack=True) for sd in SEEDS]
                    l1_r  = [eval_policy_on_env(env, c_ev, tm_ev, cfg, "l1_lqr", device, 2000 + sd, measure_slack=True) for sd in SEEDS]
                    slack_5seed["whip_4m_1.6s"] = {
                        "lqr_slack_ep": [round(float(np.mean([r["slack_ep_pct"] for r in lqr_r])), 1), round(float(np.std([r["slack_ep_pct"] for r in lqr_r])), 1)],
                        "l1_slack_ep":  [round(float(np.mean([r["slack_ep_pct"] for r in l1_r])), 1),  round(float(np.std([r["slack_ep_pct"] for r in l1_r])), 1)],
                        "sv_slack_ep":  [round(float(np.mean([r["slack_ep_pct"] for r in runs])), 1),  round(float(np.std([r["slack_ep_pct"] for r in runs])), 1)],
                        "lqr_snap":     [round(float(np.mean([r["snap_per_ep"] for r in lqr_r])), 2),  round(float(np.std([r["snap_per_ep"] for r in lqr_r])), 2)],
                        "sv_snap":      [round(float(np.mean([r["snap_per_ep"] for r in runs])), 2),   round(float(np.std([r["snap_per_ep"] for r in runs])), 2)],
                    }
            del env
            torch.cuda.empty_cache()

        out["stage4_mechanisms_5seed"] = {"d4_5seed": d4_5seed, "lh_5seed": lh_5seed, "slack_5seed": slack_5seed}
        out["total_elapsed_s"] = round(time.time() - t0, 1)
        _save_out(out)

    print("FULL_5SEED_SOTA_BENCHMARK_DONE!", flush=True)


if __name__ == "__main__":
    main()
