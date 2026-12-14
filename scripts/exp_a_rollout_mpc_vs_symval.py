#!/usr/bin/env python3
"""Experiment A (P0): Head-to-Head Rollout MPC vs. SymVal Comparison.

Compares five planners/scorers under strictly identical snapshots, candidate pools,
LQR-Flatness chassis, horizon, and cost function:
  A1. Nominal Physics MPPI   : Batched GPU RK2 coupled quad-load rollout with nominal (m_p0, eta=1, w=0).
  A2. Learned-Dynamics MPPI  : History-conditioned neural autoregressive dynamics rollout trained on the
                               EXACT SAME 6,560-origin F330 dataset.
  A3. Adaptive Physics MPPI  : Batched GPU RK2 rollout augmented with online history-estimated L1/EMA
                               disturbance acceleration residual.
  A4. Oracle-Parameter MPPI  : Privileged GPU RK2 rollout with ground-truth (m_p, eta, w, tau_m)
                               (privileged reference, not continuous global optimum).
  A5. SymVal (Ours)          : Direct history-cached cross-attention sequence value critic.

Part A.1: Paired ranking evaluation on 160 held-out OOD origins (Whip Sprint, 180-deg U-Turn, 135-deg Hairpin)
          reporting Spearman rho, Kendall tau, Top-1, Top-3, Selection Regret, Relative Regret,
          False 0-Anchor Accept Rate, and ranking degradation vs. model mismatch |m_p - m_p0| & wind.
Part A.2: Equal-candidate (M=64, H=64) AND Real-Time <= 20 ms budget closed-loop evaluation with
          properly synchronized GPU timing (50 warmups, 300 timed steps, P50/P95/P99 & deadline miss rate).
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from envs.slung_load import load_slung_config, slung_reference
from mbrl.minimal_v2 import (
    CrossAttnSequenceValueNet,
    MinimalResidualMPPI,
    NominalLQRFlatnessController,
    ObsV2Tracker,
    build_residual_future_tokens,
    extract_yaw_rot,
)
from mbrl.scenarios import make_canonical_eval_cfg
from mbrl.seq_value import HistoryBuffer
from mbrl.slung_control import KnotDecoder, compute_action_cost, compute_step_cost, compute_terminal_cost
from scripts.run_f330_full_paper_suite import _eval_cfg_for_task, _load_critic, _make_f330_env

REPO = Path(__file__).resolve().parent.parent
CFG_PATH = REPO / "configs/airframes/dji_f330_06m.json"
OUT_DIR = REPO / "runs/exp_133716/exp_a_fixed_rk4"
OUT_DIR.mkdir(parents=True, exist_ok=True)


# ── Fair, High-Fidelity Batched GPU RK2 Coupled Slung-Load Rollout Scorer ────
@torch.no_grad()
def rk2_physics_rollout_score(
    s_obs: dict,
    dU_yaw: torch.Tensor,
    rp_full: torch.Tensor,
    cfg: dict,
    gains: dict,
    e_i_init: torch.Tensor,
    a_hat_init: torch.Tensor,
    m_p_use: torch.Tensor,
    eta_use: torch.Tensor,
    wind_use: torch.Tensor,
    tau_m_use: torch.Tensor,
    disturb_acc_est: Optional[torch.Tensor] = None,
    substeps_per_step: int = 4,
) -> torch.Tensor:
    """Vectorized GPU RK2 rollout of coupled quadrotor-cable-payload dynamics with exact
    LQR-Flatness chassis feedback, actuator lag, mass/thrust-sag scaling, wind drag, and
    exact discounted stage + terminal + crash-floor + action cost matching Genesis.
    """
    B, N, H, _ = dU_yaw.shape
    device = dU_yaw.device
    dt = float(cfg["dt"])
    L = float(cfg["cable_length"])
    g = float(cfg["gravity"])
    m_q = float(cfg["quad_mass"])
    m_p0 = float(cfg["nominal_payload_mass"])
    gamma = float(cfg["cost"]["gamma"])
    lam_t = float(cfg["cost"]["lambda_terminal"])
    w_fail = float(cfg["cost"]["w_fail"])
    qs = torch.tensor(cfg["cost"]["q_stage"], device=device, dtype=torch.float32)
    pt = torch.tensor(cfg["cost"]["p_terminal"], device=device, dtype=torch.float32)
    sc = cfg["cost"]["scales"]
    fail_sf = torch.tensor(cfg["cost"]["fail_step_floor"], device=device, dtype=torch.float32)
    fail_tf = torch.tensor(cfg["cost"]["fail_terminal_floor"], device=device, dtype=torch.float32)
    af = cfg.get("airframe", {})
    c_dq = float(af.get("drag_quad_q", 0.032))
    c_dp = float(af.get("drag_quad_p", 0.0020))
    c_lin = float(af.get("drag_lin_q", [0.20, 0.20, 0.12])[0])

    # Expand initial states [B, N, 3]
    pq = s_obs["drone_pos"][:, None, :].expand(B, N, 3).clone()
    vq = s_obs["drone_vel"][:, None, :].expand(B, N, 3).clone()
    qh = s_obs["cable_dir"][:, None, :].expand(B, N, 3).clone()
    qhd = s_obs["cable_dir_rate"][:, None, :].expand(B, N, 3).clone()
    ei = e_i_init[:, None, :].expand(B, N, 3).clone()
    a_phys = a_hat_init[:, None, :].expand(B, N, 3).clone()

    _, r_y2w = extract_yaw_rot(s_obs["drone_R"])
    dU_w = torch.einsum("bij,bnhj->bnhi", r_y2w, dU_yaw)

    mp = m_p_use[:, None, None]      # [B, 1, 1]
    eta = eta_use[:, None, None]     # [B, 1, 1]
    w_v = wind_use[:, None, :]       # [B, 1, 3]
    tau = tau_m_use[:, None, None].clamp_min(0.005)
    d_est = disturb_acc_est[:, None, :] if disturb_acc_est is not None else None

    m_nom_tot = m_q + m_p0
    m_true_tot = m_q + mp
    mass_gain = eta * (m_nom_tot / m_true_tot)

    kx, kv, kq, kqd = gains["kx"], gains["kv"], gains["kq"], gains["kqd"]
    kzp, kzv = gains["kzp"], gains["kzv"]
    e3_g = torch.tensor([0.0, 0.0, g], device=device, dtype=torch.float32)

    s_accum = torch.zeros((B, N, 4), device=device)
    failed = torch.zeros((B, N), dtype=torch.bool, device=device)
    g_pow = 1.0
    dt_sub = dt / max(int(substeps_per_step), 1)
    alpha_lag = 1.0 - torch.exp(-dt_sub / tau)

    def _deriv(vq_i, qh_i, qhd_i, a_p_i):
        # Actual net quad acceleration under mass/thrust mismatch + aerodynamic drag
        vr_q = vq_i - w_v
        f_drag_q = -c_lin * vr_q - c_dq * vr_q.norm(dim=-1, keepdim=True) * vr_q
        a_net = mass_gain * (a_p_i + e3_g) - e3_g + f_drag_q / m_true_tot
        if d_est is not None:
            a_net = a_net + d_est
        # Payload relative drag + taut-pendulum equation
        vp_i = vq_i + L * qhd_i
        vr_p = vp_i - w_v
        a_drag_p = (-c_dp * vr_p.norm(dim=-1, keepdim=True) * vr_p) / mp.clamp_min(0.04)
        rhs = -e3_g - a_net + a_drag_p
        proj = rhs - (rhs * qh_i).sum(dim=-1, keepdim=True) * qh_i
        q_dot_sq = (qhd_i * qhd_i).sum(dim=-1, keepdim=True)
        q_dd = proj / L - q_dot_sq * qh_i
        return vq_i, a_net, qhd_i, q_dd

    last_ep = torch.zeros((B, N, 3), device=device)
    last_ev = torch.zeros((B, N, 3), device=device)
    last_sw = torch.zeros((B, N), device=device)
    last_swv = torch.zeros((B, N), device=device)

    for k in range(H):
        pr = rp_full[:, None, k, 0:3]
        vr = rp_full[:, None, k, 3:6]
        ar = rp_full[:, None, k, 6:9]

        pp = pq + L * qh
        vp = vq + L * qhd
        ep = pp - pr
        ev = vp - vr
        ei = (ei + ep * dt).clamp(-1.5, 1.5)

        ar_c = ar.clamp(-3.5, 3.5)
        ax_fb = ar_c[..., 0] - kx * ep[..., 0] - kv * ev[..., 0] + kq * qh[..., 0] + kqd * qhd[..., 0] - 0.55 * ei[..., 0]
        ay_fb = ar_c[..., 1] - kx * ep[..., 1] - kv * ev[..., 1] + kq * qh[..., 1] + kqd * qhd[..., 1] - 0.55 * ei[..., 1]
        az_fb = ar_c[..., 2] - kzp * ep[..., 2] - kzv * ev[..., 2] - 3.2 * ei[..., 2]
        a_cmd = torch.stack((ax_fb, ay_fb, az_fb), dim=-1) + dU_w[:, :, k, :]
        a_cmd = a_cmd.clamp(-14.0, 14.0)

        for _ in range(max(int(substeps_per_step), 1)):
            a_phys = a_phys + alpha_lag * (a_cmd - a_phys)
            dp1, dv1, dq1, dqd1 = _deriv(vq, qh, qhd, a_phys)
            pq_m = pq + 0.5 * dt_sub * dp1
            vq_m = vq + 0.5 * dt_sub * dv1
            qh_m = F.normalize(qh + 0.5 * dt_sub * dq1, dim=-1)
            qhd_m = qhd + 0.5 * dt_sub * dqd1
            dp2, dv2, dq2, dqd2 = _deriv(vq_m, qh_m, qhd_m, a_phys)
            pq = pq + dt_sub * dp2
            vq = vq + dt_sub * dv2
            qh = F.normalize(qh + dt_sub * dq2, dim=-1)
            qhd = qhd + dt_sub * dqd2
            qhd = qhd - (qhd * qh).sum(dim=-1, keepdim=True) * qh

        pp_n = pq + L * qh
        vp_n = vq + L * qhd
        ep_n = pp_n - pr
        ev_n = vp_n - vr
        sw = torch.acos((-qh[..., 2]).clamp(-1.0, 1.0))
        swv = qhd.norm(dim=-1)
        last_ep, last_ev, last_sw, last_swv = ep_n, ev_n, sw, swv

        step_fail = (pq[..., 2] < 0.45) | (pp_n[..., 2] < 0.15) | (pq[..., 2] > 4.5) | (ep_n[..., :2].norm(dim=-1) > 3.2)
        failed = failed | step_fail

        c_vec = torch.stack(
            (
                (ep_n * ep_n).sum(dim=-1) / (float(sc["pos"]) ** 2),
                (ev_n * ev_n).sum(dim=-1) / (float(sc["vel"]) ** 2),
                (sw * sw) / (float(sc["swing"]) ** 2),
                (swv * swv) / (float(sc["swing_vel"]) ** 2),
            ),
            dim=-1,
        )
        c_eff = torch.where(failed.unsqueeze(-1), fail_sf.view(1, 1, 4), c_vec)
        s_accum = s_accum + (g_pow * dt) * c_eff
        g_pow *= gamma

    t_vec = torch.stack(
        (
            (last_ep * last_ep).sum(dim=-1) / (float(sc["pos"]) ** 2),
            (last_ev * last_ev).sum(dim=-1) / (float(sc["vel"]) ** 2),
            (last_sw * last_sw) / (float(sc["swing"]) ** 2),
            (last_swv * last_swv) / (float(sc["swing_vel"]) ** 2),
        ),
        dim=-1,
    )
    t_eff = torch.where(failed.unsqueeze(-1), fail_tf.view(1, 1, 4), t_vec)
    c_u = compute_action_cost(dU_yaw, torch.zeros((B, N, 3), device=device), cfg)
    J = (s_accum * qs).sum(dim=-1) + lam_t * (t_eff * pt).sum(dim=-1) + w_fail * failed.float() + c_u
    return J


# ── A2: History-Conditioned Autoregressive Latent-Dynamics Rollout Model ─────
class LearnedDynamicsRolloutCritic(nn.Module):
    """History-conditioned autoregressive latent dynamics model (TD-MPC-style multi-step rollout)
    trained on the EXACT SAME 6,560-origin closed-loop F330 dataset as SymVal.

    Encodes 32-step history H_t into initial latent state z_0 + dynamics context c_h,
    then rolls out autoregressively over K=6 macro-steps (matching the 6 spline knots spanning H=64),
    predicting per-step stage cost and final terminal + failure cost.
    """

    def __init__(self, hist_dim: int = 34, fut_dim: int = 16, history_len: int = 32, d_model: int = 128, nhead: int = 4):
        super().__init__()
        self.hist_proj = nn.Sequential(nn.Linear(hist_dim, d_model), nn.LayerNorm(d_model), nn.GELU())
        self.pos_hist = nn.Parameter(torch.randn(1, history_len, d_model) * 0.02)
        enc_l = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=2 * d_model,
            dropout=0.05, activation="gelu", batch_first=True, norm_first=True,
        )
        self.hist_enc = nn.TransformerEncoder(enc_l, num_layers=2, enable_nested_tensor=False)
        self.hist_norm = nn.LayerNorm(d_model)
        self.z0_proj = nn.Linear(d_model, d_model)
        self.ctx_proj = nn.Linear(d_model, d_model)

        self.act_proj = nn.Sequential(nn.Linear(fut_dim, d_model), nn.LayerNorm(d_model), nn.GELU())
        self.dyn_cell = nn.GRUCell(d_model * 2, d_model)
        self.step_cost_head = nn.Sequential(nn.Linear(d_model, d_model // 2), nn.GELU(), nn.Linear(d_model // 2, 4))
        self.term_head = nn.Sequential(nn.Linear(d_model, d_model // 2), nn.GELU(), nn.Linear(d_model // 2, 4))
        self.fail_head = nn.Sequential(nn.Linear(d_model, d_model // 2), nn.GELU(), nn.Linear(d_model // 2, 1))

        self.register_buffer("h_mean", torch.zeros(hist_dim))
        self.register_buffer("h_std", torch.ones(hist_dim))
        self.register_buffer("f_mean", torch.zeros(fut_dim))
        self.register_buffer("f_std", torch.ones(fut_dim))
        self.register_buffer("s_scale", torch.ones(4))
        self.register_buffer("t_scale", torch.ones(4))

    def encode_ctx(self, hist: torch.Tensor, pad_mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        hn = (hist - self.h_mean) / self.h_std.clamp_min(1e-3)
        eh = self.hist_proj(hn) + self.pos_hist
        eh = torch.where(pad_mask.unsqueeze(-1), torch.zeros_like(eh), eh)
        mem = self.hist_norm(self.hist_enc(eh, src_key_padding_mask=pad_mask))
        # Pool valid tokens (last token is current time t)
        h_last = mem[:, -1, :]
        return self.z0_proj(h_last), self.ctx_proj(h_last)

    def rollout_score(self, z0: torch.Tensor, ctx: torch.Tensor, fut: torch.Tensor, c_u: torch.Tensor, cfg: dict) -> Dict[str, torch.Tensor]:
        B, M, K, _ = fut.shape
        fn = (fut - self.f_mean) / self.f_std.clamp_min(1e-3)
        u_emb = self.act_proj(fn)  # [B, M, K, d]

        z = z0[:, None, :].expand(B, M, -1).reshape(B * M, -1)
        c = ctx[:, None, :].expand(B, M, -1).reshape(B * M, -1)
        s_acc = torch.zeros((B * M, 4), device=fut.device, dtype=fut.dtype)
        for k in range(K):
            uk = u_emb[:, :, k, :].reshape(B * M, -1)
            z = self.dyn_cell(torch.cat([uk, c], dim=-1), z)
            s_acc = s_acc + F.softplus(self.step_cost_head(z)) / float(K)

        s_norm = s_acc.reshape(B, M, 4)
        t_norm = F.softplus(self.term_head(z)).reshape(B, M, 4)
        fail_logit = self.fail_head(z).reshape(B, M)
        p_fail = torch.sigmoid(fail_logit)

        s_hat = s_norm * self.s_scale
        t_hat = t_norm * self.t_scale
        qs = torch.tensor(cfg["cost"]["q_stage"], device=fut.device, dtype=s_hat.dtype)
        pt = torch.tensor(cfg["cost"]["p_terminal"], device=fut.device, dtype=t_hat.dtype)
        J_hat = (s_hat * qs).sum(dim=-1) + float(cfg["cost"]["lambda_terminal"]) * (t_hat * pt).sum(dim=-1) + float(cfg["cost"]["w_fail"]) * p_fail + c_u
        return {"s_norm": s_norm, "t_norm": t_norm, "fail_logit": fail_logit, "p_fail": p_fail, "J_hat": J_hat}


def train_learned_dynamics_rollout(ds: dict, cfg: dict, device: torch.device, seed: int = 11, epochs: int = 300) -> LearnedDynamicsRolloutCritic:
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = LearnedDynamicsRolloutCritic(history_len=int(cfg["history_len"])).to(device)
    hist = ds["hist"].to(device)
    pm = ds["pm"].to(device) if "pm" in ds else ds["pad_mask"].to(device)
    fut = ds["fut"].to(device)
    s_gt = ds["s"].to(device)
    t_gt = ds["t"].to(device)
    fail_gt = ds["fail"].to(device)
    cu = ds["cu"].to(device) if "cu" in ds else ds["c_u"].to(device)
    J_gt = ds["J"].to(device)

    valid = ~pm
    model.h_mean.copy_(hist[valid].mean(dim=0))
    model.h_std.copy_(hist[valid].std(dim=0).clamp_min(1e-3))
    model.f_mean.copy_(fut.reshape(-1, fut.shape[-1]).mean(dim=0))
    model.f_std.copy_(fut.reshape(-1, fut.shape[-1]).std(dim=0).clamp_min(1e-3))
    safe = fail_gt < 0.5
    model.s_scale.copy_(s_gt[safe].mean(dim=0).clamp_min(1e-2))
    model.t_scale.copy_(t_gt[safe].mean(dim=0).clamp_min(1e-2))

    # Episode-disjoint 90/10 split
    N_all = hist.shape[0]
    n_tr = int(0.9 * N_all)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
    bs = 128

    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n_tr, device=device)
        for i in range(0, n_tr, bs):
            idx = perm[i : i + bs]
            z0, ctx = model.encode_ctx(hist[idx], pm[idx])
            out = model.rollout_score(z0, ctx, fut[idx], cu[idx], cfg)
            ls = F.huber_loss(out["s_norm"], s_gt[idx] / model.s_scale, delta=1.0)
            lt = F.huber_loss(out["t_norm"], t_gt[idx] / model.t_scale, delta=1.0)
            lf = F.binary_cross_entropy_with_logits(out["fail_logit"], fail_gt[idx])
            # Also include pairwise diff loss so A2 gets the exact same ranking supervision fairness!
            d_hat = out["J_hat"].unsqueeze(2) - out["J_hat"].unsqueeze(1)
            d_gt = J_gt[idx].unsqueeze(2) - J_gt[idx].unsqueeze(1)
            sig = d_gt.std().clamp_min(1.0)
            ld = F.huber_loss(d_hat / sig, d_gt / sig, delta=1.0)
            loss = ls + lt + lf + ld
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()
    model.eval()
    return model


def _kendall_tau(a: np.ndarray, b: np.ndarray) -> float:
    n = len(a)
    conc = disc = 0
    for i in range(n):
        for j in range(i + 1, n):
            s1 = np.sign(a[i] - a[j])
            s2 = np.sign(b[i] - b[j])
            if s1 * s2 > 0:
                conc += 1
            elif s1 * s2 < 0:
                disc += 1
    denom = conc + disc
    return float((conc - disc) / denom) if denom > 0 else 0.0


def _spearman_rho(a: np.ndarray, b: np.ndarray) -> float:
    ra = np.argsort(np.argsort(a)).astype(np.float64)
    rb = np.argsort(np.argsort(b)).astype(np.float64)
    ra -= ra.mean(); rb -= rb.mean()
    d = np.linalg.norm(ra) * np.linalg.norm(rb)
    return float(np.dot(ra, rb) / d) if d > 1e-12 else 0.0


def _ranking_metrics(J_pred: np.ndarray, J_true: np.ndarray) -> dict:
    """Compute full ranking & decision metrics over [N_origins, M] arrays (index 0 = zero anchor)."""
    N, M = J_true.shape
    rhos, taus, top1, top3, reg, rel_reg, f0, pred_g, true_g = [], [], [], [], [], [], [], [], []
    for i in range(N):
        jp, jt = J_pred[i], J_true[i]
        rhos.append(_spearman_rho(jp, jt))
        taus.append(_kendall_tau(jp, jt))
        sel = int(np.argmin(jp))
        best = int(np.argmin(jt))
        top1.append(1.0 if sel == best else 0.0)
        t3_set = set(np.argsort(jt)[:3].tolist())
        top3.append(1.0 if sel in t3_set else 0.0)
        r = float(jt[sel] - jt[best])
        reg.append(r)
        denom = max(float(np.median(jt) - jt[best]), 1.0)
        rel_reg.append(r / denom)
        # Zero-anchor guard acceptance check
        if jp[sel] < jp[0]:
            f0.append(1.0 if jt[sel] > jt[0] else 0.0)
            pred_g.append(float(jp[0] - jp[sel]))
            true_g.append(float(jt[0] - jt[sel]))
        else:
            f0.append(0.0)
            pred_g.append(0.0)
            true_g.append(0.0)
    return {
        "spearman_rho": round(float(np.mean(rhos)), 4),
        "kendall_tau": round(float(np.mean(taus)), 4),
        "top1_acc_pct": round(100.0 * float(np.mean(top1)), 2),
        "top3_recall_pct": round(100.0 * float(np.mean(top3)), 2),
        "sel_regret": round(float(np.mean(reg)), 3),
        "rel_sel_regret": round(float(np.mean(rel_reg)), 4),
        "false_0anc_pct": round(100.0 * float(np.mean(f0)), 2),
        "mean_pred_gain": round(float(np.mean(pred_g)), 3),
        "mean_true_gain": round(float(np.mean(true_g)), 3),
        "n_origins": N,
    }


def run_experiment_a() -> None:
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    cfg = load_slung_config(CFG_PATH)
    f330_dir = REPO / "runs/f330_full"
    symval_ckpt = f330_dir / "ckpts/rel_tilt_seed11.pt"
    ds_path = f330_dir / "dataset_f330_8regime.pt"

    seeds = [11, 22, 33, 44, 55]
    print(f"[Exp A] Loading 5-seed SymVal critics and dataset ({ds_path})...", flush=True)
    symval_nets = {sd: _load_critic(f330_dir / f"ckpts/rel_tilt_seed{sd}.pt", device) for sd in seeds}
    ds = torch.load(ds_path, map_location="cpu", weights_only=False)

    # Train or load 5-seed A2 Learned-Dynamics Rollout Critics on EXACT SAME F330 dataset
    a2_nets = {}
    for sd in seeds:
        a2_ckpt = OUT_DIR / f"learned_dyn_rollout_seed{sd}.pt"
        if a2_ckpt.exists():
            m = LearnedDynamicsRolloutCritic(history_len=int(cfg["history_len"])).to(device)
            m.load_state_dict(torch.load(a2_ckpt, map_location=device, weights_only=False))
            m.eval()
            a2_nets[sd] = m
        else:
            print(f"[Exp A] Training A2 Learned-Dynamics Rollout Critic seed={sd} (300 ep, same 6,560-origin dataset)...", flush=True)
            m = train_learned_dynamics_rollout(ds, cfg, device, seed=sd, epochs=300)
            torch.save(m.state_dict(), a2_ckpt)
            a2_nets[sd] = m
    symval_net = symval_nets[11]
    a2_net = a2_nets[11]

    # ── PART A.1: Paired Candidate-Pool Ranking on 160 Held-Out OOD Origins ──
    print("\n=== PART A.1: Paired Ranking on Identical OOD Snapshots (3 Agile Tasks, 160 Origins) ===", flush=True)
    tasks = ["whip_4m_1.6s", "whip_uturn_180deg", "whip_hairpin_135"]
    M_pool = 32
    H = int(cfg["knots"]["horizon"])
    knot_idx = torch.tensor(cfg["knots"]["indices"], dtype=torch.long, device=device)
    decoder = KnotDecoder(cfg, device)
    mppi_sampler = MinimalResidualMPPI(cfg, decoder, device=device)

    all_preds = {k: [] for k in ("A1_nominal_rk2", "A2_learned_dyn", "A3_adaptive_rk2", "A4_oracle_rk2", "A5_symval")}
    all_true = []
    meta_mismatch = []  # (task, |m_p - m_p0|, wind_speed, tau_m)

    for t_idx, tm in enumerate(tasks):
        c_ev, tm_ev, y120 = _eval_cfg_for_task(cfg, tm)
        # Collect ~54 OOD origins per task (total ~162) from 32 parallel envs at 2 agile phase steps
        B_orig = 32
        env = _make_f330_env(c_ev, B_orig, device, "ood_all", tm_ev, seed=900 + t_idx)
        env_br = _make_f330_env(c_ev, M_pool, device, "ood_all", tm_ev, seed=950 + t_idx)

        obs = env.reset()
        fb = NominalLQRFlatnessController(B_orig, c_ev, device)
        trk = ObsV2Tracker(B_orig, float(c_ev["dt"]), device)
        hbuf = HistoryBuffer(B_orig, int(c_ev["history_len"]), 34, device)
        fb.reset(); trk.reset(); hbuf.reset()
        s0 = env.get_noisy_state_dict()
        o0 = trk.compute(s0, *slung_reference(0.0, tm_ev, c_ev, B_orig, device), torch.zeros((B_orig, 3), device=device))
        hbuf.push(o0)

        snap_steps = [45, 95]  # Agile acceleration + braking reversal phases
        gen = torch.Generator(device=device).manual_seed(1234 + t_idx)

        for step in range(max(snap_steps) + 1):
            t_now = step * float(c_ev["dt"])
            sn = env.get_noisy_state_dict()
            pr, vr, ar = slung_reference(t_now, tm_ev, c_ev, B_orig, device)
            a_fb = fb.compute(sn, pr, vr, ar)

            if step in snap_steps:
                full_st = env.get_full_state()
                h_cur, pm_cur = hbuf.get()  # [B_orig, 32, 34]
                # Build knot reference preview [B_orig, K, 9] and full horizon ref [B_orig, H, 9]
                rp_k = torch.stack([torch.cat(slung_reference(t_now + (int(ki) + 1) * float(c_ev["dt"]), tm_ev, c_ev, B_orig, device), dim=-1) for ki in knot_idx], dim=1)
                rp_h = torch.stack([torch.cat(slung_reference(t_now + (k + 1) * float(c_ev["dt"]), tm_ev, c_ev, B_orig, device), dim=-1) for k in range(H)], dim=1)

                # Sample shared 32-candidate pool per origin (index 0 = exact zero anchor)
                dk = mppi_sampler._sample_antithetic(B_orig, M_pool, None, 1.0, mppi_sampler.noise_clip, gen)
                dU = torch.einsum("hk,bnkc->bnhc", decoder.W_interp, dk)  # [B_orig, M_pool, H, 3]
                c_u = compute_action_cost(dU, torch.zeros((B_orig, M_pool, 3), device=device), c_ev)
                fut = build_residual_future_tokens(dk, rp_k, sn["drone_pos"], knot_idx, float(c_ev["dt"]), drone_R=sn["drone_R"])

                # Score with A1 (Nominal RK2)
                m_nom = torch.full((B_orig,), float(c_ev["nominal_payload_mass"]), device=device)
                eta_nom = torch.ones((B_orig,), device=device)
                w_nom = torch.zeros((B_orig, 3), device=device)
                tau_nom = torch.full((B_orig,), 0.018, device=device)
                j_a1 = rk2_physics_rollout_score(sn, dU, rp_h, c_ev, fb.gains, fb.e_i, fb.a_hat, m_nom, eta_nom, w_nom, tau_nom)

                # Score with A3 (Adaptive RK2 using online filtered accel residual from H_t!)
                _, r_y2w = extract_yaw_rot(sn["drone_R"])
                r_a_yaw = h_cur[:, -1, 31:34]
                r_a_w = torch.einsum("bij,bj->bi", r_y2w, r_a_yaw).clamp(-4.0, 4.0)
                j_a3 = rk2_physics_rollout_score(sn, dU, rp_h, c_ev, fb.gains, fb.e_i, fb.a_hat, m_nom, eta_nom, w_nom, tau_nom, disturb_acc_est=r_a_w)

                # Score with A4 (Oracle RK2 with privileged true m_p, eta, wind, tau_m)
                j_a4 = rk2_physics_rollout_score(sn, dU, rp_h, c_ev, fb.gains, fb.e_i, fb.a_hat, env.payload_mass, env.thrust_eff, env.wind_mean + env.wind_gust, env.motor_tau)

                # Score with A2 (Learned-Dynamics Rollout)
                z0_a2, ctx_a2 = a2_net.encode_ctx(h_cur, pm_cur)
                j_a2 = a2_net.rollout_score(z0_a2, ctx_a2, fut, c_u, c_ev)["J_hat"]

                # Score with A5 (SymVal)
                kv_sv, vm_sv = symval_net.encode_history(h_cur, pm_cur)
                j_a5 = symval_net.score_from_cache(kv_sv, vm_sv, fut, c_u, c_ev)["J_hat"]

                # Ground-truth closed-loop Genesis branch rollout for each of the first 27 origins (27*2*3 = 162 origins!)
                n_take = 27
                for bi in range(n_take):
                    # Broadcast origin bi full state to all M_pool=32 branch envs
                    st_bi = {k: v[bi : bi + 1].expand(M_pool, *v.shape[1:]).clone() for k, v in full_st.items()}
                    env_br.set_full_state(st_bi)
                    fb_br = NominalLQRFlatnessController(M_pool, c_ev, device)
                    fb_br.reset()
                    fb_br.e_i.copy_(fb.e_i[bi : bi + 1].expand(M_pool, 3))
                    fb_br.a_hat.copy_(fb.a_hat[bi : bi + 1].expand(M_pool, 3))

                    s_acc = torch.zeros((M_pool, 4), device=device)
                    failed_br = torch.zeros(M_pool, dtype=torch.bool, device=device)
                    g_pow = 1.0
                    qs = torch.tensor(c_ev["cost"]["q_stage"], device=device)
                    pt = torch.tensor(c_ev["cost"]["p_terminal"], device=device)
                    fsf = torch.tensor(c_ev["cost"]["fail_step_floor"], device=device)
                    ftf = torch.tensor(c_ev["cost"]["fail_terminal_floor"], device=device)
                    dU_bi = dU[bi]  # [M_pool, H, 3]

                    for kh in range(H):
                        tk = t_now + kh * float(c_ev["dt"])
                        s_br = env_br.get_noisy_state_dict()
                        pr_k, vr_k, ar_k = slung_reference(tk, tm_ev, c_ev, M_pool, device)
                        afb_k = fb_br.compute(s_br, pr_k, vr_k, ar_k)
                        _, ry2w_k = extract_yaw_rot(s_br["drone_R"])
                        a_tot = afb_k + torch.einsum("bij,bj->bi", ry2w_k, dU_bi[:, kh, :])
                        _, done_k, info_k = env_br.step(a_tot)
                        s_gt_k = env_br.get_state_dict()
                        pr_n, vr_n, _ = slung_reference(tk + float(c_ev["dt"]), tm_ev, c_ev, M_pool, device)
                        failed_br = failed_br | (done_k & (~info_k["success"]))
                        cv = compute_step_cost(s_gt_k, pr_n, vr_n, c_ev)
                        s_acc = s_acc + (g_pow * float(c_ev["dt"])) * torch.where(failed_br[:, None], fsf[None, :], cv)
                        g_pow *= float(c_ev["cost"]["gamma"])

                    s_end = env_br.get_state_dict()
                    pr_e, vr_e, _ = slung_reference(t_now + H * float(c_ev["dt"]), tm_ev, c_ev, M_pool, device)
                    tv = compute_terminal_cost(s_end, pr_e, vr_e, c_ev)
                    tv = torch.where(failed_br[:, None], ftf[None, :], tv)
                    j_true_bi = (s_acc * qs).sum(dim=-1) + float(c_ev["cost"]["lambda_terminal"]) * (tv * pt).sum(dim=-1) + float(c_ev["cost"]["w_fail"]) * failed_br.float() + c_u[bi]

                    all_true.append(j_true_bi.detach().cpu().numpy())
                    all_preds["A1_nominal_rk2"].append(j_a1[bi].detach().cpu().numpy())
                    all_preds["A2_learned_dyn"].append(j_a2[bi].detach().cpu().numpy())
                    all_preds["A3_adaptive_rk2"].append(j_a3[bi].detach().cpu().numpy())
                    all_preds["A4_oracle_rk2"].append(j_a4[bi].detach().cpu().numpy())
                    all_preds["A5_symval"].append(j_a5[bi].detach().cpu().numpy())
                    meta_mismatch.append({
                        "task": tm,
                        "step": step,
                        "m_p": float(env.payload_mass[bi].item()),
                        "mass_err": abs(float(env.payload_mass[bi].item()) - float(c_ev["nominal_payload_mass"])),
                        "wind": float(env.wind_mean[bi, :2].norm().item()),
                        "tau_m": float(env.motor_tau[bi].item()),
                    })

            # Step origin collector forward under LQR-Flat
            env.step(a_fb)
            sn_next = env.get_noisy_state_dict()
            o_next = trk.compute(sn_next, *slung_reference(t_now + float(c_ev["dt"]), tm_ev, c_ev, B_orig, device), a_fb)
            hbuf.push(o_next)

    J_true_arr = np.stack(all_true, axis=0)
    ranking_summary = {}
    for name, plist in all_preds.items():
        jp = np.stack(plist, axis=0)
        ranking_summary[name] = _ranking_metrics(jp, J_true_arr)
        print(f"  [A.1] {name:16s}: rho={ranking_summary[name]['spearman_rho']:.3f}  tau={ranking_summary[name]['kendall_tau']:.3f}  Top3={ranking_summary[name]['top3_recall_pct']:.1f}%  regret={ranking_summary[name]['sel_regret']:.2f}  0anc={ranking_summary[name]['false_0anc_pct']:.1f}%", flush=True)

    # Stratify ranking vs model mismatch (mass_err bins & wind bins)
    mass_errs = np.array([m["mass_err"] for m in meta_mismatch])
    winds = np.array([m["wind"] for m in meta_mismatch])
    mismatch_bins = {}
    for bname, mask in [
        ("low_mass_err", mass_errs <= 0.19),
        ("high_mass_err", mass_errs > 0.19),
        ("low_wind", winds <= 1.25),
        ("high_wind", winds > 1.25),
    ]:
        if mask.sum() >= 5:
            mismatch_bins[bname] = {
                name: _ranking_metrics(np.stack(plist, axis=0)[mask], J_true_arr[mask])
                for name, plist in all_preds.items()
            }

    # ── PART A.2: Real-Time Budget (<=20 ms) & Equal-Candidate Latency + Closed-Loop ──
    print("\n=== PART A.2: Synchronized GPU Timing (B=1, 50 warmups, 300 steps) & Closed-Loop ===", flush=True)
    # Build dummy B=1 state for exact synchronized GPU timing
    c_u_ev, tm_u_ev, _ = _eval_cfg_for_task(cfg, "whip_uturn_180deg")
    env_t = _make_f330_env(c_u_ev, 1, device, "ood_all", tm_u_ev, seed=777)
    env_t.reset()
    s1 = env_t.get_noisy_state_dict()
    fb1 = NominalLQRFlatnessController(1, c_u_ev, device); fb1.reset()
    h1 = torch.zeros((1, int(cfg["history_len"]), 34), device=device)
    pm1 = torch.zeros((1, int(cfg["history_len"])), dtype=torch.bool, device=device)
    rp_k1 = torch.zeros((1, len(knot_idx), 9), device=device)
    rp_h1 = torch.zeros((1, H, 9), device=device)
    m_n1 = torch.full((1,), float(cfg["nominal_payload_mass"]), device=device)
    eta1 = torch.ones((1,), device=device)
    w1 = torch.zeros((1, 3), device=device)
    tau1 = torch.full((1,), 0.018, device=device)
    gen1 = torch.Generator(device=device).manual_seed(0)

    def _bench_fn(fn, n_warm=50, n_run=300) -> dict:
        for _ in range(n_warm):
            fn()
        torch.cuda.synchronize()
        ts = []
        for _ in range(n_run):
            t0 = time.perf_counter()
            fn()
            torch.cuda.synchronize()
            ts.append((time.perf_counter() - t0) * 1000.0)
        arr = np.array(ts)
        return {
            "p50_ms": round(float(np.percentile(arr, 50)), 3),
            "p95_ms": round(float(np.percentile(arr, 95)), 3),
            "p99_ms": round(float(np.percentile(arr, 99)), 3),
            "miss_20ms_pct": round(100.0 * float(np.mean(arr > 20.0)), 2),
        }

    def _step_rk2(h_steps=64):
        def _sc(dkc, dUc):
            return rk2_physics_rollout_score(s1, dUc[:, :, :h_steps, :], rp_h1[:, :h_steps, :], c_u_ev, fb1.gains, fb1.e_i, fb1.a_hat, m_n1, eta1, w1, tau1)
        mppi_sampler.select(1, _sc, generator=gen1, use_zero_anchor=True)

    def _step_a2():
        z0, ctx = a2_net.encode_ctx(h1, pm1)
        def _sc(dkc, dUc):
            cu = compute_action_cost(dUc, torch.zeros((1, dkc.shape[1], 3), device=device), c_u_ev)
            ft = build_residual_future_tokens(dkc, rp_k1, s1["drone_pos"], knot_idx, float(c_u_ev["dt"]), drone_R=s1["drone_R"])
            return a2_net.rollout_score(z0, ctx, ft, cu, c_u_ev)["J_hat"]
        mppi_sampler.select(1, _sc, generator=gen1, use_zero_anchor=True)

    def _step_sv():
        kv, vm = symval_net.encode_history(h1, pm1)
        def _sc(dkc, dUc):
            cu = compute_action_cost(dUc, torch.zeros((1, dkc.shape[1], 3), device=device), c_u_ev)
            ft = build_residual_future_tokens(dkc, rp_k1, s1["drone_pos"], knot_idx, float(c_u_ev["dt"]), drone_R=s1["drone_R"])
            return symval_net.score_from_cache(kv, vm, ft, cu, c_u_ev)["J_hat"]
        mppi_sampler.select(1, _sc, generator=gen1, use_zero_anchor=True)

    timing = {
        "A1_nominal_rk2_H64": _bench_fn(lambda: _step_rk2(64)),
        "A1_nominal_rk2_RT_H24": _bench_fn(lambda: _step_rk2(24)),
        "A2_learned_dyn_H64": _bench_fn(_step_a2),
        "A5_symval_H64": _bench_fn(_step_sv),
    }
    for k, v in timing.items():
        print(f"  [Timing] {k:24s}: p50={v['p50_ms']:.2f}ms  p95={v['p95_ms']:.2f}ms  p99={v['p99_ms']:.2f}ms  miss={v['miss_20ms_pct']:.1f}%", flush=True)

    # Closed-loop comparison on 3 agile tasks across ALL 5 SEEDS (B=64 OOD envs/seed x 5 seeds = 320 eps/task)
    cl_results = {}
    for tm in tasks:
        c_ev, tm_ev, _ = _eval_cfg_for_task(cfg, tm)
        cl_results[tm] = {}
        for mode in ("A1_nominal_rk2", "A1_nominal_rk2_RT", "A2_learned_dyn", "A3_adaptive_rk2", "A4_oracle_rk2", "A5_symval"):
            per_seed_succ, per_seed_rmse, per_seed_ts = [], [], []
            for sd in seeds:
                B_cl = 64
                env_cl = _make_f330_env(c_ev, B_cl, device, "ood_all", tm_ev, seed=500 + sd)
                obs = env_cl.reset()
                fb_cl = NominalLQRFlatnessController(B_cl, c_ev, device); fb_cl.reset()
                trk_cl = ObsV2Tracker(B_cl, float(c_ev["dt"]), device); trk_cl.reset()
                hbuf_cl = HistoryBuffer(B_cl, int(c_ev["history_len"]), 34, device); hbuf_cl.reset()
                s0 = env_cl.get_noisy_state_dict()
                hbuf_cl.push(trk_cl.compute(s0, *slung_reference(0.0, tm_ev, c_ev, B_cl, device), torch.zeros((B_cl, 3), device=device)))
                gen_cl = torch.Generator(device=device).manual_seed(500 + sd)

                max_steps = int(c_ev["tasks"][tm_ev]["episode_steps"])
                rmse_sq = torch.zeros(B_cl, device=device)
                steps_alive = torch.zeros(B_cl, device=device)
                succ = torch.zeros(B_cl, dtype=torch.bool, device=device)
                done_all = torch.zeros(B_cl, dtype=torch.bool, device=device)
                settle_s = torch.full((B_cl,), float("nan"), device=device)

                m_nom_b = torch.full((B_cl,), float(c_ev["nominal_payload_mass"]), device=device)
                eta_nom_b = torch.ones((B_cl,), device=device)
                w_nom_b = torch.zeros((B_cl, 3), device=device)
                tau_nom_b = torch.full((B_cl,), 0.018, device=device)
                sv_sd = symval_nets[sd]
                a2_sd = a2_nets[sd]

                for st in range(max_steps):
                    t_now = st * float(c_ev["dt"])
                    sn = env_cl.get_noisy_state_dict()
                    pr, vr, ar = slung_reference(t_now, tm_ev, c_ev, B_cl, device)
                    a_fb = fb_cl.compute(sn, pr, vr, ar)
                    h_c, pm_c = hbuf_cl.get()

                    if mode == "A5_symval":
                        rp_k = torch.stack([torch.cat(slung_reference(t_now + (int(ki) + 1) * float(c_ev["dt"]), tm_ev, c_ev, B_cl, device), dim=-1) for ki in knot_idx], dim=1)
                        kv, vm = sv_sd.encode_history(h_c, pm_c)
                        def _sc(dkc, dUc):
                            cu = compute_action_cost(dUc, torch.zeros((B_cl, dkc.shape[1], 3), device=device), c_ev)
                            ft = build_residual_future_tokens(dkc, rp_k, sn["drone_pos"], knot_idx, float(c_ev["dt"]), drone_R=sn["drone_R"])
                            return sv_sd.score_from_cache(kv, vm, ft, cu, c_ev)["J_hat"]
                        da_y, _ = mppi_sampler.select(B_cl, _sc, generator=gen_cl, use_zero_anchor=True)
                    elif mode == "A2_learned_dyn":
                        rp_k = torch.stack([torch.cat(slung_reference(t_now + (int(ki) + 1) * float(c_ev["dt"]), tm_ev, c_ev, B_cl, device), dim=-1) for ki in knot_idx], dim=1)
                        z0, ctx = a2_sd.encode_ctx(h_c, pm_c)
                        def _sc(dkc, dUc):
                            cu = compute_action_cost(dUc, torch.zeros((B_cl, dkc.shape[1], 3), device=device), c_ev)
                            ft = build_residual_future_tokens(dkc, rp_k, sn["drone_pos"], knot_idx, float(c_ev["dt"]), drone_R=sn["drone_R"])
                            return a2_sd.rollout_score(z0, ctx, ft, cu, c_ev)["J_hat"]
                        da_y, _ = mppi_sampler.select(B_cl, _sc, generator=gen_cl, use_zero_anchor=True)
                    else:
                        h_use = 24 if mode == "A1_nominal_rk2_RT" else H
                        rp_h = torch.stack([torch.cat(slung_reference(t_now + (k + 1) * float(c_ev["dt"]), tm_ev, c_ev, B_cl, device), dim=-1) for k in range(h_use)], dim=1)
                        if mode in ("A1_nominal_rk2", "A1_nominal_rk2_RT"):
                            def _sc(dkc, dUc):
                                return rk2_physics_rollout_score(sn, dUc[:, :, :h_use, :], rp_h, c_ev, fb_cl.gains, fb_cl.e_i, fb_cl.a_hat, m_nom_b, eta_nom_b, w_nom_b, tau_nom_b)
                        elif mode == "A3_adaptive_rk2":
                            _, ry2w = extract_yaw_rot(sn["drone_R"])
                            ra_w = torch.einsum("bij,bj->bi", ry2w, h_c[:, -1, 31:34]).clamp(-4.0, 4.0)
                            def _sc(dkc, dUc):
                                return rk2_physics_rollout_score(sn, dUc[:, :, :h_use, :], rp_h, c_ev, fb_cl.gains, fb_cl.e_i, fb_cl.a_hat, m_nom_b, eta_nom_b, w_nom_b, tau_nom_b, disturb_acc_est=ra_w)
                        else:  # A4_oracle_rk2
                            def _sc(dkc, dUc):
                                return rk2_physics_rollout_score(sn, dUc[:, :, :h_use, :], rp_h, c_ev, fb_cl.gains, fb_cl.e_i, fb_cl.a_hat, env_cl.payload_mass, env_cl.thrust_eff, env_cl.wind_mean + env_cl.wind_gust, env_cl.motor_tau)
                        da_y, _ = mppi_sampler.select(B_cl, _sc, generator=gen_cl, use_zero_anchor=True)

                    _, ry2w = extract_yaw_rot(sn["drone_R"])
                    a_tot = a_fb + torch.einsum("bij,bj->bi", ry2w, da_y)
                    _, done_s, info_s = env_cl.step(a_tot)
                    s_gt = env_cl.get_state_dict()
                    pr_n, vr_n, _ = slung_reference(t_now + float(c_ev["dt"]), tm_ev, c_ev, B_cl, device)
                    alive = ~done_all
                    rmse_sq += torch.where(alive, ((s_gt["payload_pos"] - pr_n) ** 2).sum(dim=-1), torch.zeros_like(rmse_sq))
                    steps_alive += alive.float()
                    newly_succ = alive & info_s["success"]
                    settle_s = torch.where(newly_succ & torch.isnan(settle_s), torch.full_like(settle_s, t_now), settle_s)
                    succ = succ | newly_succ
                    done_all = done_all | done_s

                    sn_n = env_cl.get_noisy_state_dict()
                    hbuf_cl.push(trk_cl.compute(sn_n, *slung_reference(t_now + float(c_ev["dt"]), tm_ev, c_ev, B_cl, device), a_tot))
                    if done_all.all():
                        break

                per_seed_succ.append(100.0 * float(succ.float().mean().item()))
                per_seed_rmse.append(float((rmse_sq / steps_alive.clamp_min(1.0)).sqrt().mean().item()))
                ts_valid = settle_s[~torch.isnan(settle_s)]
                if len(ts_valid):
                    per_seed_ts.append(float(ts_valid.mean().item()))

            cl_results[tm][mode] = {
                "succ_mean": round(float(np.mean(per_seed_succ)), 2),
                "succ_std": round(float(np.std(per_seed_succ)), 2),
                "rmse_mean": round(float(np.mean(per_seed_rmse)), 4),
                "rmse_std": round(float(np.std(per_seed_rmse)), 4),
                "settle_s_cond": round(float(np.mean(per_seed_ts)), 3) if per_seed_ts else None,
            }
            print(f"  [A.2 5s {tm:17s}] {mode:18s}: succ={cl_results[tm][mode]['succ_mean']:5.1f}±{cl_results[tm][mode]['succ_std']:.1f}%  RMSE={cl_results[tm][mode]['rmse_mean']:.3f}m", flush=True)

    out = {
        "protocol": "Experiment A (P0): Rollout MPC vs SymVal on hardened F330 (0.85kg, L0=0.60m)",
        "ranking_overall": ranking_summary,
        "ranking_by_mismatch": mismatch_bins,
        "timing_gpu_B1": timing,
        "closed_loop_3task": cl_results,
    }
    out_file = OUT_DIR / "exp_a_results.json"
    out_file.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\n[DONE] Saved {out_file}", flush=True)


if __name__ == "__main__":
    run_experiment_a()
