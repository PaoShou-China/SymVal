#!/usr/bin/env python3
"""Master End-to-End 5-Seed x 300-Epoch Paper Suite for DJI F330 (0.85 kg, L0 = 0.60 m, h = 4 cm).

Resumable across all 6 phases; saves checkpoints to `runs/f330_full/ckpts/` and all real logged
results for EVERY table (Tables I-IV) and EVERY figure (Figs. 1, 3, 4, 5, 6, 7) to
`runs/f330_full/f330_master_results.json` (plus separate trace JSONs for plotting/rendering).

Phases:
  Phase 1: 8-Regime realistic data collection (Round 0 + DAgger Round 1) + 5-seed x 300-ep training:
           unif_seed{11..55}, rel_tilt_seed{11..55}, hist_tf_seed{11..55},
           scalar_seed{11..55}, decomp_seed{11..55}, nod4_seed{11..55}, residual_dr_ppo_seed11.
  Phase 2: Table II — 10-task realistic Genesis benchmark (5 seeds x 320 eps = 1,600 eps/task).
  Phase 3: Table III — Unified 5-seed SOTA & planner comparison (L1-LQR, Hist-TF, MPPI, Hybrid, CEM)
           + L1-RK2 rollout MPPI latency.
  Phase 4: Table IV (5-seed controlled 300-ep + D4 ranking & closed-loop) + Section V-D mechanisms
           (5-seed L_H in {1,4,16,32}, 5-seed w/o D4, 5-seed slack/snap, 5-seed linear probes).
  Phase 5: Figure data — Fig. 1 teaser 3D trace, Fig. 3 320-ep IQR distribution, Fig. 4 3.0 m/s
           step gust + 6x6 mass-wind flight envelope, Fig. 5 32-origin scatter + 5-seed search ablation.
  Phase 6: Fig. 6 5-seed zero-retraining Froude scaling (L in {0.30..1.50} m) + Fig. 7 runtime profiling.
"""
from __future__ import annotations

import copy
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import spearmanr

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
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
from mbrl.scenarios import (
    ALL_REGIMES,
    make_canonical_eval_cfg,
    make_randomized_regime_cfg,
    randomize_initial_slung_state,
)
from mbrl.seq_value import HistoryBuffer
from mbrl.slung_control import (
    KnotDecoder,
    compute_action_cost,
    compute_branch_labels,
    compute_step_components,
)
from slung_pipeline import evaluate_controller

CFG_PATH = REPO / "configs/airframes/dji_f330_06m.json"
OUT_DIR = REPO / "runs/f330_full"
CKPT_DIR = OUT_DIR / "ckpts"
OUT_DIR.mkdir(parents=True, exist_ok=True)
CKPT_DIR.mkdir(parents=True, exist_ok=True)
MASTER_JSON = OUT_DIR / "f330_master_results.json"
SEEDS = [11, 22, 33, 44, 55]

TEN_TASKS = [
    "straight_ood",
    "turn_ood",
    "reverse_negX_3.5m",
    "diag_4.95m",
    "yaw_120deg",
    "whip_4m_1.6s",
    "whip_uturn_180deg",
    "whip_climb_3d",
    "whip_dive_3d",
    "whip_hairpin_135",
]
FIVE_TASKS = ["straight_ood", "turn_ood", "whip_4m_1.6s", "whip_uturn_180deg", "whip_climb_3d"]
D4_TASKS = ["reverse_negX_3.5m", "diag_4.95m", "yaw_120deg", "whip_hairpin_135"]


def _load_master() -> dict:
    if MASTER_JSON.exists():
        return json.loads(MASTER_JSON.read_text(encoding="utf-8"))
    return {"config": str(CFG_PATH), "started_at": time.strftime("%Y-%m-%d %H:%M:%S")}


def _save_master(d: dict) -> None:
    MASTER_JSON.write_text(json.dumps(d, indent=2), encoding="utf-8")
    print(f"[saved] {MASTER_JSON}", flush=True)


def _eval_cfg_for_task(cfg: dict, tm: str):
    if tm == "yaw_120deg":
        c_ev, tm_ev = make_canonical_eval_cfg(cfg, "straight_ood")
        return c_ev, tm_ev, True
    c_ev, tm_ev = make_canonical_eval_cfg(cfg, tm)
    return c_ev, tm_ev, False


def _make_f330_env(
    cfg: dict,
    num_envs: int,
    device: torch.device,
    mass_split: str,
    task_mode: str,
    seed: int,
    yaw120: bool = False,
    wide_train: bool = False,
    enable_gust: bool = True,
    enable_noise: bool = True,
    drag_quad_p_override: Optional[float] = None,
) -> RealisticSlungEnv:
    af = cfg["airframe"]
    if wide_train:
        tau_rng = (0.012, 0.028)
        eff_rng = (0.85, 1.08)
        wmax, gstd = 3.5, 0.6
        dp_rng = (0.001, 0.030)
        qd_scale_rng = (0.75, 1.25)
        mot_asym_rng = (0.95, 1.05)
        hook_rng = (0.02, 0.07)
        drop_p = 0.03
    else:
        tau_rng = tuple(af["motor_tau_range_s"])
        eff_rng = tuple(af["thrust_eff_range"])
        wmax, gstd = 2.5, 0.4
        dp_rng = (drag_quad_p_override, drag_quad_p_override) if drag_quad_p_override is not None else None
        qd_scale_rng = (1.0, 1.0)
        mot_asym_rng = (1.0, 1.0)
        hook_rng = None
        drop_p = 0.0
    env = RealisticSlungEnv(
        cfg,
        num_envs=num_envs,
        device=str(device),
        mass_split=mass_split,
        task_mode=task_mode,
        seed=seed,
        hook_offset_m=float(af["hook_offset_m"]),
        action_delay_steps=int(af["action_delay_steps"]),
        motor_tau_range=tau_rng,
        thrust_eff_range=eff_rng,
        wind_speed_max=wmax,
        gust_std=gstd,
        enable_gust_noise=enable_gust,
        enable_obs_noise=enable_noise,
        cable_damping_override=12.0,
        motor_asym_range=mot_asym_rng,
        cable_dropout_prob=drop_p,
        drag_quad_p_range=dp_rng,
        drag_quad_p_log_uniform=True,
        quad_drag_scale_range=qd_scale_rng,
        hook_offset_range=hook_rng,
    )
    if yaw120:
        attach_fixed_yaw(env, math.radians(120.0))
    return env


# ── Models & Baselines ────────────────────────────────────────────────────────
class L1AdaptiveEstimator:
    def __init__(self, B: int, dt: float, device: torch.device, alpha_s: float = 10.0, omega_c: float = 12.0, clip: float = 3.5):
        self.dt, self.alpha_s, self.clip = float(dt), float(alpha_s), float(clip)
        self.lpf_a = 1.0 - math.exp(-float(omega_c) * self.dt)
        self.phi_inv = -self.alpha_s / (math.exp(self.alpha_s * self.dt) - 1.0)
        self.v_hat = torch.zeros((B, 3), device=device)
        self.sig_hat = torch.zeros((B, 3), device=device)
        self.sig_f = torch.zeros((B, 3), device=device)
        self.a_prev = torch.zeros((B, 3), device=device)
        self.inited = False

    def reset(self):
        self.v_hat.zero_(); self.sig_hat.zero_(); self.sig_f.zero_(); self.a_prev.zero_(); self.inited = False

    @torch.no_grad()
    def update(self, v_obs: torch.Tensor, a_cmd_prev: torch.Tensor) -> torch.Tensor:
        if not self.inited:
            self.v_hat.copy_(v_obs); self.a_prev.copy_(a_cmd_prev); self.inited = True
            return self.sig_f
        ea = math.exp(-self.alpha_s * self.dt)
        k_i = (1.0 - ea) / self.alpha_s
        v_pred = ea * self.v_hat + (1.0 - ea) * v_obs + k_i * (self.a_prev + self.sig_hat)
        self.sig_hat = (self.phi_inv * (v_pred - v_obs)).clamp(-self.clip, self.clip)
        self.sig_f = self.sig_f + self.lpf_a * (self.sig_hat - self.sig_f)
        self.v_hat.copy_(v_pred)
        self.a_prev.copy_(a_cmd_prev)
        return self.sig_f


class HistTFActor(nn.Module):
    def __init__(self, hist_dim: int = 34, d_model: int = 128, nhead: int = 4, K: int = 6):
        super().__init__()
        self.hist_proj = nn.Linear(hist_dim, d_model)
        self.pos_h = nn.Parameter(torch.randn(1, 32, d_model) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=256, dropout=0.05, batch_first=True, norm_first=True
        )
        self.enc = nn.TransformerEncoder(enc_layer, num_layers=2)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Sequential(nn.Linear(d_model + K * 9, 128), nn.SiLU(), nn.Linear(128, K * 3))
        self.register_buffer("h_mean", torch.zeros(hist_dim))
        self.register_buffer("h_std", torch.ones(hist_dim))
        self.K = K

    def forward(self, hist: torch.Tensor, pm: torch.Tensor, rp_yaw: torch.Tensor) -> torch.Tensor:
        hn = (hist - self.h_mean) / self.h_std.clamp_min(1e-4)
        x = self.hist_proj(hn) + self.pos_h[:, : hist.shape[1], :]
        z = self.norm(self.enc(x, src_key_padding_mask=pm))
        valid = (~pm).float().unsqueeze(-1)
        h_pool = (z * valid).sum(dim=1) / valid.sum(dim=1).clamp_min(1.0)
        feat = torch.cat((h_pool, rp_yaw.reshape(hist.shape[0], -1)), dim=-1)
        return self.head(feat).reshape(hist.shape[0], self.K, 3).clamp(-2.5, 2.5)


class ResidualDRPPO(nn.Module):
    def __init__(self, in_dim: int = 34 * 4):
        super().__init__()
        self.pi = nn.Sequential(
            nn.Linear(in_dim, 256), nn.LayerNorm(256), nn.SiLU(),
            nn.Linear(256, 256), nn.LayerNorm(256), nn.SiLU(),
            nn.Linear(256, 3),
        )
        self.vf = nn.Sequential(
            nn.Linear(in_dim, 256), nn.LayerNorm(256), nn.SiLU(),
            nn.Linear(256, 256), nn.LayerNorm(256), nn.SiLU(),
            nn.Linear(256, 1),
        )
        self.log_std = nn.Parameter(torch.tensor([-0.8, -0.8, -1.0]))

    def forward(self, x: torch.Tensor):
        return self.pi(x), self.vf(x).squeeze(-1)


def _load_critic(path: Path, device: torch.device) -> CrossAttnSequenceValueNet:
    ck = torch.load(path, map_location=device, weights_only=False)
    m = CrossAttnSequenceValueNet(34, 16, 32, 6).to(device).eval()
    m.load_state_dict(ck.get("state_dict", ck.get("model", ck)) if isinstance(ck, dict) else ck)
    return m


# ── Phase 1: Collect & Train ─────────────────────────────────────────────────
@torch.no_grad()
def collect_f330_8regime(cfg: dict, device: torch.device, round_seed: int, ep_start: int = 0, dagger_model=None) -> Tuple[dict, int]:
    t0 = time.perf_counter()
    py_rng = random.Random(round_seed)
    gen = torch.Generator(device=device).manual_seed(round_seed + 12345)
    decoder = KnotDecoder(cfg, device)
    K, H, L, dt = decoder.num_knots, decoder.horizon, int(cfg["history_len"]), float(cfg["dt"])
    knot_idx = decoder.knot_indices
    M, src_envs, branch_batch = 32, 32, 32

    idx_t = knot_idx.float() * dt
    cov = torch.exp(-(idx_t[:, None] - idx_t[None, :]).abs() / float(cfg["mppi"]["corr_tau_s"])) + 1e-4 * torch.eye(K, device=device)
    L_time = torch.linalg.cholesky(cov)
    mppi_d = (
        MinimalResidualMPPI(cfg, decoder, device, noise_std=(1.3, 1.3, 0.9), noise_clip=3.0, temperature=0.50, num_samples=64)
        if dagger_model is not None else None
    )

    all_h, all_pm, all_r, all_dp, all_dR, all_dk = [], [], [], [], [], []
    all_s, all_t, all_f, all_cu, all_J, all_ep = [], [], [], [], [], []
    ep_c = ep_start

    for idx_r, reg in enumerate(ALL_REGIMES):
        c_r, tm = make_randomized_regime_cfg(cfg, reg, py_rng)
        yaw_w = py_rng.uniform(-math.pi, math.pi)
        env_src = _make_f330_env(c_r, src_envs, device, "train", tm, round_seed + idx_r * 37, wide_train=True, enable_gust=True, enable_noise=True)
        env_br = _make_f330_env(c_r, branch_batch * M, device, "train", tm, round_seed + idx_r * 37 + 7, wide_train=True, enable_gust=False, enable_noise=False)
        attach_fixed_yaw(env_src, yaw_w)
        attach_fixed_yaw(env_br, yaw_w)

        fb_src = NominalLQRFlatnessController(src_envs, c_r, device)
        fb_br = NominalLQRFlatnessController(branch_batch * M, c_r, device)
        tr_src = ObsV2Tracker(src_envs, dt, device, ema_beta=0.40, yaw_aligned=True)
        hb_src = HistoryBuffer(src_envs, L, 34, device)

        env_src.reset(init_pos_noise=0.15)
        randomize_initial_slung_state(env_src, reg, gen)
        fb_src.reset()
        sn0 = env_src.get_noisy_state_dict()
        hb_src.reset(); hb_src.push(tr_src.reset(sn0))

        ep_ids = torch.arange(ep_c, ep_c + src_envs, dtype=torch.long)
        ep_c += src_envs
        max_T = int(env_src.max_steps.max().item())
        origin_steps = set(range(8, max_T - H - 5, 20))
        pending = []
        exp_res = torch.zeros((src_envs, 3), device=device)

        for step in range(max_T - H):
            sn = env_src.get_noisy_state_dict()
            rp_c = env_src.get_ref_preview(knot_idx)
            if step in origin_steps:
                h_c, pm_c = hb_src.get()
                st_f = env_src.get_full_state()
                for ei in range(src_envs):
                    if not env_src.active[ei] or env_src.failed[ei] or step >= int(env_src.max_steps[ei].item()) - H:
                        continue
                    pending.append({
                        "st": {k: v[ei].clone() for k, v in st_f.items()},
                        "h": h_c[ei].clone(), "pm": pm_c[ei].clone(), "rp": rp_c[ei].clone(),
                        "dp": sn["drone_pos"][ei].clone(), "dR": sn["drone_R"][ei].clone(),
                        "ep": int(ep_ids[ei].item()),
                        "fb_st": (fb_src.e_i[ei].clone(), fb_src.a_hat[ei].clone(), fb_src.prev_a_ref[ei].clone(), fb_src.has_prev[ei].clone()),
                    })
            a_fb = fb_src.act(sn)
            if dagger_model is not None:
                h_c, pm_c = hb_src.get()
                kv, vm = dagger_model.encode_history(h_c, pm_c)
                dp_o, dR_o = sn["drone_pos"], sn["drone_R"]
                def _sc_d(dkc, dUc):
                    ft = build_residual_future_tokens(dkc, rp_c, dp_o, knot_idx, dt, drone_R=dR_o)
                    cu = compute_action_cost(dUc, torch.zeros((src_envs, dUc.shape[1], 3), device=device), c_r)
                    return dagger_model.score_from_cache(kv, vm, ft, cu, c_r)["J_hat"]
                da_y, _ = mppi_d.select(src_envs, _sc_d, generator=gen, use_zero_anchor=True)
                _, r_y2w = extract_yaw_rot(dR_o)
                a_step = a_fb + torch.einsum("bij,bj->bi", r_y2w, da_y) + 0.25 * torch.randn((src_envs, 3), device=device, generator=gen)
            else:
                exp_res = 0.85 * exp_res + 0.45 * torch.randn((src_envs, 3), device=device, generator=gen)
                a_step = a_fb + exp_res.clamp(-2.2, 2.2)
            _, _, info = env_src.step(a_step)
            hb_src.push(tr_src.step_obs(env_src.get_noisy_state_dict(), info["executed"]))

        for b0 in range(0, len(pending), branch_batch):
            chunk = pending[b0 : b0 + branch_batch]
            B_c = len(chunk)
            chunk_pad = chunk + [chunk[-1]] * (branch_batch - B_c)
            br_st = {}
            for k in chunk_pad[0]["st"].keys():
                s_st = torch.stack([c["st"][k] for c in chunk_pad], dim=0)
                br_st[k] = s_st.unsqueeze(1).expand(branch_batch, M, *s_st.shape[1:]).reshape(branch_batch * M, *s_st.shape[1:]).clone()
            env_br.set_full_state(br_st)
            fb_br.e_i.copy_(torch.stack([c["fb_st"][0] for c in chunk_pad], dim=0)[:, None, :].expand(branch_batch, M, 3).reshape(branch_batch * M, 3))
            fb_br.a_hat.copy_(torch.stack([c["fb_st"][1] for c in chunk_pad], dim=0)[:, None, :].expand(branch_batch, M, 3).reshape(branch_batch * M, 3))
            fb_br.prev_a_ref.copy_(torch.stack([c["fb_st"][2] for c in chunk_pad], dim=0)[:, None, :].expand(branch_batch, M, 3).reshape(branch_batch * M, 3))
            fb_br.has_prev.copy_(torch.stack([c["fb_st"][3] for c in chunk_pad], dim=0)[:, None].expand(branch_batch, M).reshape(branch_batch * M))

            eps = torch.randn((branch_batch, M, K, 3), device=device, generator=gen)
            corr = torch.einsum("kl,bmld->bmkd", L_time, eps)
            dk = torch.zeros((branch_batch, M, K, 3), device=device)
            dk[:, 1:16] = (corr[:, 1:16] * 0.55).clamp(-1.4, 1.4)
            dk[:, 16:24] = (corr[:, 16:24] * 1.40).clamp(-2.8, 2.8)
            dk[:, 24:32] = (corr[:, 24:32] * 2.40).clamp(-4.2, 4.2)
            dU_yaw = torch.einsum("hk,bmkc->bmhc", decoder.W_interp, dk)
            dR_pad = torch.stack([c["dR"] for c in chunk_pad], dim=0)
            _, r_y2w_pad = extract_yaw_rot(dR_pad)
            dU_flat = torch.einsum("bij,bmhj->bmhi", r_y2w_pad, dU_yaw).reshape(branch_batch * M, H, 3)

            sc_b = torch.zeros((branch_batch * M, H, 4), device=device)
            sf_b = torch.zeros((branch_batch * M, H), dtype=torch.bool, device=device)
            for h in range(H):
                a_fb = fb_br.act(env_br.get_state_dict())
                _, _, info = env_br.step(a_fb + dU_flat[:, h, :])
                s = info["state"]
                sc_b[:, h, :] = compute_step_components(s["payload_pos"], s["payload_vel"], s["swing_angle"], s["swing_vel"], s["p_ref"], s["v_ref"], c_r)
                sf_b[:, h] = info["failed"]

            sc_b = sc_b.reshape(branch_batch, M, H, 4)[:B_c]
            sf_b = sf_b.reshape(branch_batch, M, H)[:B_c]
            lab = compute_branch_labels(sc_b, sf_b, dU_yaw[:B_c], torch.zeros((B_c, M, 3), device=device), c_r)
            all_h.append(torch.stack([c["h"] for c in chunk], dim=0).cpu())
            all_pm.append(torch.stack([c["pm"] for c in chunk], dim=0).cpu())
            all_r.append(torch.stack([c["rp"] for c in chunk], dim=0).cpu())
            all_dp.append(torch.stack([c["dp"] for c in chunk], dim=0).cpu())
            all_dR.append(torch.stack([c["dR"] for c in chunk], dim=0).cpu())
            all_dk.append(dk[:B_c].cpu())
            all_s.append(lab["s"].cpu()); all_t.append(lab["t"].cpu()); all_f.append(lab["fail"].cpu())
            all_cu.append(lab["c_u"].cpu()); all_J.append(lab["J"].cpu())
            all_ep.append(torch.tensor([c["ep"] for c in chunk], dtype=torch.long))

        del env_src, env_br
        torch.cuda.empty_cache()

    hist = torch.cat(all_h); pm = torch.cat(all_pm); ref = torch.cat(all_r)
    dp = torch.cat(all_dp); dR = torch.cat(all_dR); dk = torch.cat(all_dk)
    fut = build_residual_future_tokens(dk, ref, dp, knot_idx.cpu(), dt, drone_R=dR)
    ds = {"hist": hist, "pm": pm, "fut": fut, "s": torch.cat(all_s), "t": torch.cat(all_t), "fail": torch.cat(all_f), "cu": torch.cat(all_cu), "J": torch.cat(all_J), "ep": torch.cat(all_ep)}
    print(f"[F330 Collect] origins={len(ds['hist'])} (branches={len(ds['hist'])*32}) | fail={ds['fail'].mean().item()*100:.2f}% | {time.perf_counter()-t0:.1f}s", flush=True)
    return ds, ep_c


def train_scalar_or_decomp_300ep(ds: dict, cfg: dict, device: torch.device, mode: str, seed: int, epochs: int = 300) -> CrossAttnSequenceValueNet:
    hist_g = ds["hist"].to(device); pm_g = ds["pm"].to(device); fut_g = ds["fut"].to(device)
    s_g = ds["s"].to(device); t_g = ds["t"].to(device); fail_g = ds["fail"].to(device)
    cu_g = ds["cu"].to(device); J_g = ds["J"].to(device); ep_g = ds["ep"].to(device)

    ue = torch.unique(ep_g)
    pe = ue[torch.randperm(len(ue), generator=torch.Generator().manual_seed(seed + 77)).to(device)]
    tr_e = set(pe[: int(0.85 * len(pe))].cpu().tolist())
    m_tr = torch.tensor([int(e) in tr_e for e in ep_g.cpu().tolist()], device=device, dtype=torch.bool)
    tr_idx = m_tr.nonzero(as_tuple=False).squeeze(-1)

    torch.manual_seed(seed)
    model = CrossAttnSequenceValueNet(34, 16, 32, 6).to(device)
    fit_scaler_d4(model.scaler, hist_g[tr_idx], pm_g[tr_idx], fut_g[tr_idx], s_g[tr_idx], t_g[tr_idx],
                  J_g[tr_idx] - cu_g[tr_idx], J_g[tr_idx], fail_g[tr_idx], use_d4=True)
    j_std = float(J_g[tr_idx].float().std().clamp_min(1.0).item())
    opt = torch.optim.AdamW(model.parameters(), lr=6e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
    gen = torch.Generator(device=device).manual_seed(seed + 999)
    bs = 128

    for _ in range(epochs):
        model.train()
        perm = tr_idx[torch.randperm(len(tr_idx), device=device, generator=gen)]
        for i in range(0, len(perm), bs):
            idx = perm[i : i + bs]
            h_b, pm_b, f_b = hist_g[idx], pm_g[idx], fut_g[idx]
            g_d4 = torch.randint(0, 8, (len(idx),), device=device, generator=gen)
            h_b, f_b = apply_d4(h_b, f_b, g_d4)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model(h_b, pm_b, f_b, cu_g[idx], cfg)
                if mode == "scalar":
                    loss = F.huber_loss((out["J_hat"] - J_g[idx]) / j_std, torch.zeros_like(J_g[idx]), delta=1.0)
                else:
                    ls = F.huber_loss(out["s_norm"], s_g[idx] / model.scaler.s_scale, delta=1.0)
                    lt = F.huber_loss(out["t_norm"], t_g[idx] / model.scaler.t_scale, delta=1.0)
                    lf = F.binary_cross_entropy_with_logits(out["fail_logit"], fail_g[idx])
                    loss = ls + lt + lf
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0); opt.step()
        sched.step()
    model.eval()
    return model


def train_hist_tf_actor_300ep(ds: dict, device: torch.device, seed: int, epochs: int = 300) -> HistTFActor:
    hist_g = ds["hist"].to(device); pm_g = ds["pm"].to(device); fut_g = ds["fut"].to(device)
    J_g = ds["J"].to(device); ep_g = ds["ep"].to(device)
    ue = torch.unique(ep_g)
    pe = ue[torch.randperm(len(ue), generator=torch.Generator().manual_seed(seed + 77)).to(device)]
    tr_e = set(pe[: int(0.85 * len(pe))].cpu().tolist())
    m_tr = torch.tensor([int(e) in tr_e for e in ep_g.cpu().tolist()], device=device, dtype=torch.bool)
    tr_idx = m_tr.nonzero(as_tuple=False).squeeze(-1)

    torch.manual_seed(seed)
    actor = HistTFActor(34, 128, 4, 6).to(device)
    vh = hist_g[tr_idx][~pm_g[tr_idx]]
    actor.h_mean.copy_(vh.mean(dim=0))
    actor.h_std.copy_(vh.std(dim=0).clamp_min(1e-3))

    best_m = J_g.argmin(dim=1)
    ar = torch.arange(len(J_g), device=device)
    dk_star = fut_g[ar, best_m, :, 0:3].clone()
    rp_y = fut_g[:, 0, :, 6:15].clone()

    opt = torch.optim.AdamW(actor.parameters(), lr=6e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
    gen = torch.Generator(device=device).manual_seed(seed + 555)
    for _ in range(epochs):
        actor.train()
        perm = tr_idx[torch.randperm(len(tr_idx), device=device, generator=gen)]
        for i in range(0, len(perm), 128):
            idx = perm[i : i + 128]
            hb = hist_g[idx]; pmb = pm_g[idx]
            fb_one = fut_g[idx, best_m[idx]].unsqueeze(1)
            g_d4 = torch.randint(0, 8, (len(idx),), device=device, generator=gen)
            hb, fb_one = apply_d4(hb, fb_one, g_d4)
            dk_t = fb_one[:, 0, :, 0:3]
            rp_t = fb_one[:, 0, :, 6:15]
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                pred = actor(hb, pmb, rp_t)
                loss = F.huber_loss(pred, dk_t, delta=0.5)
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(actor.parameters(), 2.0); opt.step()
        sched.step()
    actor.eval()
    return actor


def train_residual_dr_ppo_f330(cfg: dict, device: torch.device, seed: int = 11, num_iters: int = 130) -> ResidualDRPPO:
    torch.manual_seed(seed)
    N, T_roll = 1024, 64
    env = _make_f330_env(cfg, N, device, "train", "mixed", seed + 4000, wide_train=True, enable_gust=True, enable_noise=True)
    dt = float(cfg["dt"])
    fb = NominalLQRFlatnessController(N, cfg, device)
    tr = ObsV2Tracker(N, dt, device, ema_beta=0.40, yaw_aligned=True)
    hb4 = HistoryBuffer(N, 4, 34, device)
    net = ResidualDRPPO(34 * 4).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=3e-4)
    q_w = torch.tensor(cfg["cost"]["q_stage"], device=device)

    t0 = time.perf_counter()
    env.reset(init_pos_noise=0.05)
    fb.reset()
    s0 = env.get_noisy_state_dict()
    hb4.reset(); hb4.push(tr.reset(s0))

    for _ in range(num_iters):
        obs_b = torch.zeros((T_roll, N, 34 * 4), device=device)
        act_b = torch.zeros((T_roll, N, 3), device=device)
        logp_b = torch.zeros((T_roll, N), device=device)
        val_b = torch.zeros((T_roll, N), device=device)
        rew_b = torch.zeros((T_roll, N), device=device)
        done_b = torch.zeros((T_roll, N), device=device)

        with torch.no_grad():
            for t in range(T_roll):
                h4, _ = hb4.get()
                ov = h4.reshape(N, -1)
                obs_b[t] = ov
                mu, v = net(ov)
                std = net.log_std.exp().clamp(0.05, 1.2)
                dist = torch.distributions.Normal(mu, std)
                da_y = dist.sample()
                logp_b[t] = dist.log_prob(da_y).sum(dim=-1)
                act_b[t] = da_y; val_b[t] = v
                sn = env.get_noisy_state_dict()
                a_fb = fb.act(sn)
                _, r_y2w = extract_yaw_rot(sn["drone_R"])
                a_w = a_fb + torch.einsum("bij,bj->bi", r_y2w, da_y.clamp(-2.5, 2.5))
                _, done, info = env.step(a_w)
                s = info["state"]
                comp = compute_step_components(s["payload_pos"], s["payload_vel"], s["swing_angle"], s["swing_vel"], s["p_ref"], s["v_ref"], cfg)
                rew = -(comp * q_w).sum(dim=-1) * 0.05 - 0.002 * da_y.square().sum(dim=-1) - 10.0 * info["step_fail"].float() + 0.25 * info["settled"].float()
                rew_b[t] = rew; done_b[t] = done.float()
                hb4.push(tr.step_obs(env.get_noisy_state_dict(), info["executed"]))
                if done.any():
                    env.reset(mask=done, init_pos_noise=0.05)
                    fb.reset(mask=done)
                    hb4.reset(mask=done)
                    hb4.push(tr.reset(env.get_noisy_state_dict(), mask=done))
            h4, _ = hb4.get()
            _, next_v = net(h4.reshape(N, -1))
            adv = torch.zeros_like(rew_b); gae = torch.zeros(N, device=device)
            for t in reversed(range(T_roll)):
                mk = 1.0 - done_b[t]
                delta = rew_b[t] + 0.99 * next_v * mk - val_b[t]
                gae = delta + 0.99 * 0.95 * mk * gae
                adv[t] = gae; next_v = val_b[t]
            ret = adv + val_b; adv = (adv - adv.mean()) / adv.std().clamp_min(1e-6)

        fo, fa, flp, fadv, fret = obs_b.reshape(-1, 34 * 4), act_b.reshape(-1, 3), logp_b.reshape(-1), adv.reshape(-1), ret.reshape(-1)
        for _ in range(4):
            perm = torch.randperm(len(fo), device=device)
            for i in range(0, len(fo), 4096):
                idx = perm[i : i + 4096]
                mu, v = net(fo[idx])
                dist = torch.distributions.Normal(mu, net.log_std.exp().clamp(0.05, 1.2))
                lp = dist.log_prob(fa[idx]).sum(dim=-1)
                ratio = (lp - flp[idx]).exp()
                loss = -torch.minimum(ratio * fadv[idx], ratio.clamp(0.8, 1.2) * fadv[idx]).mean() + 0.5 * (v - fret[idx]).square().mean() - 0.002 * dist.entropy().sum(dim=-1).mean()
                opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
    print(f"[F330 Res DR-PPO] Trained {num_iters*N*T_roll/1e6:.2f}M steps in {time.perf_counter()-t0:.1f}s", flush=True)
    net.eval(); del env; torch.cuda.empty_cache()
    return net


# ── Unified Fast Evaluation Helper ───────────────────────────────────────────
@torch.no_grad()
def eval_policy_on_env(
    env: RealisticSlungEnv,
    c_ev: dict,
    tm_ev: str,
    mode: str,
    model=None,
    seed: int = 11,
    lh_trunc: Optional[int] = None,
    mppi_kw: Optional[dict] = None,
) -> dict:
    B = env.num_envs
    device = env.device
    dt = float(c_ev["dt"])
    fb = NominalLQRFlatnessController(B, c_ev, device)
    tr = ObsV2Tracker(B, dt, device, ema_beta=0.40, yaw_aligned=True)
    decoder = KnotDecoder(c_ev, device)
    knot_idx = decoder.knot_indices
    L = int(c_ev["history_len"])
    hb = HistoryBuffer(B, L if mode != "dr_ppo" else 4, 34, device)
    l1 = L1AdaptiveEstimator(B, dt, device) if mode == "l1_lqr" else None
    gen = torch.Generator(device=device).manual_seed(seed + 3030)

    mppi = None
    if mode in ("mppi", "hybrid", "cem"):
        kw = dict(ess_target=8.0, two_stage=True, refine_scale=0.40, top3_guard=True, elite_k=6)
        if mode == "mppi":
            kw.update(stage1_mode="mppi", stage2_mode="mppi_pooled")
        elif mode == "hybrid":
            kw.update(stage1_mode="cem_elite", stage2_mode="mppi_pooled")
        elif mode == "cem":
            kw.update(stage1_mode="cem_elite", stage2_mode="cem_elite")
        if mppi_kw:
            kw.update(mppi_kw)
        mppi = MinimalResidualMPPI(c_ev, decoder, device, **kw)

    a_prev_l1 = torch.zeros((B, 3), device=device)

    def _pol(obs33, e, step):
        nonlocal a_prev_l1
        sn = e.get_noisy_state_dict()
        if step == 0:
            fb.reset(); hb.reset(); hb.push(tr.reset(sn))
            if l1 is not None:
                l1.reset(); a_prev_l1.zero_()
        else:
            hb.push(tr.step_obs(sn, e.active))
        a_fb = fb.act(sn)
        if mode == "lqr_flat":
            return a_fb
        if mode == "l1_lqr":
            sig = l1.update(sn["drone_vel"], a_prev_l1)
            a_cmd = a_fb - sig
            a_prev_l1 = a_cmd.clamp(-5.0, 6.0)
            return a_cmd
        if mode == "dr_ppo":
            h4, _ = hb.get()
            mu, _ = model(h4.reshape(B, -1))
            _, r_y2w = extract_yaw_rot(sn["drone_R"])
            return a_fb + torch.einsum("bij,bj->bi", r_y2w, mu.clamp(-2.5, 2.5))
        if mode == "hist_tf":
            h, pm = hb.get()
            rp = e.get_ref_preview(knot_idx)
            r_w2y, r_y2w = extract_yaw_rot(sn["drone_R"])
            rp_rel = rp.clone()
            rp_rel[..., :3] = rp_rel[..., :3] - sn["drone_pos"][:, None, :]
            rp_y = torch.cat((
                torch.einsum("bij,bkj->bki", r_w2y, rp_rel[..., 0:3]),
                torch.einsum("bij,bkj->bki", r_w2y, rp_rel[..., 3:6]),
                torch.einsum("bij,bkj->bki", r_w2y, rp_rel[..., 6:9]),
            ), dim=-1)
            dk = model(h, pm, rp_y)
            dU = torch.einsum("hk,bkc->bhc", decoder.W_interp, dk)
            return a_fb + torch.einsum("bij,bj->bi", r_y2w, dU[:, 0, :])

        h, pm = hb.get()
        if lh_trunc is not None and lh_trunc < L:
            pm = pm.clone()
            pm[:, : L - lh_trunc] = True
            h = torch.where(pm[:, :, None], torch.zeros_like(h), h)
        rp = e.get_ref_preview(knot_idx)
        kv, vm = model.encode_history(h, pm)
        dp, dR = sn["drone_pos"], sn["drone_R"]

        def _sc(dkc, dUc):
            ft = build_residual_future_tokens(dkc, rp, dp, knot_idx, dt, drone_R=dR)
            cu = compute_action_cost(dUc, torch.zeros((B, dUc.shape[1], 3), device=device), c_ev)
            return model.score_from_cache(kv, vm, ft, cu, c_ev)["J_hat"]

        da_y, _ = mppi.select(B, _sc, generator=gen, use_zero_anchor=True)
        _, r_y2w = extract_yaw_rot(dR)
        return a_fb + torch.einsum("bij,bj->bi", r_y2w, da_y)

    metrics, _ = evaluate_controller(env, _pol, c_ev, "ood_all", tm_ev, seed=seed)
    return {
        "succ": round(float(metrics["success_rate"]) * 100.0, 2),
        "fail": round(float(metrics["physical_fail_rate"]) * 100.0, 2),
        "cost": round(float(metrics["fixed_horizon_cost"]), 1),
        "slack_s": round(float(metrics.get("slack_time_s", 0.0)), 4),
    }


def _mean_std(vals: List[float]) -> Tuple[float, float]:
    return round(float(np.mean(vals)), 2), round(float(np.std(vals)), 2)


# ── Main Orchestrator ────────────────────────────────────────────────────────
def main() -> None:
    t_all = time.perf_counter()
    device = torch.device("cuda:0")
    cfg = load_slung_config(CFG_PATH)
    master = _load_master()

    # ── PHASE 1: Collect Dataset & Train All 5-Seed Models ───────────────────
    ds_path = OUT_DIR / "dataset_f330_8regime.pt"
    if not ds_path.exists():
        print("=== PHASE 1A: Collecting F330 8-Regime Realistic Dataset (R0 + DAgger R1) ===", flush=True)
        ds0, ep_c = collect_f330_8regime(cfg, device, round_seed=701, ep_start=0, dagger_model=None)
        m_dag, _ = train_cross_attn_bf16(
            ds0["hist"].to(device), ds0["pm"].to(device), ds0["fut"].to(device),
            ds0["s"].to(device), ds0["t"].to(device), ds0["fail"].to(device),
            ds0["cu"].to(device), ds0["J"].to(device), ds0["ep"].to(device),
            cfg, device, epochs=120, seed=11, use_d4=True, lam_diff=1.0, use_tilt=False,
        )
        m_dag.eval()
        ds1, _ = collect_f330_8regime(cfg, device, round_seed=802, ep_start=ep_c, dagger_model=m_dag)
        del m_dag; torch.cuda.empty_cache()
        ds = {k: torch.cat((ds0[k], ds1[k]), dim=0) for k in ds0.keys()}
        torch.save(ds, ds_path)
        master["dataset_stats"] = {
            "origins": int(len(ds["hist"])),
            "branches": int(len(ds["hist"]) * 32),
            "branch_steps_M": round(len(ds["hist"]) * 32 * 64 / 1e6, 2),
            "fail_pct": round(float(ds["fail"].mean().item() * 100.0), 2),
        }
        _save_master(master)
    else:
        ds = torch.load(ds_path, map_location="cpu", weights_only=False)
        if "dataset_stats" not in master:
            master["dataset_stats"] = {
                "origins": int(len(ds["hist"])),
                "branches": int(len(ds["hist"]) * 32),
                "branch_steps_M": round(len(ds["hist"]) * 32 * 64 / 1e6, 2),
                "fail_pct": round(float(ds["fail"].mean().item() * 100.0), 2),
            }
            _save_master(master)

    print(f"=== PHASE 1B: Training All 5-Seed x 300-Epoch Models ({len(ds['hist'])} origins) ===", flush=True)
    h_g = ds["hist"].to(device); pm_g = ds["pm"].to(device); f_g = ds["fut"].to(device)
    s_g = ds["s"].to(device); t_g = ds["t"].to(device); fl_g = ds["fail"].to(device)
    cu_g = ds["cu"].to(device); J_g = ds["J"].to(device); ep_g = ds["ep"].to(device)

    for sd in SEEDS:
        p_unif = CKPT_DIR / f"unif_seed{sd}.pt"
        if not p_unif.exists():
            print(f"  Training Uniform seed={sd}...", flush=True)
            m, tr_info = train_cross_attn_bf16(h_g, pm_g, f_g, s_g, t_g, fl_g, cu_g, J_g, ep_g, cfg, device, epochs=300, seed=sd, use_d4=True, lam_diff=1.0, use_tilt=False)
            torch.save({"state_dict": m.state_dict(), "info": tr_info}, p_unif)
        p_tilt = CKPT_DIR / f"rel_tilt_seed{sd}.pt"
        if not p_tilt.exists():
            print(f"  Training Rel-KL-TILT seed={sd}...", flush=True)
            m, tr_info = train_cross_attn_bf16(h_g, pm_g, f_g, s_g, t_g, fl_g, cu_g, J_g, ep_g, cfg, device, epochs=300, seed=sd, use_d4=True, lam_diff=1.0, use_tilt=True, kl_cap=0.15, alpha_floor=0.50)
            torch.save({"state_dict": m.state_dict(), "info": tr_info}, p_tilt)
        p_htf = CKPT_DIR / f"hist_tf_seed{sd}.pt"
        if not p_htf.exists():
            print(f"  Training Hist-TF Actor seed={sd}...", flush=True)
            a = train_hist_tf_actor_300ep(ds, device, sd, epochs=300)
            torch.save({"state_dict": a.state_dict()}, p_htf)
        p_sc = CKPT_DIR / f"scalar_seed{sd}.pt"
        if not p_sc.exists():
            print(f"  Training Scalar seed={sd}...", flush=True)
            m = train_scalar_or_decomp_300ep(ds, cfg, device, "scalar", sd, epochs=300)
            torch.save({"state_dict": m.state_dict()}, p_sc)
        p_dc = CKPT_DIR / f"decomp_seed{sd}.pt"
        if not p_dc.exists():
            print(f"  Training Decomp-Only seed={sd}...", flush=True)
            m = train_scalar_or_decomp_300ep(ds, cfg, device, "decomp", sd, epochs=300)
            torch.save({"state_dict": m.state_dict()}, p_dc)
        p_nd4 = CKPT_DIR / f"nod4_seed{sd}.pt"
        if not p_nd4.exists():
            print(f"  Training w/o D4 seed={sd}...", flush=True)
            m, tr_info = train_cross_attn_bf16(h_g, pm_g, f_g, s_g, t_g, fl_g, cu_g, J_g, ep_g, cfg, device, epochs=300, seed=sd, use_d4=False, lam_diff=1.0, use_tilt=True, kl_cap=0.15, alpha_floor=0.50)
            torch.save({"state_dict": m.state_dict(), "info": tr_info}, p_nd4)

    p_ppo = CKPT_DIR / "residual_dr_ppo_seed11.pt"
    if not p_ppo.exists():
        print("  Training Residual DR-PPO (8.52M steps)...", flush=True)
        ppo_net = train_residual_dr_ppo_f330(cfg, device, seed=11, num_iters=130)
        torch.save({"state_dict": ppo_net.state_dict()}, p_ppo)

    del h_g, pm_g, f_g, s_g, t_g, fl_g, cu_g, J_g, ep_g
    torch.cuda.empty_cache()

    # ── PHASE 2: Table II — 10-Task Realistic Benchmark (5 seeds x 320 eps) ──
    if "table2_10task" not in master:
        print("=== PHASE 2: Table II — 10-Task F330 Realistic Benchmark (5 seeds x 320 eps) ===", flush=True)
        ppo_net = ResidualDRPPO(34 * 4).to(device).eval()
        ppo_net.load_state_dict(torch.load(p_ppo, map_location=device, weights_only=False)["state_dict"])
        unif_models = {sd: _load_critic(CKPT_DIR / f"unif_seed{sd}.pt", device) for sd in SEEDS}
        tilt_models = {sd: _load_critic(CKPT_DIR / f"rel_tilt_seed{sd}.pt", device) for sd in SEEDS}

        t2 = {m: {} for m in ("lqr_flat", "dr_ppo", "uniform", "symval")}
        per_seed_totals = {m: [0.0] * len(SEEDS) for m in ("lqr_flat", "uniform", "symval")}

        for tm in TEN_TASKS:
            c_ev, tm_ev, yaw120 = _eval_cfg_for_task(cfg, tm)
            env = _make_f330_env(c_ev, 320, device, "ood_all", tm_ev, 9000, yaw120=yaw120)
            r_lqr, r_u, r_sv = [], [], []
            for i_s, sd in enumerate(SEEDS):
                m_l = eval_policy_on_env(env, c_ev, tm_ev, "lqr_flat", seed=sd)
                m_u = eval_policy_on_env(env, c_ev, tm_ev, "mppi", model=unif_models[sd], seed=sd)
                m_s = eval_policy_on_env(env, c_ev, tm_ev, "mppi", model=tilt_models[sd], seed=sd)
                r_lqr.append(m_l["succ"]); r_u.append(m_u["succ"]); r_sv.append(m_s["succ"])
                per_seed_totals["lqr_flat"][i_s] += m_l["succ"] / len(TEN_TASKS)
                per_seed_totals["uniform"][i_s] += m_u["succ"] / len(TEN_TASKS)
                per_seed_totals["symval"][i_s] += m_s["succ"] / len(TEN_TASKS)
            m_ppo = eval_policy_on_env(env, c_ev, tm_ev, "dr_ppo", model=ppo_net, seed=11)
            t2["lqr_flat"][tm] = {"mean": _mean_std(r_lqr)[0], "std": _mean_std(r_lqr)[1]}
            t2["dr_ppo"][tm] = {"mean": m_ppo["succ"], "std": 0.0}
            t2["uniform"][tm] = {"mean": _mean_std(r_u)[0], "std": _mean_std(r_u)[1]}
            t2["symval"][tm] = {"mean": _mean_std(r_sv)[0], "std": _mean_std(r_sv)[1]}
            print(f"  [T2] {tm:18s}: LQR={t2['lqr_flat'][tm]['mean']:5.1f} | PPO={m_ppo['succ']:5.1f} | Unif={t2['uniform'][tm]['mean']:5.1f} | SymVal={t2['symval'][tm]['mean']:5.1f}", flush=True)
            del env; torch.cuda.empty_cache()

        t2["summary"] = {
            "lqr_flat_10mean": _mean_std(per_seed_totals["lqr_flat"]),
            "dr_ppo_10mean": round(float(np.mean([t2["dr_ppo"][t]["mean"] for t in TEN_TASKS])), 2),
            "uniform_10mean": _mean_std(per_seed_totals["uniform"]),
            "symval_10mean": _mean_std(per_seed_totals["symval"]),
        }
        master["table2_10task"] = t2
        _save_master(master)

    # ── PHASE 3: Table III — Unified 5-Seed SOTA & Planner Comparison ────────
    if "table3_sota" not in master:
        print("=== PHASE 3: Table III — 5-Seed SOTA & Planner Comparison ===", flush=True)
        htf_models = {}
        for sd in SEEDS:
            a = HistTFActor(34, 128, 4, 6).to(device).eval()
            a.load_state_dict(torch.load(CKPT_DIR / f"hist_tf_seed{sd}.pt", map_location=device, weights_only=False)["state_dict"])
            htf_models[sd] = a
        tilt_models = {sd: _load_critic(CKPT_DIR / f"rel_tilt_seed{sd}.pt", device) for sd in SEEDS}
        t3 = {m: {} for m in ("l1_lqr", "hist_tf", "mppi", "hybrid", "cem")}

        for tm in FIVE_TASKS:
            c_ev, tm_ev, yaw120 = _eval_cfg_for_task(cfg, tm)
            env = _make_f330_env(c_ev, 320, device, "ood_all", tm_ev, 9100, yaw120=yaw120)
            buckets = {k: [] for k in t3.keys()}
            for sd in SEEDS:
                buckets["l1_lqr"].append(eval_policy_on_env(env, c_ev, tm_ev, "l1_lqr", seed=sd)["succ"])
                buckets["hist_tf"].append(eval_policy_on_env(env, c_ev, tm_ev, "hist_tf", model=htf_models[sd], seed=sd)["succ"])
                buckets["mppi"].append(eval_policy_on_env(env, c_ev, tm_ev, "mppi", model=tilt_models[sd], seed=sd)["succ"])
                buckets["hybrid"].append(eval_policy_on_env(env, c_ev, tm_ev, "hybrid", model=tilt_models[sd], seed=sd)["succ"])
                buckets["cem"].append(eval_policy_on_env(env, c_ev, tm_ev, "cem", model=tilt_models[sd], seed=sd)["succ"])
            for k in t3.keys():
                t3[k][tm] = {"mean": _mean_std(buckets[k])[0], "std": _mean_std(buckets[k])[1]}
            print(f"  [T3] {tm:18s}: L1={t3['l1_lqr'][tm]['mean']:5.1f} | HTF={t3['hist_tf'][tm]['mean']:5.1f} | MPPI={t3['mppi'][tm]['mean']:5.1f} | Hyb={t3['hybrid'][tm]['mean']:5.1f} | CEM={t3['cem'][tm]['mean']:5.1f}", flush=True)
            del env; torch.cuda.empty_cache()

        for k in t3.keys():
            t3[k]["mean_5task"] = round(float(np.mean([t3[k][tm]["mean"] for tm in FIVE_TASKS])), 2)
        master["table3_sota"] = t3
        _save_master(master)

    # ── PHASE 4: Table IV & Section V-D Mechanisms (All 5 Seeds) ─────────────
    if "table4_and_mech" not in master:
        print("=== PHASE 4: Table IV (5-seed) + L_H, D4, Slack, Linear Probes ===", flush=True)
        h_g = ds["hist"].to(device); pm_g = ds["pm"].to(device); f_g = ds["fut"].to(device)
        cu_g = ds["cu"].to(device); J_g = ds["J"].to(device); ep_g = ds["ep"].to(device)

        t4 = {k: {"r_sel": [], "rho": [], "top3": [], "zanc": [], "uturn": [], "sprint": []} for k in ("scalar", "decomp", "ldiff", "full")}
        name_map = {"scalar": "scalar", "decomp": "decomp", "ldiff": "unif", "full": "rel_tilt"}

        # Offline ranking across 5 seeds
        for sd in SEEDS:
            ue = torch.unique(ep_g)
            pe = ue[torch.randperm(len(ue), generator=torch.Generator().manual_seed(sd + 77)).to(device)]
            tr_e = set(pe[: int(0.85 * len(pe))].cpu().tolist())
            va_idx = torch.tensor([int(e) not in tr_e for e in ep_g.cpu().tolist()], device=device, dtype=torch.bool).nonzero(as_tuple=False).squeeze(-1)
            J_va = J_g[va_idx].cpu().numpy()
            j_min = J_va.min(axis=1)
            j_zero = J_va[:, 0]
            top3_sets = np.argsort(J_va, axis=1)[:, :3]

            for key, pref in name_map.items():
                m = _load_critic(CKPT_DIR / f"{pref}_seed{sd}.pt", device)
                preds = []
                with torch.no_grad():
                    for i in range(0, len(va_idx), 128):
                        idx = va_idx[i : i + 128]
                        preds.append(m(h_g[idx], pm_g[idx], f_g[idx], cu_g[idx], cfg)["J_hat"].cpu().numpy())
                J_hat = np.concatenate(preds, axis=0)
                pick = J_hat.argmin(axis=1)
                reg = J_va[np.arange(len(J_va)), pick] - j_min
                rhos = [spearmanr(J_hat[i], J_va[i]).statistic for i in range(len(J_va))]
                rhos = [r for r in rhos if np.isfinite(r)]
                t3_hit = np.mean([pick[i] in top3_sets[i] for i in range(len(J_va))]) * 100.0
                # Zero-anchor false accept: critic picks non-zero with J_hat < J_hat(0), yet true J > J(0)
                cand_better = J_hat[np.arange(len(J_va)), pick] < J_hat[:, 0]
                true_worse = J_va[np.arange(len(J_va)), pick] > j_zero
                z_anc = np.mean(cand_better & true_worse) * 100.0
                t4[key]["r_sel"].append(float(np.mean(reg)))
                t4[key]["rho"].append(float(np.mean(rhos)))
                t4[key]["top3"].append(float(t3_hit))
                t4[key]["zanc"].append(float(z_anc))

        # Closed-loop U-Turn & Whip Sprint for Table IV
        for tm, field in [("whip_uturn_180deg", "uturn"), ("whip_4m_1.6s", "sprint")]:
            c_ev, tm_ev, yaw120 = _eval_cfg_for_task(cfg, tm)
            env = _make_f330_env(c_ev, 320, device, "ood_all", tm_ev, 9200, yaw120=yaw120)
            for key, pref in name_map.items():
                for sd in SEEDS:
                    m = _load_critic(CKPT_DIR / f"{pref}_seed{sd}.pt", device)
                    t4[key][field].append(eval_policy_on_env(env, c_ev, tm_ev, "mppi", model=m, seed=sd)["succ"])
            del env; torch.cuda.empty_cache()

        t4_sum = {}
        for k, v in t4.items():
            t4_sum[k] = {
                "r_sel": _mean_std(v["r_sel"]),
                "rho": round(float(np.mean(v["rho"])), 3),
                "top3": round(float(np.mean(v["top3"])), 1),
                "zanc": round(float(np.mean(v["zanc"])), 1),
                "uturn": _mean_std(v["uturn"]),
                "sprint": _mean_std(v["sprint"]),
            }
            print(f"  [T4] {k:7s}: r_sel={t4_sum[k]['r_sel']} rho={t4_sum[k]['rho']} top3={t4_sum[k]['top3']} 0anc={t4_sum[k]['zanc']} UTurn={t4_sum[k]['uturn']}", flush=True)

        # 5-seed w/o D4 ablation
        d4_res = {}
        for tm in D4_TASKS:
            c_ev, tm_ev, yaw120 = _eval_cfg_for_task(cfg, tm)
            env = _make_f330_env(c_ev, 320, device, "ood_all", tm_ev, 9300, yaw120=yaw120)
            nd_s, wd_s = [], []
            for sd in SEEDS:
                nd_s.append(eval_policy_on_env(env, c_ev, tm_ev, "mppi", model=_load_critic(CKPT_DIR / f"nod4_seed{sd}.pt", device), seed=sd)["succ"])
                wd_s.append(eval_policy_on_env(env, c_ev, tm_ev, "mppi", model=_load_critic(CKPT_DIR / f"rel_tilt_seed{sd}.pt", device), seed=sd)["succ"])
            d4_res[tm] = {"no_d4": _mean_std(nd_s), "with_d4": _mean_std(wd_s)}
            print(f"  [D4] {tm:18s}: no_d4={d4_res[tm]['no_d4']} vs with_d4={d4_res[tm]['with_d4']}", flush=True)
            del env; torch.cuda.empty_cache()

        # 5-seed L_H closed-loop ablation
        lh_res = {}
        for tm in ("straight_ood", "whip_uturn_180deg", "whip_4m_1.6s"):
            c_ev, tm_ev, yaw120 = _eval_cfg_for_task(cfg, tm)
            env = _make_f330_env(c_ev, 320, device, "ood_all", tm_ev, 9400, yaw120=yaw120)
            lh_res[tm] = {}
            for lh in (1, 4, 16, 32):
                vals = [eval_policy_on_env(env, c_ev, tm_ev, "mppi", model=_load_critic(CKPT_DIR / f"rel_tilt_seed{sd}.pt", device), seed=sd, lh_trunc=lh)["succ"] for sd in SEEDS]
                lh_res[tm][str(lh)] = _mean_std(vals)
            print(f"  [LH] {tm:18s}: {lh_res[tm]}", flush=True)
            del env; torch.cuda.empty_cache()

        # 5-seed Slack/Snap stats on Whip Sprint
        c_ev, tm_ev, _ = _eval_cfg_for_task(cfg, "whip_4m_1.6s")
        env = _make_f330_env(c_ev, 320, device, "ood_all", tm_ev, 9500)
        slack_res = {}
        for tag, mode_s in [("lqr_flat", "lqr_flat"), ("l1_lqr", "l1_lqr"), ("symval", "mppi")]:
            ep_pcts, snap_cnts = [], []
            for sd in SEEDS:
                m_obj = _load_critic(CKPT_DIR / f"rel_tilt_seed{sd}.pt", device) if mode_s == "mppi" else None
                B = 320
                env.reset()
                fb = NominalLQRFlatnessController(B, c_ev, device); fb.reset()
                tr = ObsV2Tracker(B, float(c_ev["dt"]), device, ema_beta=0.40, yaw_aligned=True)
                hb = HistoryBuffer(B, 32, 34, device); hb.reset(); hb.push(tr.reset(env.get_noisy_state_dict()))
                dec = KnotDecoder(c_ev, device)
                l1 = L1AdaptiveEstimator(B, float(c_ev["dt"]), device) if mode_s == "l1_lqr" else None
                mppi_s = MinimalResidualMPPI(c_ev, dec, device, ess_target=8.0, two_stage=True, refine_scale=0.40, top3_guard=True) if mode_s == "mppi" else None
                gen = torch.Generator(device=device).manual_seed(sd + 700)
                a_p = torch.zeros((B, 3), device=device)
                had_slack = torch.zeros(B, dtype=torch.bool, device=device)
                prev_sl = torch.zeros(B, dtype=torch.bool, device=device)
                snaps = torch.zeros(B, device=device)
                for stp in range(int(env.max_steps.max().item())):
                    sn = env.get_noisy_state_dict()
                    if stp > 0:
                        hb.push(tr.step_obs(sn, env.active))
                    af = fb.act(sn)
                    if mode_s == "lqr_flat":
                        ac = af
                    elif mode_s == "l1_lqr":
                        ac = af - l1.update(sn["drone_vel"], a_p); a_p = ac.clamp(-5.0, 6.0)
                    else:
                        h, pm = hb.get(); rp = env.get_ref_preview(dec.knot_indices)
                        kv, vm = m_obj.encode_history(h, pm); dp, dR = sn["drone_pos"], sn["drone_R"]
                        def _sc(dkc, dUc):
                            ft = build_residual_future_tokens(dkc, rp, dp, dec.knot_indices, float(c_ev["dt"]), drone_R=dR)
                            cu = compute_action_cost(dUc, torch.zeros((B, dUc.shape[1], 3), device=device), c_ev)
                            return m_obj.score_from_cache(kv, vm, ft, cu, c_ev)["J_hat"]
                        da_y, _ = mppi_s.select(B, _sc, generator=gen, use_zero_anchor=True)
                        _, r_y2w = extract_yaw_rot(dR)
                        ac = af + torch.einsum("bij,bj->bi", r_y2w, da_y)
                    _, _, info = env.step(ac)
                    is_sl = env.active & (info["tension_min"] < 0.05 * env.payload_mass * env.g)
                    had_slack |= is_sl
                    snaps += (prev_sl & (~is_sl) & env.active).float()
                    prev_sl = is_sl
                ep_pcts.append(float(had_slack.float().mean().item() * 100.0))
                snap_cnts.append(float(snaps.mean().item()))
            slack_res[tag] = {"slack_ep_pct": _mean_std(ep_pcts), "snaps_per_ep": _mean_std(snap_cnts)}
        del env; torch.cuda.empty_cache()

        master["table4_and_mech"] = {"table4": t4_sum, "d4": d4_res, "lh": lh_res, "slack": slack_res}
        _save_master(master)

    # ── PHASE 5: Figure Data (Fig. 1, Fig. 3, Fig. 4, Fig. 5) ────────────────
    if "fig_data_done" not in master:
        print("=== PHASE 5: Collecting Real Figure Data (Figs. 1, 3, 4, 5) ===", flush=True)
        m11 = _load_critic(CKPT_DIR / "rel_tilt_seed11.pt", device)
        dec = KnotDecoder(cfg, device)

        # 5A. Fig. 1 Teaser Trace + Fig. 3 320-ep IQR on 180-deg Whip U-Turn
        c_ut, tm_ut, _ = _eval_cfg_for_task(cfg, "whip_uturn_180deg")
        env_ut = _make_f330_env(c_ut, 320, device, "ood_all", tm_ut, 9600)
        iqr_out = {}
        teaser_out = {}
        for tag, is_sv in [("lqr_flat", False), ("symval", True)]:
            env_ut.reset()
            # Pin env 0 to m_p=0.45 kg + 1.5 m/s gust for clean Fig. 1 teaser comparison
            m_ov = env_ut.payload_mass.clone(); m_ov[0] = 0.45
            env_ut.payload_mass.copy_(m_ov); env_ut.backend.set_payload_mass(m_ov)
            env_ut.wind_mean[0] = torch.tensor([1.5, 0.0, 0.0], device=device)
            env_ut.wind_gust[0].zero_()
            fb = NominalLQRFlatnessController(320, c_ut, device); fb.reset()
            tr = ObsV2Tracker(320, float(c_ut["dt"]), device, ema_beta=0.40, yaw_aligned=True)
            hb = HistoryBuffer(320, 32, 34, device); hb.reset(); hb.push(tr.reset(env_ut.get_noisy_state_dict()))
            mp_ut = MinimalResidualMPPI(c_ut, dec, device, ess_target=8.0, two_stage=True, refine_scale=0.40, top3_guard=True, stage1_mode="cem_elite", stage2_mode="cem_elite", elite_k=6) if is_sv else None
            gen = torch.Generator(device=device).manual_seed(11)
            T_max = int(env_ut.max_steps.max().item())
            ep_mat, ex_mat, sw_mat, tn_mat = [], [], [], []
            t_trace = {"t": [], "quad_pos": [], "quad_quat": [], "payload_pos": [], "p_ref": [], "swing_deg": [], "ex": []}
            for stp in range(T_max):
                s_tr = env_ut.get_state_dict()
                sn = env_ut.get_noisy_state_dict()
                if stp > 0:
                    hb.push(tr.step_obs(sn, env_ut.active))
                ep_mat.append((s_tr["payload_pos"] - s_tr["p_ref"]).norm(dim=-1).cpu().numpy())
                ex_mat.append((s_tr["payload_pos"][:, 0] - s_tr["p_ref"][:, 0]).cpu().numpy())
                sw_mat.append(np.degrees(s_tr["swing_angle"].cpu().numpy()))
                tn_mat.append(s_tr["tension"].cpu().numpy())
                t_trace["t"].append(round(stp * 0.02, 3))
                t_trace["quad_pos"].append(s_tr["drone_pos"][0].cpu().tolist())
                t_trace["quad_quat"].append(s_tr["drone_quat"][0].cpu().tolist())
                t_trace["payload_pos"].append(s_tr["payload_pos"][0].cpu().tolist())
                t_trace["p_ref"].append(s_tr["p_ref"][0].cpu().tolist())
                t_trace["swing_deg"].append(float(np.degrees(s_tr["swing_angle"][0].item())))
                t_trace["ex"].append(float((s_tr["payload_pos"][0, 0] - s_tr["p_ref"][0, 0]).item()))
                af = fb.act(sn)
                if is_sv:
                    h, pm = hb.get(); rp = env_ut.get_ref_preview(dec.knot_indices)
                    kv, vm = m11.encode_history(h, pm); dp, dR = sn["drone_pos"], sn["drone_R"]
                    def _sc(dkc, dUc):
                        ft = build_residual_future_tokens(dkc, rp, dp, dec.knot_indices, float(c_ut["dt"]), drone_R=dR)
                        cu = compute_action_cost(dUc, torch.zeros((320, dUc.shape[1], 3), device=device), c_ut)
                        return m11.score_from_cache(kv, vm, ft, cu, c_ut)["J_hat"]
                    da_y, _ = mp_ut.select(320, _sc, generator=gen, use_zero_anchor=True)
                    _, r_y2w = extract_yaw_rot(dR)
                    ac = af + torch.einsum("bij,bj->bi", r_y2w, da_y)
                else:
                    ac = af
                env_ut.step(ac)
            surv = (~env_ut.failed).cpu().numpy()
            def _qstats(arr):
                a = np.asarray(arr)[:, surv]
                return {"p25": np.percentile(a, 25, axis=1).tolist(), "p50": np.percentile(a, 50, axis=1).tolist(), "p75": np.percentile(a, 75, axis=1).tolist()}
            iqr_out[tag] = {
                "n_surviving": int(surv.sum()),
                "t": [round(i * 0.02, 3) for i in range(T_max)],
                "pos_err": _qstats(ep_mat), "ex": _qstats(ex_mat), "swing_deg": _qstats(sw_mat), "tension": _qstats(tn_mat),
            }
            teaser_out[tag] = t_trace
        (OUT_DIR / "iqr_320_uturn_f330.json").write_text(json.dumps(iqr_out), encoding="utf-8")
        (OUT_DIR / "teaser_3d_trace_f330.json").write_text(json.dumps(teaser_out), encoding="utf-8")
        del env_ut; torch.cuda.empty_cache()

        # 5B. Fig. 4: 3.0 m/s Lateral Step Gust + 6x6 Mass-Wind Grid
        c_st, tm_st, _ = _eval_cfg_for_task(cfg, "straight_ood")
        # Step gust (hover at origin, 3.0 m/s lateral y-gust at t = 2.0 s, m_p = 0.45 kg)
        c_hov = copy.deepcopy(c_st)
        c_hov["tasks"]["straight"]["goal_payload"] = list(c_hov["tasks"]["straight"]["start_payload"])
        c_hov["tasks"]["straight"]["episode_steps"] = 300
        env_g = _make_f330_env(c_hov, 1, device, "nominal", tm_st, 9700, enable_gust=False, enable_noise=False)
        gust_traces = {}
        for tag in ("lqr_flat", "l1_lqr", "symval"):
            env_g.reset(masses=torch.tensor([0.45], device=device))
            env_g.thrust_eff.fill_(1.0); env_g.wind_mean.zero_(); env_g.wind_gust.zero_()
            fb = NominalLQRFlatnessController(1, c_hov, device); fb.reset()
            tr = ObsV2Tracker(1, 0.02, device, ema_beta=0.40, yaw_aligned=True)
            hb = HistoryBuffer(1, 32, 34, device); hb.reset(); hb.push(tr.reset(env_g.get_state_dict()))
            l1 = L1AdaptiveEstimator(1, 0.02, device) if tag == "l1_lqr" else None
            mp_g = MinimalResidualMPPI(c_hov, dec, device, ess_target=8.0, two_stage=True, refine_scale=0.40, top3_guard=True, stage1_mode="cem_elite", stage2_mode="cem_elite", elite_k=6) if tag == "symval" else None
            gen = torch.Generator(device=device).manual_seed(11)
            a_p = torch.zeros((1, 3), device=device)
            ts, ys, sws = [], [], []
            for stp in range(300):
                if stp == 100:
                    env_g.wind_mean[0] = torch.tensor([0.0, 3.0, 0.0], device=device)
                s = env_g.get_state_dict()
                if stp > 0:
                    hb.push(tr.step_obs(s, env_g.active))
                ts.append(round(stp * 0.02, 2))
                ys.append(abs(float(s["payload_pos"][0, 1].item())))
                sws.append(float(np.degrees(s["swing_angle"][0].item())))
                af = fb.act(s)
                if tag == "lqr_flat":
                    ac = af
                elif tag == "l1_lqr":
                    ac = af - l1.update(s["drone_vel"], a_p); a_p = ac.clamp(-5.0, 6.0)
                else:
                    h, pm = hb.get(); rp = env_g.get_ref_preview(dec.knot_indices)
                    kv, vm = m11.encode_history(h, pm); dp, dR = s["drone_pos"], s["drone_R"]
                    def _sc(dkc, dUc):
                        ft = build_residual_future_tokens(dkc, rp, dp, dec.knot_indices, 0.02, drone_R=dR)
                        cu = compute_action_cost(dUc, torch.zeros((1, dUc.shape[1], 3), device=device), c_hov)
                        return m11.score_from_cache(kv, vm, ft, cu, c_hov)["J_hat"]
                    da_y, _ = mp_g.select(1, _sc, generator=gen, use_zero_anchor=True)
                    _, r_y2w = extract_yaw_rot(dR)
                    ac = af + torch.einsum("bij,bj->bi", r_y2w, da_y)
                env_g.step(ac)
            gust_traces[tag] = {"t": ts, "ey": ys, "swing_deg": sws, "peak_ey": round(max(ys), 3)}
        del env_g; torch.cuda.empty_cache()

        # 6x6 Mass-Wind Flight Envelope Grid (32 eps/cell)
        masses_grid = [0.06, 0.12, 0.22, 0.34, 0.45, 0.55]
        winds_grid = [0.0, 0.7, 1.4, 2.1, 2.8, 3.5]
        env_mw = _make_f330_env(c_st, 32, device, "ood_all", tm_st, 9750)
        grid_lqr = np.zeros((6, 6)); grid_sv = np.zeros((6, 6))
        for im, mp_v in enumerate(masses_grid):
            for iw, w_v in enumerate(winds_grid):
                for is_sv, arr in [(False, grid_lqr), (True, grid_sv)]:
                    env_mw.reset(masses=torch.full((32,), mp_v, device=device))
                    ang = torch.linspace(0, 2 * math.pi, 32, device=device)
                    env_mw.wind_mean[:, 0] = w_v * torch.cos(ang)
                    env_mw.wind_mean[:, 1] = w_v * torch.sin(ang)
                    fb = NominalLQRFlatnessController(32, c_st, device); fb.reset()
                    tr = ObsV2Tracker(32, 0.02, device, ema_beta=0.40, yaw_aligned=True)
                    hb = HistoryBuffer(32, 32, 34, device); hb.reset(); hb.push(tr.reset(env_mw.get_noisy_state_dict()))
                    mp_w = MinimalResidualMPPI(c_st, dec, device, ess_target=8.0, two_stage=True, refine_scale=0.40, top3_guard=True) if is_sv else None
                    gen = torch.Generator(device=device).manual_seed(11 + im * 10 + iw)
                    for stp in range(int(env_mw.max_steps.max().item())):
                        sn = env_mw.get_noisy_state_dict()
                        if stp > 0:
                            hb.push(tr.step_obs(sn, env_mw.active))
                        af = fb.act(sn)
                        if is_sv:
                            h, pm = hb.get(); rp = env_mw.get_ref_preview(dec.knot_indices)
                            kv, vm = m11.encode_history(h, pm); dp, dR = sn["drone_pos"], sn["drone_R"]
                            def _sc(dkc, dUc):
                                ft = build_residual_future_tokens(dkc, rp, dp, dec.knot_indices, 0.02, drone_R=dR)
                                cu = compute_action_cost(dUc, torch.zeros((32, dUc.shape[1], 3), device=device), c_st)
                                return m11.score_from_cache(kv, vm, ft, cu, c_st)["J_hat"]
                            da_y, _ = mp_w.select(32, _sc, generator=gen, use_zero_anchor=True)
                            _, r_y2w = extract_yaw_rot(dR)
                            ac = af + torch.einsum("bij,bj->bi", r_y2w, da_y)
                        else:
                            ac = af
                        env_mw.step(ac)
                    arr[im, iw] = round(float((env_mw.settled & (~env_mw.failed)).float().mean().item() * 100.0), 1)
        del env_mw; torch.cuda.empty_cache()
        (OUT_DIR / "wind_env_f330.json").write_text(json.dumps({
            "gust_traces": gust_traces, "masses": masses_grid, "winds": winds_grid,
            "lqr_grid": grid_lqr.tolist(), "symval_grid": grid_sv.tolist(),
        }, indent=2), encoding="utf-8")

        # 5C. Fig. 5: 5-Seed Stateless MPPI Search Ablation + 32-Origin Exploitation Scatter
        search_abl = {}
        configs_ab = [
            ("base", dict(ess_target=None, two_stage=False, top3_guard=False, stage1_mode="mppi", stage2_mode="mppi_pooled")),
            ("plus_ess", dict(ess_target=8.0, two_stage=False, top3_guard=False, stage1_mode="mppi", stage2_mode="mppi_pooled")),
            ("plus_2stage", dict(ess_target=8.0, two_stage=True, top3_guard=False, stage1_mode="mppi", stage2_mode="mppi_pooled")),
            ("plus_guard", dict(ess_target=8.0, two_stage=True, top3_guard=True, stage1_mode="mppi", stage2_mode="mppi_pooled")),
        ]
        for tm in ("whip_4m_1.6s", "whip_uturn_180deg", "whip_hairpin_135"):
            c_ev, tm_ev, _ = _eval_cfg_for_task(cfg, tm)
            env = _make_f330_env(c_ev, 320, device, "ood_all", tm_ev, 9800)
            search_abl[tm] = {}
            for cname, kw in configs_ab:
                vals = [eval_policy_on_env(env, c_ev, tm_ev, "mppi", model=_load_critic(CKPT_DIR / f"rel_tilt_seed{sd}.pt", device), seed=sd, mppi_kw=kw)["succ"] for sd in SEEDS]
                search_abl[tm][cname] = _mean_std(vals)
            del env; torch.cuda.empty_cache()

        # 32-origin predicted vs true improvement scatter on held-out val set
        ue = torch.unique(ds["ep"])
        pe = ue[torch.randperm(len(ue), generator=torch.Generator().manual_seed(11 + 77))]
        tr_e = set(pe[: int(0.85 * len(pe))].tolist())
        va_idx = torch.tensor([int(e) not in tr_e for e in ds["ep"].tolist()], dtype=torch.bool).nonzero(as_tuple=False).squeeze(-1)[:32]
        with torch.no_grad():
            jh = m11(ds["hist"][va_idx].to(device), ds["pm"][va_idx].to(device), ds["fut"][va_idx].to(device), ds["cu"][va_idx].to(device), cfg)["J_hat"].cpu().numpy()
        jt = ds["J"][va_idx].numpy()
        pick = jh.argmin(axis=1)
        pred_gain = (jh[:, 0] - jh[np.arange(32), pick]).tolist()
        true_gain = (jt[:, 0] - jt[np.arange(32), pick]).tolist()
        (OUT_DIR / "mechanisms_f330.json").write_text(json.dumps({
            "search_ablation": search_abl,
            "scatter": {"pred_gain": pred_gain, "true_gain": true_gain, "rho": round(float(spearmanr(pred_gain, true_gain).statistic), 3)},
        }, indent=2), encoding="utf-8")

        master["fig_data_done"] = True
        _save_master(master)

    # ── PHASE 6: Fig. 6 Froude Scaling (5 seeds) + Fig. 7 Runtime ────────────
    if "froude_and_runtime" not in master:
        print("=== PHASE 6: Fig. 6 Froude Scaling (L in 0.30..1.50 m, 5 seeds) & Fig. 7 Runtime ===", flush=True)
        lengths = [0.30, 0.45, 0.60, 0.90, 1.20, 1.50]
        L0 = float(cfg["cable_length"])
        froude_res = {"L0": L0, "lengths": lengths, "lqr": {}, "raw": {}, "froude": {}}
        c_base, tm_base, _ = _eval_cfg_for_task(cfg, "straight_ood")
        dec = KnotDecoder(cfg, device)

        for L_test in lengths:
            c_L = copy.deepcopy(c_base)
            c_L["cable_length"] = L_test
            c_L["tasks"]["straight"]["start_payload"][2] = max(1.0, L_test + 0.4)
            c_L["tasks"]["straight"]["goal_payload"][2] = max(1.0, L_test + 0.4)
            env_L = _make_f330_env(c_L, 320, device, "ood_all", tm_base, 9900)
            lam_L = L_test / L0
            lam_V = math.sqrt(lam_L)

            lqr_s, raw_s, fr_s = [], [], []
            lqr_c, raw_c, fr_c = [], [], []
            for sd in SEEDS:
                ml = eval_policy_on_env(env_L, c_L, tm_base, "lqr_flat", seed=sd)
                lqr_s.append(ml["succ"]); lqr_c.append(ml["cost"])

                m_sd = _load_critic(CKPT_DIR / f"rel_tilt_seed{sd}.pt", device)
                mr = eval_policy_on_env(env_L, c_L, tm_base, "mppi", model=m_sd, seed=sd)
                raw_s.append(mr["succ"]); raw_c.append(mr["cost"])

                # Froude-scaled evaluation
                B = 320
                fb = NominalLQRFlatnessController(B, c_L, device)
                tr = ObsV2Tracker(B, float(c_L["dt"]), device, ema_beta=0.40, yaw_aligned=True)
                hb = HistoryBuffer(B, 32, 34, device)
                mp_f = MinimalResidualMPPI(cfg, dec, device, ess_target=8.0, two_stage=True, refine_scale=0.40, top3_guard=True)
                gen = torch.Generator(device=device).manual_seed(sd + 3030)
                def _scale_sd(sd_in):
                    if abs(lam_L - 1.0) < 1e-6:
                        return sd_in
                    o = dict(sd_in)
                    for k in ("drone_pos", "payload_pos", "payload_pos_obs", "p_ref"):
                        o[k] = sd_in[k] / lam_L
                    for k in ("drone_vel", "payload_vel", "payload_vel_obs", "v_ref"):
                        o[k] = sd_in[k] / lam_V
                    o["cable_dir_rate"] = sd_in["cable_dir_rate"] * lam_V
                    o["drone_omega_body"] = sd_in["drone_omega_body"] * lam_V
                    return o
                def _pol_fr(obs33, e, step):
                    sn = e.get_noisy_state_dict()
                    sn_s = _scale_sd(sn)
                    if step == 0:
                        fb.reset(); hb.reset(); hb.push(tr.reset(sn_s))
                    else:
                        hb.push(tr.step_obs(sn_s, e.active))
                    af = fb.act(sn)
                    h, pm = hb.get()
                    k_sc = torch.clamp((dec.knot_indices.float() * lam_V).round().long(), 0, 128)
                    rp = e.get_ref_preview(k_sc).clone()
                    rp[..., 0:3] /= lam_L; rp[..., 3:6] /= lam_V
                    kv, vm = m_sd.encode_history(h, pm)
                    dp, dR = sn_s["drone_pos"], sn_s["drone_R"]
                    def _sc(dkc, dUc):
                        ft = build_residual_future_tokens(dkc, rp, dp, dec.knot_indices, float(cfg["dt"]), drone_R=dR)
                        cu = compute_action_cost(dUc, torch.zeros((B, dUc.shape[1], 3), device=device), cfg)
                        return m_sd.score_from_cache(kv, vm, ft, cu, cfg)["J_hat"]
                    da_y, _ = mp_f.select(B, _sc, generator=gen, use_zero_anchor=True)
                    _, r_y2w = extract_yaw_rot(dR)
                    return af + torch.einsum("bij,bj->bi", r_y2w, da_y)
                mf_m, _ = evaluate_controller(env_L, _pol_fr, c_L, "ood_all", tm_base, seed=sd)
                fr_s.append(round(float(mf_m["success_rate"]) * 100.0, 2))
                fr_c.append(round(float(mf_m["fixed_horizon_cost"]), 1))

            froude_res["lqr"][str(L_test)] = {"succ": _mean_std(lqr_s), "cost": _mean_std(lqr_c)}
            froude_res["raw"][str(L_test)] = {"succ": _mean_std(raw_s), "cost": _mean_std(raw_c)}
            froude_res["froude"][str(L_test)] = {"succ": _mean_std(fr_s), "cost": _mean_std(fr_c)}
            print(f"  [Froude L={L_test:.2f}m] LQR={froude_res['lqr'][str(L_test)]['succ']} | Raw={froude_res['raw'][str(L_test)]['succ']} | Froude={froude_res['froude'][str(L_test)]['succ']}", flush=True)
            del env_L; torch.cuda.empty_cache()

        (OUT_DIR / "froude_f330.json").write_text(json.dumps(froude_res, indent=2), encoding="utf-8")

        # Runtime profiling (GPU B=1/16/64 + CPU B=1)
        m11 = _load_critic(CKPT_DIR / "rel_tilt_seed11.pt", device)
        rt = {"gpu_batch": {}, "cpu_b1": {}}
        for B_t in (1, 16, 64):
            h = torch.randn(B_t, 32, 34, device=device)
            pm = torch.zeros(B_t, 32, dtype=torch.bool, device=device)
            f32 = torch.randn(B_t, 32, 6, 16, device=device); c32 = torch.zeros(B_t, 32, device=device)
            f2 = torch.randn(B_t, 2, 6, 16, device=device); c2 = torch.zeros(B_t, 2, device=device)
            with torch.no_grad():
                for _ in range(20):
                    kv, vm = m11.encode_history(h, pm)
                    m11.score_from_cache(kv, vm, f32, c32, cfg); m11.score_from_cache(kv, vm, f32, c32, cfg); m11.score_from_cache(kv, vm, f2, c2, cfg)
                torch.cuda.synchronize()
                ts = []
                for _ in range(150):
                    t0 = time.perf_counter()
                    kv, vm = m11.encode_history(h, pm)
                    m11.score_from_cache(kv, vm, f32, c32, cfg); m11.score_from_cache(kv, vm, f32, c32, cfg); m11.score_from_cache(kv, vm, f2, c2, cfg)
                    torch.cuda.synchronize()
                    ts.append((time.perf_counter() - t0) * 1000.0)
            rt["gpu_batch"][str(B_t)] = {"p50": round(float(np.median(ts)), 3), "p95": round(float(np.percentile(ts, 95)), 3)}
        m_cpu = _load_critic(CKPT_DIR / "rel_tilt_seed11.pt", torch.device("cpu"))
        for nthr in (1, 4, 12):
            torch.set_num_threads(nthr)
            hc = torch.randn(1, 32, 34); pmc = torch.zeros(1, 32, dtype=torch.bool)
            f32c = torch.randn(1, 32, 6, 16); c32c = torch.zeros(1, 32)
            f2c = torch.randn(1, 2, 6, 16); c2c = torch.zeros(1, 2)
            with torch.no_grad():
                for _ in range(10):
                    kv, vm = m_cpu.encode_history(hc, pmc)
                    m_cpu.score_from_cache(kv, vm, f32c, c32c, cfg); m_cpu.score_from_cache(kv, vm, f32c, c32c, cfg); m_cpu.score_from_cache(kv, vm, f2c, c2c, cfg)
                ts = []
                for _ in range(60):
                    t0 = time.perf_counter()
                    kv, vm = m_cpu.encode_history(hc, pmc)
                    m_cpu.score_from_cache(kv, vm, f32c, c32c, cfg); m_cpu.score_from_cache(kv, vm, f32c, c32c, cfg); m_cpu.score_from_cache(kv, vm, f2c, c2c, cfg)
                    ts.append((time.perf_counter() - t0) * 1000.0)
            rt["cpu_b1"][f"{nthr}_thr"] = {"p50": round(float(np.median(ts)), 3), "p95": round(float(np.percentile(ts, 95)), 3)}
        (OUT_DIR / "runtime_f330.json").write_text(json.dumps(rt, indent=2), encoding="utf-8")

        master["froude_and_runtime"] = {"froude_L150_froude": froude_res["froude"]["1.5"]["succ"], "runtime": rt}
        master["total_elapsed_s"] = round(time.perf_counter() - t_all, 1)
        _save_master(master)

    print("F330_FULL_PAPER_SUITE_DONE!", flush=True)


if __name__ == "__main__":
    main()
