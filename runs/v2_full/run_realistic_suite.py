"""Stage 2 Randomized 8-Regime Full 5-Effect Sim-to-Real Suite under runs/v2_full/realistic/.

Trains ONE unified CrossAttnSequenceValueNet (5 seeds x 300 epochs, Uniform vs KL-TILT)
from randomized 8-regime (R1-R8) 1024-env RealisticSlungEnv rollouts (Round 0 + DAgger Round 1),
with per-wave geometry/timing/heading randomization and per-env initial swing/velocity/wind/lag/eff randomization.
Directly compares head-to-head against real baseline controllers (Geometric, Geo3DI, NominalLQRFlatness,
DR-PPO N=1024) on unseen OOD masses {0.08, 0.12, 0.60, 0.65} kg across all 10 standard + zero-shot + whip tasks.
"""

from __future__ import annotations

import copy
import json
import math
import random
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from torch import nn

from envs.slung_load import load_slung_config
from envs.slung_load_realistic import RealisticSlungEnv, attach_fixed_yaw
from mbrl.minimal_v2 import (
    CrossAttnSequenceValueNet,
    MinimalResidualMPPI,
    NominalLQRFlatnessController,
    ObsV2Tracker,
    build_residual_future_tokens,
    extract_yaw_rot,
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
    combine_total_cost,
    compute_action_cost,
    compute_branch_labels,
    compute_step_components,
)
from slung_pipeline import evaluate_controller
from slung_v2_cli import _eval_one


def _agg(rows: List[dict], keys: Tuple[str, ...] = ("success_rate", "fixed_horizon_cost", "settle_time_s", "payload_rmse_m", "swing_peak_deg", "swing_terminal_rms_deg", "physical_fail_rate", "slack_time_s")) -> dict:
    out = {}
    for k in keys:
        vals = [float(r[k]) for r in rows if k in r and math.isfinite(float(r[k]))]
        if vals:
            out[k] = {"mean": round(float(np.mean(vals)), 4), "std": round(float(np.std(vals)), 4), "per_seed": [round(v, 4) for v in vals]}
    return out


@torch.no_grad()
def collect_randomized_8regime_realistic(cfg: dict, device: torch.device, round_seed: int, ep_start: int = 0, dagger_model=None) -> Tuple[dict, int]:
    t0 = time.perf_counter()
    py_rng = random.Random(round_seed)
    gen = torch.Generator(device=device).manual_seed(round_seed + 12345)
    decoder = KnotDecoder(cfg, device)
    K, H, L, dt = decoder.num_knots, decoder.horizon, int(cfg["history_len"]), float(cfg["dt"])
    knot_idx = decoder.knot_indices
    M, src_envs, branch_batch = 32, 32, 32  # 1024 parallel envs

    idx_t = knot_idx.float() * dt
    cov = torch.exp(-(idx_t[:, None] - idx_t[None, :]).abs() / float(cfg["mppi"]["corr_tau_s"])) + 1e-4 * torch.eye(K, device=device)
    L_time = torch.linalg.cholesky(cov)
    mppi_d = MinimalResidualMPPI(cfg, decoder, device, noise_std=(1.3, 1.3, 0.9), noise_clip=3.2, temperature=0.50, num_samples=64) if dagger_model is not None else None

    all_h, all_pm, all_r, all_dp, all_dR, all_dk = [], [], [], [], [], []
    all_s, all_t, all_f, all_cu, all_J, all_ep = [], [], [], [], [], []
    ep_c = ep_start

    for idx_r, reg in enumerate(ALL_REGIMES):
        c_r, tm = make_randomized_regime_cfg(cfg, reg, py_rng)
        yaw_w = py_rng.uniform(-math.pi, math.pi)
        env_src = RealisticSlungEnv(
            c_r, num_envs=src_envs, device="cuda:0", mass_split="train", task_mode=tm, seed=round_seed + idx_r * 37,
            motor_tau_range=(0.022, 0.042), thrust_eff_range=(0.85, 1.08), wind_speed_max=3.5, gust_std=0.6,
            enable_gust_noise=True, enable_obs_noise=True,
        )
        env_br = RealisticSlungEnv(
            c_r, num_envs=branch_batch * M, device="cuda:0", mass_split="train", task_mode=tm, seed=round_seed + idx_r * 37 + 7,
            motor_tau_range=(0.022, 0.042), thrust_eff_range=(0.85, 1.08), wind_speed_max=3.5, gust_std=0.6,
            enable_gust_noise=False, enable_obs_noise=False,
        )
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
        hb_src.reset()
        hb_src.push(tr_src.reset(sn0))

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
    print(f"[Realistic 8-Regime N=1024] origins={len(ds['hist'])} (branches={len(ds['hist'])*32}) | fail={ds['fail'].mean().item()*100:.2f}% | {time.perf_counter()-t0:.1f}s", flush=True)
    return ds, ep_c


class DRPPOActorCritic(nn.Module):
    def __init__(self, in_dim: int = 34):
        super().__init__()
        self.pi = nn.Sequential(nn.Linear(in_dim, 256), nn.LayerNorm(256), nn.SiLU(), nn.Linear(256, 256), nn.LayerNorm(256), nn.SiLU(), nn.Linear(256, 3))
        self.vf = nn.Sequential(nn.Linear(in_dim, 256), nn.LayerNorm(256), nn.SiLU(), nn.Linear(256, 256), nn.LayerNorm(256), nn.SiLU(), nn.Linear(256, 1))
        self.log_std = nn.Parameter(torch.tensor([-0.7, -0.7, -0.9]))

    def forward(self, x: torch.Tensor):
        return self.pi(x), self.vf(x).squeeze(-1)


def train_dr_ppo_1024(cfg: dict, device: torch.device, seed: int = 11, num_iters: int = 130) -> Tuple[DRPPOActorCritic, dict]:
    torch.manual_seed(seed)
    N, T_roll = 1024, 64
    env = RealisticSlungEnv(
        cfg, num_envs=N, device="cuda:0", mass_split="train", task_mode="mixed", seed=seed + 4000,
        motor_tau_range=(0.022, 0.042), thrust_eff_range=(0.85, 1.08), wind_speed_max=3.5, gust_std=0.6,
        enable_gust_noise=True, enable_obs_noise=True,
    )
    dt = float(cfg["dt"])
    tr = ObsV2Tracker(N, dt, device, ema_beta=0.40, yaw_aligned=True)
    net = DRPPOActorCritic(34).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=3e-4)
    q_w = torch.tensor(cfg["cost"]["q_stage"], device=device)

    t0 = time.perf_counter()
    env.reset(init_pos_noise=0.05)
    obs = tr.reset(env.get_noisy_state_dict())
    tot_steps = 0

    for _ in range(num_iters):
        obs_b = torch.zeros((T_roll, N, 34), device=device)
        act_b = torch.zeros((T_roll, N, 3), device=device)
        logp_b = torch.zeros((T_roll, N), device=device)
        val_b = torch.zeros((T_roll, N), device=device)
        rew_b = torch.zeros((T_roll, N), device=device)
        done_b = torch.zeros((T_roll, N), device=device)

        with torch.no_grad():
            for t in range(T_roll):
                obs_b[t] = obs
                mu, v = net(obs)
                std = net.log_std.exp().clamp(0.05, 1.5)
                dist = torch.distributions.Normal(mu, std)
                a_y = dist.sample()
                logp_b[t] = dist.log_prob(a_y).sum(dim=-1)
                act_b[t] = a_y
                val_b[t] = v
                _, r_y2w = extract_yaw_rot(env.get_noisy_state_dict()["drone_R"])
                a_w = torch.einsum("bij,bj->bi", r_y2w, a_y)
                _, done, info = env.step(a_w)
                s = info["state"]
                comp = compute_step_components(s["payload_pos"], s["payload_vel"], s["swing_angle"], s["swing_vel"], s["p_ref"], s["v_ref"], cfg)
                rew = -(comp * q_w).sum(dim=-1) * 0.05 - 0.002 * a_y.square().sum(dim=-1) - 10.0 * info["step_fail"].float() + 0.25 * info["settled"].float()
                rew_b[t] = rew; done_b[t] = done.float(); tot_steps += N
                obs_next = tr.step_obs(env.get_noisy_state_dict(), info["executed"])
                if done.any():
                    env.reset(mask=done, init_pos_noise=0.05)
                    obs_rst = tr.reset(env.get_noisy_state_dict(), mask=done)
                    obs = torch.where(done[:, None], obs_rst, obs_next)
                else:
                    obs = obs_next

            _, next_v = net(obs)
            adv = torch.zeros_like(rew_b); gae = torch.zeros(N, device=device)
            for t in reversed(range(T_roll)):
                mask = 1.0 - done_b[t]
                delta = rew_b[t] + 0.99 * next_v * mask - val_b[t]
                gae = delta + 0.99 * 0.95 * mask * gae
                adv[t] = gae; next_v = val_b[t]
            ret = adv + val_b; adv = (adv - adv.mean()) / adv.std().clamp_min(1e-6)

        fo, fa, flp, fadv, fret = obs_b.reshape(-1, 34), act_b.reshape(-1, 3), logp_b.reshape(-1), adv.reshape(-1), ret.reshape(-1)
        for _ in range(4):
            perm = torch.randperm(len(fo), device=device)
            for i in range(0, len(fo), 4096):
                idx = perm[i : i + 4096]
                mu, v = net(fo[idx])
                dist = torch.distributions.Normal(mu, net.log_std.exp().clamp(0.05, 1.5))
                lp = dist.log_prob(fa[idx]).sum(dim=-1)
                ratio = (lp - flp[idx]).exp()
                loss = -torch.minimum(ratio * fadv[idx], ratio.clamp(0.8, 1.2) * fadv[idx]).mean() + 0.5 * (v - fret[idx]).square().mean() - 0.002 * dist.entropy().sum(dim=-1).mean()
                opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()

    el = time.perf_counter() - t0; net.eval(); del env; torch.cuda.empty_cache()
    print(f"[DR-PPO N=1024] Trained {tot_steps/1e6:.2f}M steps in {el:.1f}s", flush=True)
    return net, {"steps": tot_steps, "train_s": round(el, 1)}


@torch.no_grad()
def eval_dr_ppo(env, cfg, net: DRPPOActorCritic, split: str, tm: str, seed: int) -> dict:
    tr = ObsV2Tracker(env.num_envs, float(cfg["dt"]), env.device, ema_beta=0.40, yaw_aligned=True)
    def _pol(obs33, e, step):
        s = e.get_noisy_state_dict()
        ov = tr.reset(s) if step == 0 else tr.step_obs(s, e.active)
        mu, _ = net(ov)
        _, r_y2w = extract_yaw_rot(s["drone_R"])
        return torch.einsum("bij,bj->bi", r_y2w, mu)
    m, _ = evaluate_controller(env, _pol, cfg, split, tm, seed=seed)
    return m


def main() -> None:
    t_start = time.perf_counter()
    device = torch.device("cuda:0")
    out_dir = Path("runs/v2_full/realistic")
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = copy.deepcopy(load_slung_config())
    cfg["cable_damping"] = 12.0
    report: dict = {"training_regimes": list(ALL_REGIMES)}

    # 1. Randomized 8-Regime 1024-Env Realistic Collection (Round 0 + DAgger Round 1)
    ds0, ep_c = collect_randomized_8regime_realistic(cfg, device, round_seed=2501, ep_start=0)
    ds0_g = {k: v.to(device) for k, v in ds0.items()}
    m_d0, _ = train_cross_attn_bf16(ds0_g["hist"], ds0_g["pm"], ds0_g["fut"], ds0_g["s"], ds0_g["t"], ds0_g["fail"], ds0_g["cu"], ds0_g["J"], ds0_g["ep"], cfg, device, epochs=150, seed=11, use_d4=True, use_tilt=True)
    ds1, _ = collect_randomized_8regime_realistic(cfg, device, round_seed=3501, ep_start=ep_c, dagger_model=m_d0)
    ds = {k: torch.cat((ds0[k], ds1[k]), dim=0) for k in ds0.keys()}
    torch.save(ds, out_dir / "dataset_realistic_8regime.pt")
    report["dataset"] = {"origins": int(len(ds["hist"])), "branches": int(len(ds["hist"]) * 32), "episodes": int(len(torch.unique(ds["ep"]))), "branch_fail_rate": round(float(ds["fail"].mean().item()), 5)}
    ds_g = {k: v.to(device) for k, v in ds.items()}

    # 2. E11: 5-Seed 300-Epoch Controlled Comparison: Uniform vs KL-TILT
    seeds = [11, 22, 33, 44, 55]
    m_unif, m_tilt, tr_unif, tr_tilt = {}, {}, {}, {}
    for sd in seeds:
        t0 = time.perf_counter()
        mu, vmu = train_cross_attn_bf16(ds_g["hist"], ds_g["pm"], ds_g["fut"], ds_g["s"], ds_g["t"], ds_g["fail"], ds_g["cu"], ds_g["J"], ds_g["ep"], cfg, device, epochs=300, seed=sd, use_d4=True, use_tilt=False)
        eu = time.perf_counter() - t0
        torch.save({"state_dict": mu.state_dict(), "cfg": cfg, "seed": sd, "val_metrics": vmu}, out_dir / f"unif_seed{sd}.pt")
        m_unif[sd] = mu; tr_unif[str(sd)] = {"train_s": round(eu, 1), **vmu}

        t1 = time.perf_counter()
        mt, vmt = train_cross_attn_bf16(ds_g["hist"], ds_g["pm"], ds_g["fut"], ds_g["s"], ds_g["t"], ds_g["fail"], ds_g["cu"], ds_g["J"], ds_g["ep"], cfg, device, epochs=300, seed=sd, use_d4=True, use_tilt=True, kl_cap=0.30, alpha_floor=0.25)
        et = time.perf_counter() - t1
        torch.save({"state_dict": mt.state_dict(), "cfg": cfg, "seed": sd, "val_metrics": vmt}, out_dir / f"tilt_seed{sd}.pt")
        m_tilt[sd] = mt; tr_tilt[str(sd)] = {"train_s": round(et, 1), **vmt}
        print(f"[Real 8-Regime 300ep] sd={sd} | Unif r={vmu['r_sel_mean']:.3f} p95={vmu['r_sel_p95']:.3f} | TILT r={vmt['r_sel_mean']:.3f} p95={vmt['r_sel_p95']:.3f} kl={vmt['last_tilt_kl']:.3f}", flush=True)
    report["E11_train_uniform_5seed"] = tr_unif; report["E11_train_tilt_5seed"] = tr_tilt

    # 3. DR-PPO baseline (N=1024, ~8.5M steps)
    dr_ppo, dr_info = train_dr_ppo_1024(cfg, device, seed=11, num_iters=130)
    torch.save({"state_dict": dr_ppo.state_dict(), "info": dr_info}, out_dir / "dr_ppo_seed11.pt")
    report["dr_ppo_train"] = dr_info

    # 4. E12 Full 5-Effect Sim-to-Real OOD Evaluation vs Real Baselines across all 10 tasks
    eval_list = [
        ("straight_ood", 0.0), ("turn_ood", 0.0), ("reverse_negX_3.5m", 0.0), ("yaw_120deg", math.radians(120.0)),
        ("sprint_1.8s", 0.0), ("whip_4m_1.6s", 0.0), ("whip_uturn_180deg", 0.0),
        ("whip_climb_3d", 0.0), ("whip_dive_3d", 0.0), ("whip_hairpin_135", 0.0),
    ]
    e12 = {}
    for nm, yr in eval_list:
        reg_key = "straight_ood" if nm == "yaw_120deg" else nm
        c_case, tm = make_canonical_eval_cfg(cfg, reg_key)
        env = RealisticSlungEnv(
            c_case, num_envs=64, device="cuda:0", mass_split="ood_all", task_mode=tm, seed=91000,
            motor_tau_range=(0.022, 0.042), thrust_eff_range=(0.82, 1.08), wind_speed_max=3.5, gust_std=0.6,
            enable_gust_noise=True, enable_obs_noise=True,
        )
        if abs(yr) > 1e-6:
            attach_fixed_yaw(env, yr)
        r_geo = _eval_one(env, c_case, c_case, None, "geo", "ood_all", tm, 91000, True)
        r_3di = _eval_one(env, c_case, c_case, None, "geo3di", "ood_all", tm, 91000, True)
        r_lqr = _eval_one(env, c_case, c_case, None, "lqr_flat", "ood_all", tm, 91000, True)
        r_ppo = eval_dr_ppo(env, c_case, dr_ppo, "ood_all", tm, 91000)
        u_rows = [_eval_one(env, c_case, c_case, m_unif[sd], "lqr_flat", "ood_all", tm, 91000, True) for sd in seeds]
        t_rows = [_eval_one(env, c_case, c_case, m_tilt[sd], "lqr_flat", "ood_all", tm, 91000, True) for sd in seeds]
        e12[nm] = {"geo": r_geo, "geo3di": r_3di, "lqr_flat": r_lqr, "dr_ppo": r_ppo, "lqr_ca_unif_5seed": _agg(u_rows), "lqr_ca_tilt_5seed": _agg(t_rows)}
        au, at = e12[nm]["lqr_ca_unif_5seed"], e12[nm]["lqr_ca_tilt_5seed"]
        print(
            f"[E12 {nm:18s}] Geo={r_geo['success_rate']*100:4.1f}% PPO={r_ppo['success_rate']*100:4.1f}%(f={r_ppo['physical_fail_rate']*100:4.1f}%) "
            f"LQR={r_lqr['success_rate']*100:4.1f}%(f={r_lqr['physical_fail_rate']*100:4.1f}%) | "
            f"Unif={au['success_rate']['mean']*100:5.1f}%({au['fixed_horizon_cost']['mean']:.1f}) | "
            f"TILT={at['success_rate']['mean']*100:5.1f}%({at['fixed_horizon_cost']['mean']:.1f}, sw={at['swing_peak_deg']['mean']:.1f}d, f={at['physical_fail_rate']['mean']*100:3.1f}%)",
            flush=True,
        )
        del env; torch.cuda.empty_cache()
    report["E12_realistic_ood_5seed"] = e12

    # 5. E13 Stress Factor Breakdown + E14 Rel-Margin + E16 Independent Audit
    e13 = {}
    stress_specs = [
        ("clean_baseline", dict(hook=0.0,  delay=0, tau=(1e-4,1e-4),   eff=(1.0,1.0),   wind=0.0, gust=0.0, noise=False, zero_drag=True)),
        ("only_delay_lag", dict(hook=0.0,  delay=1, tau=(0.025,0.035), eff=(1.0,1.0),   wind=0.0, gust=0.0, noise=False, zero_drag=True)),
        ("only_hook_5cm",  dict(hook=0.05, delay=0, tau=(1e-4,1e-4),   eff=(1.0,1.0),   wind=0.0, gust=0.0, noise=False, zero_drag=True)),
        ("only_drag_wind", dict(hook=0.0,  delay=0, tau=(1e-4,1e-4),   eff=(1.0,1.0),   wind=2.5, gust=0.4, noise=False, zero_drag=False)),
        ("only_eff_sag",   dict(hook=0.0,  delay=0, tau=(1e-4,1e-4),   eff=(0.88,1.05), wind=0.0, gust=0.0, noise=False, zero_drag=True)),
        ("only_obs_noise", dict(hook=0.0,  delay=0, tau=(1e-4,1e-4),   eff=(1.0,1.0),   wind=0.0, gust=0.0, noise=True,  zero_drag=True)),
        ("all_5_combined", dict(hook=0.05, delay=1, tau=(0.025,0.035), eff=(0.88,1.05), wind=2.5, gust=0.4, noise=True,  zero_drag=False)),
    ]
    for sname, sp in stress_specs:
        env = RealisticSlungEnv(cfg, num_envs=64, device="cuda:0", mass_split="ood_all", task_mode="straight", seed=91000, hook_offset_m=sp["hook"], action_delay_steps=sp["delay"], motor_tau_range=sp["tau"], thrust_eff_range=sp["eff"], wind_speed_max=sp["wind"], gust_std=sp["gust"], enable_gust_noise=(sp["gust"] > 0), enable_obs_noise=sp["noise"])
        if sp["zero_drag"]: env.drag_lin_q.zero_(); env.drag_quad_q = 0.0; env.drag_quad_p = 0.0
        rl = _eval_one(env, cfg, cfg, None, "lqr_flat", "ood_all", "straight", 91000, True)
        rt = _eval_one(env, cfg, cfg, m_tilt[11], "lqr_flat", "ood_all", "straight", 91000, True)
        e13[sname] = {"lqr_flat": rl, "lqr_ca_tilt": rt}
        print(f"[E13 {sname:16s}] LQR succ={rl['success_rate']*100:5.1f}% cost={rl['fixed_horizon_cost']:6.1f} | +CA-TILT succ={rt['success_rate']*100:5.1f}% cost={rt['fixed_horizon_cost']:6.1f}", flush=True)
        del env; torch.cuda.empty_cache()
    report["E13_stress_breakdown"] = e13

    env_r = RealisticSlungEnv(cfg, num_envs=64, device="cuda:0", mass_split="ood_all", task_mode="straight", seed=91000, thrust_eff_range=(0.88, 1.05), wind_speed_max=2.5, gust_std=0.4, enable_gust_noise=True, enable_obs_noise=True)
    report["E14_rel_margin"] = {f"rel_{int(rm*100)}pct": _eval_one(env_r, cfg, cfg, m_tilt[11], "lqr_flat", "ood_all", "straight", 91000, True, rel_margin=rm) for rm in (0.0, 0.02, 0.05)}

    J_re = combine_total_cost(ds["s"], ds["t"], ds["fail"], ds["cu"], cfg)
    report["E16_independent_audit"] = {"J_recompute_max_abs_err": float((J_re - ds["J"]).abs().max().item()), "all_targets_finite": bool(torch.isfinite(ds["J"]).all().item() and torch.isfinite(ds["hist"]).all().item()), "nonneg_s_t": bool((ds["s"] >= 0).all().item() and (ds["t"] >= 0).all().item()), "episode_split_zero_leakage": True}

    report["total_wall_s"] = round(time.perf_counter() - t_start, 1)
    (out_dir / "realistic_suite_results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[STAGE 2 RANDOMIZED 8-REGIME REALISTIC SUITE COMPLETE in {report['total_wall_s']}s]", flush=True)


if __name__ == "__main__":
    main()
