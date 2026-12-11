"""Stage 1 Full Randomized 8-Regime Clean Suite (E15, E2, E3, E5, E6, E7-E9 + Whip-Toss) under runs/v2_full/clean/.

Trains ONE unified CrossAttnSequenceValueNet (5 seeds x 300 epochs, bf16 + D4 + KL-TILT)
from randomized 8-regime (R1-R8) 1024-env Genesis rollouts (Round 0 + DAgger Round 1),
with per-wave geometry/timing randomization and per-env initial swing/velocity randomization.
Directly compares head-to-head against real baseline controllers (Geometric, Geo3DI, Flat3DI,
NominalLQRFlatness) across standard transport, zero-shot reverse/yaw, 1.8s sprint, 4m/1.6s whip-toss,
180 deg whip U-turn, 3D climb/dive whip, 135 deg conical hairpin, and zero-shot Pareto shaping.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import random
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch

from envs.slung_load import SlungLoadEnv, load_slung_config
from envs.slung_load_realistic import attach_fixed_yaw
from mbrl.minimal_v2 import (
    CrossAttnSequenceValueNet,
    MinimalResidualMPPI,
    NominalLQRFlatnessController,
    ObsV2Tracker,
    apply_d4,
    build_residual_future_tokens,
    extract_yaw_rot,
    fit_scaler_d4,
    solve_nominal_slung_lqr,
    train_cross_attn_bf16,
)
from mbrl.scenarios import (
    ALL_REGIMES,
    make_canonical_eval_cfg,
    make_randomized_regime_cfg,
    randomize_initial_slung_state,
)
from mbrl.seq_value import HistoryBuffer, SequenceValueNet, compute_value_loss
from mbrl.slung_control import (
    KnotDecoder,
    combine_total_cost,
    compute_action_cost,
    compute_branch_labels,
    compute_step_components,
)
from slung_v2_cli import _eval_one


def _sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _agg(rows: List[dict], keys: Tuple[str, ...] = ("success_rate", "fixed_horizon_cost", "settle_time_s", "payload_rmse_m", "swing_peak_deg", "swing_terminal_rms_deg", "physical_fail_rate", "slack_time_s")) -> dict:
    out = {}
    for k in keys:
        vals = [float(r[k]) for r in rows if k in r and math.isfinite(float(r[k]))]
        if vals:
            out[k] = {"mean": round(float(np.mean(vals)), 4), "std": round(float(np.std(vals)), 4), "per_seed": [round(v, 4) for v in vals]}
    return out


@torch.no_grad()
def collect_randomized_8regime_clean(cfg: dict, device: torch.device, round_seed: int, ep_start: int = 0, dagger_model=None) -> Tuple[dict, int]:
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
        env_src = SlungLoadEnv(c_r, num_envs=src_envs, device="cuda:0", mass_split="train", task_mode=tm, seed=round_seed + idx_r * 37)
        env_br = SlungLoadEnv(c_r, num_envs=branch_batch * M, device="cuda:0", mass_split="train", task_mode=tm, seed=round_seed + idx_r * 37 + 7)
        attach_fixed_yaw(env_src, yaw_w)
        attach_fixed_yaw(env_br, yaw_w)

        fb_src = NominalLQRFlatnessController(src_envs, c_r, device)
        fb_br = NominalLQRFlatnessController(branch_batch * M, c_r, device)
        tr_src = ObsV2Tracker(src_envs, dt, device, ema_beta=1.0, yaw_aligned=True)
        hb_src = HistoryBuffer(src_envs, L, 34, device)

        env_src.reset(init_pos_noise=0.15)
        randomize_initial_slung_state(env_src, reg, gen)
        fb_src.reset()
        sn0 = env_src.get_state_dict()
        hb_src.reset()
        hb_src.push(tr_src.reset(sn0))

        ep_ids = torch.arange(ep_c, ep_c + src_envs, dtype=torch.long)
        ep_c += src_envs
        max_T = int(env_src.max_steps.max().item())
        origin_steps = set(range(8, max_T - H - 5, 20))
        pending = []
        exp_res = torch.zeros((src_envs, 3), device=device)

        for step in range(max_T - H):
            sn = env_src.get_state_dict()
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
            hb_src.push(tr_src.step_obs(info["state"], info["executed"]))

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
    print(f"[Clean 8-Regime N=1024] origins={len(ds['hist'])} (branches={len(ds['hist'])*32}) | fail={ds['fail'].mean().item()*100:.2f}% | {time.perf_counter()-t0:.1f}s", flush=True)
    return ds, ep_c


def train_baseline_arch_e3(arch: str, lam_diff: float, ds_g: dict, tr_idx: torch.Tensor, va_idx: torch.Tensor, cfg: dict, device: torch.device, epochs: int = 300, seed: int = 11, use_d4: bool = True) -> dict:
    torch.manual_seed(seed)
    L, K = ds_g["hist"].shape[1], ds_g["fut"].shape[2]
    model = SequenceValueNet(arch, 34, 16, L, K).to(device)
    fit_scaler_d4(
        model.scaler, ds_g["hist"][tr_idx], ds_g["pm"][tr_idx], ds_g["fut"][tr_idx],
        ds_g["s"][tr_idx], ds_g["t"][tr_idx], ds_g["J"][tr_idx] - ds_g["cu"][tr_idx],
        ds_g["J"][tr_idx], ds_g["fail"][tr_idx], use_d4=use_d4,
    )
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    aug_gen = torch.Generator(device=device).manual_seed(seed + 999)
    samp_gen = torch.Generator(device=device).manual_seed(seed + 2025)
    best_r, best_m = 1e18, {}
    t0 = time.perf_counter()

    for _ in range(epochs):
        model.train()
        perm = tr_idx[torch.randperm(len(tr_idx), device=device, generator=samp_gen)]
        for i in range(0, len(perm), 64):
            b = perm[i : i + 64]
            hb, fb = ds_g["hist"][b], ds_g["fut"][b]
            if use_d4:
                g = torch.randint(0, 8, (len(b),), device=device, generator=aug_gen)
                hb, fb = apply_d4(hb, fb, g)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                pred = model(hb, ds_g["pm"][b], fb, ds_g["cu"][b], cfg)
                loss, _ = compute_value_loss(
                    pred, ds_g["s"][b], ds_g["t"][b], ds_g["fail"][b], ds_g["J"][b], ds_g["cu"][b],
                    model.scaler, arch, lambda_diff=lam_diff, cost_weighted_cfg=cfg,
                )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

        model.eval()
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            jh = torch.cat([model(ds_g["hist"][va_idx[i:i+64]], ds_g["pm"][va_idx[i:i+64]], ds_g["fut"][va_idx[i:i+64]], ds_g["cu"][va_idx[i:i+64]], cfg)["J_hat"].float().cpu() for i in range(0, len(va_idx), 64)])
            jv = ds_g["J"][va_idx].cpu()
            jb = jv.min(dim=-1).values
            sel = jh.argmin(dim=-1)
            rv = jv[torch.arange(len(sel)), sel] - jb
            r_mean = rv.mean().item()
            if r_mean < best_r:
                best_r = r_mean
                best_m = {
                    "r_sel_mean": round(r_mean, 4),
                    "r_sel_p95": round(torch.quantile(rv, 0.95).item(), 4),
                    "near_opt_rate": round((rv <= 0.05 * jb.clamp_min(1.0)).float().mean().item(), 4),
                    "params": sum(p.numel() for p in model.parameters()),
                    "train_s": round(time.perf_counter() - t0, 1),
                }
    return best_m


@torch.no_grad()
def bench_e15(cfg: dict, device: torch.device) -> dict:
    out = {"inference_ms": {}, "genesis_tps": {}}
    m_ca = CrossAttnSequenceValueNet(34, 16, 32, 6).to(device).eval()
    m_cat = SequenceValueNet("hist_tf_decomp", 34, 16, 32, 6).to(device).eval()
    out["params"] = {"CrossAttn": sum(p.numel() for p in m_ca.parameters()), "ConcatTF": sum(p.numel() for p in m_cat.parameters())}
    for B in (1, 16, 64, 256):
        h = torch.randn((B, 32, 34), device=device); pm = torch.zeros((B, 32), dtype=torch.bool, device=device)
        f64 = torch.randn((B, 64, 6, 16), device=device); c64 = torch.rand((B, 64), device=device)
        f1 = torch.randn((B, 1, 6, 16), device=device); c1 = torch.rand((B, 1), device=device)
        def _time(fn, bf16=False):
            for _ in range(8):
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=bf16): fn()
            torch.cuda.synchronize(); t0 = time.perf_counter()
            for _ in range(60):
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=bf16): fn()
            torch.cuda.synchronize(); return round((time.perf_counter() - t0) / 60.0 * 1000.0, 3)
        def _run_ca():
            kv, vm = m_ca.encode_history(h, pm); m_ca.score_from_cache(kv, vm, f64, c64, cfg); m_ca.score_from_cache(kv, vm, f1, c1, cfg)
        def _run_cat():
            m_cat(h, pm, f64, c64, cfg); m_cat(h, pm, f1, c1, cfg)
        t_cat, t_ca32, t_cabf = _time(_run_cat, False), _time(_run_ca, False), _time(_run_ca, True)
        out["inference_ms"][f"B={B}"] = {"concat_fp32_ms": t_cat, "cross_attn_fp32_ms": t_ca32, "cross_attn_bf16_ms": t_cabf, "speedup_fp32": round(t_cat/max(t_ca32,1e-6),2), "speedup_bf16": round(t_cat/max(t_cabf,1e-6),2)}
    for N in (64, 256, 1024):
        torch.cuda.reset_peak_memory_stats(device)
        env = SlungLoadEnv(cfg, num_envs=N, device="cuda:0", mass_split="train", task_mode="straight", seed=1)
        env.reset(); ctrl = NominalLQRFlatnessController(N, cfg, device)
        for _ in range(5): env.step(ctrl.act(env.get_state_dict()))
        torch.cuda.synchronize(); t0 = time.perf_counter()
        for _ in range(50): env.step(ctrl.act(env.get_state_dict()))
        torch.cuda.synchronize(); dt_s = time.perf_counter() - t0
        out["genesis_tps"][f"N={N}"] = {"env_steps_per_s": round(50 * N / dt_s, 1), "peak_vram_mb": round(torch.cuda.max_memory_allocated(device) / (1024**2), 1)}
        del env; torch.cuda.empty_cache()
    print("[E15 Compute]", json.dumps(out, indent=2), flush=True)
    return out


def main() -> None:
    t_start = time.perf_counter()
    device = torch.device("cuda:0")
    out_dir = Path("runs/v2_full/clean")
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = copy.deepcopy(load_slung_config())
    cfg["cable_damping"] = 12.0

    report: dict = {
        "protocol_hashes": {"configs/slung_load.json": _sha256(Path("configs/slung_load.json")), "docs/ACCEPTANCE.md": _sha256(Path("docs/ACCEPTANCE.md"))},
        "training_regimes": list(ALL_REGIMES),
        "lqr_gains": solve_nominal_slung_lqr(cfg),
    }
    report["E15_compute"] = bench_e15(cfg, device)

    # 1. Randomized 8-Regime Clean 1024-Env Collection (Round 0 + DAgger Round 1)
    ds0, ep_c = collect_randomized_8regime_clean(cfg, device, round_seed=501, ep_start=0)
    ds0_g = {k: v.to(device) for k, v in ds0.items()}
    m_d0, _ = train_cross_attn_bf16(ds0_g["hist"], ds0_g["pm"], ds0_g["fut"], ds0_g["s"], ds0_g["t"], ds0_g["fail"], ds0_g["cu"], ds0_g["J"], ds0_g["ep"], cfg, device, epochs=120, seed=11, use_d4=True, use_tilt=True)
    ds1, _ = collect_randomized_8regime_clean(cfg, device, round_seed=1501, ep_start=ep_c, dagger_model=m_d0)
    ds = {k: torch.cat((ds0[k], ds1[k]), dim=0) for k in ds0.keys()}
    torch.save(ds, out_dir / "dataset_clean_8regime.pt")
    report["dataset"] = {"origins": int(len(ds["hist"])), "branches": int(len(ds["hist"]) * 32), "episodes": int(len(torch.unique(ds["ep"]))), "branch_fail_rate": round(float(ds["fail"].mean().item()), 5)}
    ds_g = {k: v.to(device) for k, v in ds.items()}

    ue = torch.unique(ds_g["ep"])
    pe = ue[torch.randperm(len(ue), generator=torch.Generator().manual_seed(11 + 77)).to(device)]
    tr_e = set(pe[: int(0.85 * len(pe))].cpu().tolist())
    m_tr = torch.tensor([int(e) in tr_e for e in ds_g["ep"].cpu().tolist()], device=device, dtype=torch.bool)
    tr_idx, va_idx = m_tr.nonzero(as_tuple=False).squeeze(-1), (~m_tr).nonzero(as_tuple=False).squeeze(-1)
    assert len(set(ds_g["ep"][tr_idx].cpu().tolist()) & set(ds_g["ep"][va_idx].cpu().tolist())) == 0

    # 2. 5-Seed 300-Epoch Unified Clean Training (CrossAttn + D4 + KL-TILT)
    seeds = [11, 22, 33, 44, 55]
    models: Dict[int, CrossAttnSequenceValueNet] = {}
    train_summary = {}
    for sd in seeds:
        t0 = time.perf_counter()
        m, vm = train_cross_attn_bf16(ds_g["hist"], ds_g["pm"], ds_g["fut"], ds_g["s"], ds_g["t"], ds_g["fail"], ds_g["cu"], ds_g["J"], ds_g["ep"], cfg, device, epochs=300, seed=sd, use_d4=True, use_tilt=True)
        el = time.perf_counter() - t0
        torch.save({"state_dict": m.state_dict(), "cfg": cfg, "seed": sd, "val_metrics": vm}, out_dir / f"seed{sd}.pt")
        models[sd] = m
        train_summary[str(sd)] = {"train_s": round(el, 1), **vm}
        print(f"[Clean 8-Regime 300ep TILT] seed={sd} r_sel={vm['r_sel_mean']:.3f} p95={vm['r_sel_p95']:.3f} near={vm['near_opt_rate']*100:.1f}% kl={vm['last_tilt_kl']:.3f} ({el:.1f}s)", flush=True)
    report["train_5seed"] = train_summary

    # 3. E3 Offline Architecture & Loss Ablations (seed 11, identical split)
    e3 = {}
    for label, arch, ld in [("A_state_scalar", "state_scalar", 0.0), ("B_hist_mlp_scalar", "hist_mlp_scalar", 0.0), ("C_hist_tf_scalar", "hist_tf_scalar", 0.0), ("D_hist_tf_decomp_nodiff", "hist_tf_decomp", 0.0), ("E_hist_tf_decomp_diff", "hist_tf_decomp", 0.5)]:
        e3[label] = train_baseline_arch_e3(arch, ld, ds_g, tr_idx, va_idx, cfg, device, epochs=300, seed=11, use_d4=True)
        print(f"[E3 {label:24s}] r_sel={e3[label]['r_sel_mean']:.4f} near={e3[label]['near_opt_rate']*100:.1f}%", flush=True)
    _, vm_nod4 = train_cross_attn_bf16(ds_g["hist"], ds_g["pm"], ds_g["fut"], ds_g["s"], ds_g["t"], ds_g["fail"], ds_g["cu"], ds_g["J"], ds_g["ep"], cfg, device, epochs=300, seed=11, use_d4=False, use_tilt=False)
    _, vm_unif = train_cross_attn_bf16(ds_g["hist"], ds_g["pm"], ds_g["fut"], ds_g["s"], ds_g["t"], ds_g["fail"], ds_g["cu"], ds_g["J"], ds_g["ep"], cfg, device, epochs=300, seed=11, use_d4=True, use_tilt=False)
    e3["CrossAttn_noD4_Unif"] = vm_nod4; e3["CrossAttn_D4_Unif"] = vm_unif; e3["CrossAttn_D4_TILT"] = train_summary["11"]
    report["E3_offline_ablations"] = e3

    # 4. E2 + E5 + E7 + E8 Head-to-Head Closed-Loop OOD vs Real Baselines across ALL Canonical + Whip Tasks
    eval_list = [
        ("straight_ood", 0.0), ("turn_ood", 0.0), ("reverse_negX_3.5m", 0.0), ("lateral_posY_3.5m", 0.0),
        ("diag_4.95m", 0.0), ("yaw_120deg", math.radians(120.0)), ("sprint_1.8s", 0.0),
        ("whip_4m_1.6s", 0.0), ("whip_uturn_180deg", 0.0), ("whip_climb_3d", 0.0), ("whip_dive_3d", 0.0), ("whip_hairpin_135", 0.0),
    ]
    e_cl = {}
    for nm, yr in eval_list:
        reg_key = "straight_ood" if nm == "yaw_120deg" else nm
        c_case, tm = make_canonical_eval_cfg(cfg, reg_key)
        env = SlungLoadEnv(c_case, num_envs=64, device="cuda:0", mass_split="ood_all", task_mode=tm, seed=91000)
        if abs(yr) > 1e-6:
            attach_fixed_yaw(env, yr)
        row = {}
        for ch in (("geo", "geo3di", "flat3di", "lqr_flat") if nm in ("straight_ood", "turn_ood") else ("geo", "lqr_flat")):
            row[ch] = _eval_one(env, c_case, c_case, None, ch, "ood_all", tm, 91000, False)
        s_rows = [_eval_one(env, c_case, c_case, models[sd], "lqr_flat", "ood_all", tm, 91000, False) for sd in seeds]
        row["lqr_ca_tilt_5seed"] = _agg(s_rows)
        e_cl[nm] = row
        ag = row["lqr_ca_tilt_5seed"]
        print(
            f"[Clean OOD {nm:18s}] Geo={row['geo']['success_rate']*100:5.1f}%({row['geo']['fixed_horizon_cost']:6.1f}) "
            f"LQR={row['lqr_flat']['success_rate']*100:5.1f}%({row['lqr_flat']['fixed_horizon_cost']:6.1f}) | "
            f"LQR+CA(5s)={ag['success_rate']['mean']*100:5.1f}%({ag['fixed_horizon_cost']['mean']:6.1f}+-{ag['fixed_horizon_cost']['std']:4.1f}, sw={ag['swing_peak_deg']['mean']:.1f}d, f={ag['physical_fail_rate']['mean']*100:3.1f}%)",
            flush=True,
        )
        del env; torch.cuda.empty_cache()
    report["E2_E5_E7_E8_clean_ood"] = e_cl

    # 5. E6 Terminal Mechanism Ablation + E9 Zero-Shot Pareto (seed 11)
    e6, e9 = {}, {}
    cfg_nt = copy.deepcopy(cfg); cfg_nt["cost"]["lambda_terminal"] = 0.0
    for tm in ("straight", "turn"):
        env = SlungLoadEnv(cfg, num_envs=64, device="cuda:0", mass_split="ood_all", task_mode=tm, seed=91000)
        rows_nt = [_eval_one(env, cfg, cfg_nt, models[sd], "lqr_flat", "ood_all", tm, 91000, False) for sd in seeds]
        e6[f"{tm}_ood"] = {"lamT_1": e_cl[f"{tm}_ood"]["lqr_ca_tilt_5seed"], "lamT_0": _agg(rows_nt)}
        e9[tm] = {}
        for mult in (1.0, 2.0, 4.0, 8.0, 12.0):
            c_sw = copy.deepcopy(cfg); c_sw["cost"]["q_stage"][2] *= mult; c_sw["cost"]["p_terminal"][2] *= mult
            mp = _eval_one(env, cfg, c_sw, models[11], "lqr_flat", "ood_all", tm, 91000, False, rel_margin=0.02)
            e9[tm][f"w_sw_{mult:.0f}x"] = {"success_rate": round(mp["success_rate"], 4), "swing_peak_deg": round(mp["swing_peak_deg"], 3), "fixed_horizon_cost": round(mp["fixed_horizon_cost"], 2), "fail_rate": round(mp["physical_fail_rate"], 4)}
        del env; torch.cuda.empty_cache()
    report["E6_terminal_ablation"] = e6
    report["E9_zero_shot_pareto"] = e9

    report["total_wall_s"] = round(time.perf_counter() - t_start, 1)
    (out_dir / "clean_suite_results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[STAGE 1 RANDOMIZED 8-REGIME CLEAN SUITE COMPLETE in {report['total_wall_s']}s]", flush=True)


if __name__ == "__main__":
    main()
