"""Unified Minimal v2.1 CLI: collect, train (multi-seed bf16 + D4), evaluate full verification suite, and bench.

Usage examples:
  PYTHONPATH=. python slung_v2_cli.py collect --output runs/v2_clean --waves 4 --chassis geo3di
  PYTHONPATH=. python slung_v2_cli.py collect --output runs/v2_real --waves 4 --chassis geo3di --realistic
  PYTHONPATH=. python slung_v2_cli.py train --dataset runs/v2_real/dataset.pt --output runs/v2_real_models --seeds 11 22 33 44 55
  PYTHONPATH=. python slung_v2_cli.py eval --ckpt runs/v2_real_models/seed11.pt --output runs/v2_real_eval --chassis geo3di --realistic --full-suite
  PYTHONPATH=. python slung_v2_cli.py bench
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import time
from pathlib import Path
from typing import Dict, Optional, Tuple

import torch

from envs.slung_load import SlungLoadEnv, load_slung_config
from envs.slung_load_realistic import RealisticSlungEnv, attach_fixed_yaw
from mbrl.minimal_v2 import (
    CrossAttnSequenceValueNet,
    FlatnessGeometric3DIController,
    Geometric3DIController,
    MinimalResidualMPPI,
    NominalLQRFlatnessController,
    ObsV2Tracker,
    build_residual_future_tokens,
    extract_yaw_rot,
    train_cross_attn_bf16,
)
from mbrl.seq_value import HistoryBuffer
from mbrl.slung_control import (
    GeometricSlungController,
    KnotDecoder,
    compute_action_cost,
    compute_branch_labels,
    compute_step_components,
)
from slung_pipeline import evaluate_controller


def _make_chassis(name: str, num_envs: int, cfg: dict, device: torch.device):
    if name == "geo":
        return GeometricSlungController(num_envs, cfg, device)
    if name == "geo3di":
        return Geometric3DIController(num_envs, cfg, device)
    if name == "flat3di":
        return FlatnessGeometric3DIController(num_envs, cfg, device)
    if name == "lqr_flat":
        return NominalLQRFlatnessController(num_envs, cfg, device)
    raise ValueError(f"Unknown chassis: {name}")


def _make_env(cfg: dict, num_envs: int, realistic: bool, mass_split: str, task_mode: str, seed: int, ood_eff: bool = False):
    if realistic:
        return RealisticSlungEnv(
            cfg,
            num_envs=num_envs,
            device="cuda:0",
            mass_split=mass_split,
            task_mode=task_mode,
            seed=seed,
            thrust_eff_range=(0.88, 1.05) if ood_eff else (0.90, 1.05),
            wind_speed_max=2.5,
            gust_std=0.4,
            enable_gust_noise=True,
            enable_obs_noise=True,
        )
    c = copy.deepcopy(cfg)
    c["cable_damping"] = 12.0
    return SlungLoadEnv(c, num_envs=num_envs, device="cuda:0", mass_split=mass_split, task_mode=task_mode, seed=seed)


@torch.no_grad()
def cmd_collect(args) -> None:
    cfg = copy.deepcopy(load_slung_config(args.config))
    cfg["cable_damping"] = 12.0
    device = torch.device("cuda:0")
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    decoder = KnotDecoder(cfg, device)
    K, H, L, dt = decoder.num_knots, decoder.horizon, int(cfg["history_len"]), float(cfg["dt"])
    knot_idx = decoder.knot_indices
    M = 32
    src_envs = int(args.source_envs)
    branch_batch = int(args.branch_batch)  # branch_batch * 32 parallel Genesis envs (default 32*32 = 1024)

    env_src = _make_env(cfg, src_envs, args.realistic, "train", "mixed", args.seed, ood_eff=False)
    if args.realistic:
        env_br = RealisticSlungEnv(
            cfg, num_envs=branch_batch * M, device="cuda:0", mass_split="train", task_mode="mixed",
            seed=args.seed + 7, enable_gust_noise=False, enable_obs_noise=False,
        )
    else:
        env_br = SlungLoadEnv(cfg, num_envs=branch_batch * M, device="cuda:0", mass_split="train", task_mode="mixed", seed=args.seed + 7)

    fb_src = _make_chassis(args.chassis, src_envs, cfg, device)
    fb_br = _make_chassis(args.chassis, branch_batch * M, cfg, device)
    ema_beta = 0.40 if args.realistic else 1.0
    tr_src = ObsV2Tracker(src_envs, dt, device, ema_beta=ema_beta, yaw_aligned=True)
    hb_src = HistoryBuffer(src_envs, L, ObsV2Tracker.obs_dim, device)

    dagger_model = None
    mppi_d = None
    if args.dagger_ckpt:
        dagger_model = CrossAttnSequenceValueNet(34, 16, L, K).to(device)
        dagger_model.load_state_dict(torch.load(args.dagger_ckpt, map_location=device, weights_only=False)["state_dict"])
        dagger_model.eval()
        mppi_d = MinimalResidualMPPI(cfg, decoder, device, noise_std=(1.1, 1.1, 0.8), noise_clip=2.5, temperature=0.50, num_samples=64)

    idx_t = knot_idx.float() * dt
    cov = torch.exp(-(idx_t[:, None] - idx_t[None, :]).abs() / float(cfg["mppi"]["corr_tau_s"])) + 1e-4 * torch.eye(K, device=device)
    L_time = torch.linalg.cholesky(cov)
    gen = torch.Generator(device=device).manual_seed(args.seed + 12345)

    all_h, all_pm, all_r, all_dp, all_dR, all_dk = [], [], [], [], [], []
    all_s, all_t, all_f, all_cu, all_J, all_ep = [], [], [], [], [], []
    ep_c = 0
    t0 = time.perf_counter()

    for wave in range(args.waves):
        env_src.generator.manual_seed(args.seed + 1000 + wave)
        env_src.reset(init_pos_noise=0.05 if wave % 2 == 1 else 0.0)
        fb_src.reset()
        sn0 = env_src.get_noisy_state_dict() if args.realistic else env_src.get_state_dict()
        ov = tr_src.reset(sn0)
        hb_src.reset()
        hb_src.push(ov)

        ep_ids = torch.arange(ep_c, ep_c + src_envs, dtype=torch.long)
        ep_c += src_envs
        max_T = int(env_src.max_steps.max().item())
        origin_steps = set(range(10, max_T - H - 5, 22))
        pending = []
        exp_res = torch.zeros((src_envs, 3), device=device)

        for step in range(max_T - H):
            sn = env_src.get_noisy_state_dict() if args.realistic else env_src.get_state_dict()
            rp_c = env_src.get_ref_preview(knot_idx)
            if step in origin_steps:
                h_c, pm_c = hb_src.get()
                st_f = env_src.get_full_state()
                for ei in range(src_envs):
                    if not env_src.active[ei] or env_src.failed[ei] or step >= int(env_src.max_steps[ei].item()) - H:
                        continue
                    rec = {
                        "st": {k: v[ei].clone() for k, v in st_f.items()},
                        "h": h_c[ei].clone(),
                        "pm": pm_c[ei].clone(),
                        "rp": rp_c[ei].clone(),
                        "dp": sn["drone_pos"][ei].clone(),
                        "dR": sn["drone_R"][ei].clone(),
                        "ep": int(ep_ids[ei].item()),
                    }
                    if args.chassis == "geo":
                        rec["fb_st"] = fb_src.e_iz[ei].clone()
                    elif args.chassis == "flat3di":
                        rec["fb_st"] = (fb_src.e_i[ei].clone(), fb_src.prev_a_ref[ei].clone(), fb_src.has_prev[ei].clone())
                    elif args.chassis == "lqr_flat":
                        rec["fb_st"] = (fb_src.e_i[ei].clone(), fb_src.a_hat[ei].clone(), fb_src.prev_a_ref[ei].clone(), fb_src.has_prev[ei].clone())
                    else:
                        rec["fb_st"] = fb_src.e_i[ei].clone()
                    pending.append(rec)

            a_fb = fb_src.act(sn)
            if dagger_model is not None:
                h_c, pm_c = hb_src.get()
                kv, vm = dagger_model.encode_history(h_c, pm_c)
                dp_o, dR_o = sn["drone_pos"], sn["drone_R"]
                def _sc_d(dkc, dUc):
                    ft = build_residual_future_tokens(dkc, rp_c, dp_o, knot_idx, dt, drone_R=dR_o)
                    cu = compute_action_cost(dUc, torch.zeros((src_envs, dUc.shape[1], 3), device=device), cfg)
                    return dagger_model.score_from_cache(kv, vm, ft, cu, cfg)["J_hat"]
                da_y, _ = mppi_d.select(src_envs, _sc_d, generator=gen, use_zero_anchor=True)
                _, r_y2w = extract_yaw_rot(dR_o)
                a_step = a_fb + torch.einsum("bij,bj->bi", r_y2w, da_y)
                if wave % 2 == 1:
                    a_step = a_step + 0.25 * torch.randn((src_envs, 3), device=device, generator=gen)
            elif wave % 2 == 1:
                exp_res = 0.85 * exp_res + 0.40 * torch.randn((src_envs, 3), device=device, generator=gen)
                a_step = a_fb + exp_res.clamp(-1.8, 1.8)
            else:
                a_step = a_fb
            _, _, info = env_src.step(a_step)
            sn_next = env_src.get_noisy_state_dict() if args.realistic else info["state"]
            hb_src.push(tr_src.step_obs(sn_next, info["executed"]))

        for b0 in range(0, len(pending), branch_batch):
            chunk = pending[b0 : b0 + branch_batch]
            B_c = len(chunk)
            if B_c == 0:
                continue
            chunk_pad = chunk + [chunk[-1]] * (branch_batch - B_c)
            br_st = {}
            for k in chunk_pad[0]["st"].keys():
                s_st = torch.stack([c["st"][k] for c in chunk_pad], dim=0)
                br_st[k] = s_st.unsqueeze(1).expand(branch_batch, M, *s_st.shape[1:]).reshape(branch_batch * M, *s_st.shape[1:]).clone()
            env_br.set_full_state(br_st)
            if args.chassis == "geo":
                fb_st = torch.stack([c["fb_st"] for c in chunk_pad], dim=0)
                fb_br.e_iz.copy_(fb_st[:, None].expand(branch_batch, M).reshape(branch_batch * M))
            elif args.chassis == "flat3di":
                ei_s = torch.stack([c["fb_st"][0] for c in chunk_pad], dim=0)
                pa_s = torch.stack([c["fb_st"][1] for c in chunk_pad], dim=0)
                hp_s = torch.stack([c["fb_st"][2] for c in chunk_pad], dim=0)
                fb_br.e_i.copy_(ei_s[:, None, :].expand(branch_batch, M, 3).reshape(branch_batch * M, 3))
                fb_br.prev_a_ref.copy_(pa_s[:, None, :].expand(branch_batch, M, 3).reshape(branch_batch * M, 3))
                fb_br.has_prev.copy_(hp_s[:, None].expand(branch_batch, M).reshape(branch_batch * M))
            elif args.chassis == "lqr_flat":
                ei_s = torch.stack([c["fb_st"][0] for c in chunk_pad], dim=0)
                ah_s = torch.stack([c["fb_st"][1] for c in chunk_pad], dim=0)
                pa_s = torch.stack([c["fb_st"][2] for c in chunk_pad], dim=0)
                hp_s = torch.stack([c["fb_st"][3] for c in chunk_pad], dim=0)
                fb_br.e_i.copy_(ei_s[:, None, :].expand(branch_batch, M, 3).reshape(branch_batch * M, 3))
                fb_br.a_hat.copy_(ah_s[:, None, :].expand(branch_batch, M, 3).reshape(branch_batch * M, 3))
                fb_br.prev_a_ref.copy_(pa_s[:, None, :].expand(branch_batch, M, 3).reshape(branch_batch * M, 3))
                fb_br.has_prev.copy_(hp_s[:, None].expand(branch_batch, M).reshape(branch_batch * M))
            else:
                fb_st = torch.stack([c["fb_st"] for c in chunk_pad], dim=0)
                fb_br.e_i.copy_(fb_st[:, None, :].expand(branch_batch, M, 3).reshape(branch_batch * M, 3))

            eps = torch.randn((branch_batch, M, K, 3), device=device, generator=gen)
            corr = torch.einsum("kl,bmld->bmkd", L_time, eps)
            dk = torch.zeros((branch_batch, M, K, 3), device=device)
            dk[:, 1:16] = (corr[:, 1:16] * 0.50).clamp(-1.4, 1.4)
            dk[:, 16:24] = (corr[:, 16:24] * 1.25).clamp(-2.6, 2.6)
            dk[:, 24:32] = (corr[:, 24:32] * 2.00).clamp(-3.5, 3.5)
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
                sc_b[:, h, :] = compute_step_components(s["payload_pos"], s["payload_vel"], s["swing_angle"], s["swing_vel"], s["p_ref"], s["v_ref"], cfg)
                sf_b[:, h] = info["failed"]

            sc_b = sc_b.reshape(branch_batch, M, H, 4)[:B_c]
            sf_b = sf_b.reshape(branch_batch, M, H)[:B_c]
            lab = compute_branch_labels(sc_b, sf_b, dU_yaw[:B_c], torch.zeros((B_c, M, 3), device=device), cfg)

            all_h.append(torch.stack([c["h"] for c in chunk], dim=0).cpu())
            all_pm.append(torch.stack([c["pm"] for c in chunk], dim=0).cpu())
            all_r.append(torch.stack([c["rp"] for c in chunk], dim=0).cpu())
            all_dp.append(torch.stack([c["dp"] for c in chunk], dim=0).cpu())
            all_dR.append(torch.stack([c["dR"] for c in chunk], dim=0).cpu())
            all_dk.append(dk[:B_c].cpu())
            all_s.append(lab["s"].cpu()); all_t.append(lab["t"].cpu()); all_f.append(lab["fail"].cpu())
            all_cu.append(lab["c_u"].cpu()); all_J.append(lab["J"].cpu())
            all_ep.append(torch.tensor([c["ep"] for c in chunk], dtype=torch.long))

    hist = torch.cat(all_h); pm = torch.cat(all_pm); ref = torch.cat(all_r)
    dp = torch.cat(all_dp); dR = torch.cat(all_dR); dk = torch.cat(all_dk)
    fut = build_residual_future_tokens(dk, ref, dp, knot_idx.cpu(), dt, drone_R=dR)
    ds = {
        "hist": hist, "pm": pm, "fut": fut,
        "s": torch.cat(all_s), "t": torch.cat(all_t), "fail": torch.cat(all_f),
        "cu": torch.cat(all_cu), "J": torch.cat(all_J), "ep": torch.cat(all_ep),
    }
    if args.merge_with:
        prev = torch.load(args.merge_with, map_location="cpu", weights_only=False)
        ep_off = int(prev["ep"].max().item()) + 1
        ds = {k: torch.cat((prev[k], (ds[k] + ep_off) if k == "ep" else ds[k]), dim=0) for k in ds.keys()}
    torch.save(ds, out_dir / "dataset.pt")
    print(f"[v2 Collect] Saved {len(ds['hist'])} origins -> {out_dir / 'dataset.pt'} ({time.perf_counter()-t0:.1f}s)")


def cmd_train(args) -> None:
    cfg = copy.deepcopy(load_slung_config(args.config))
    cfg["cable_damping"] = 12.0
    device = torch.device("cuda:0")
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    ds = {k: v.to(device) for k, v in torch.load(args.dataset, map_location="cpu", weights_only=False).items()}

    summary = {}
    for sd in args.seeds:
        t0 = time.perf_counter()
        model, vm = train_cross_attn_bf16(
            ds["hist"], ds["pm"], ds["fut"], ds["s"], ds["t"], ds["fail"], ds["cu"], ds["J"], ds["ep"],
            cfg, device, epochs=args.epochs, seed=sd, use_d4=(not args.no_d4),
            lam_diff=args.lam_diff, use_tilt=args.tilt, kl_cap=args.kl_cap, alpha_floor=args.alpha_floor,
        )
        elapsed = time.perf_counter() - t0
        torch.save({"state_dict": model.state_dict(), "cfg": cfg, "seed": sd, "val_metrics": vm}, out_dir / f"seed{sd}.pt")
        summary[str(sd)] = {"train_s": round(elapsed, 2), **vm}
        print(
            f"[v2 Train] seed={sd} | r_sel={vm['r_sel_mean']:.3f} | p95={vm['r_sel_p95']:.3f} "
            f"| near_opt={vm['near_opt_rate']*100:.1f}% | kl={vm['last_tilt_kl']:.3f} | {elapsed:.1f}s",
            flush=True,
        )
    (out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


@torch.no_grad()
def _eval_one(env, cfg, eval_cfg, model, chassis_name, split, tm, seed, realistic, rel_margin=0.0):
    device = env.device
    N = env.num_envs
    L, dt = int(cfg["history_len"]), float(cfg["dt"])
    decoder = KnotDecoder(cfg, device)
    knot_idx = decoder.knot_indices
    fb = _make_chassis(chassis_name, N, cfg, device)
    tr = ObsV2Tracker(N, dt, device, ema_beta=(0.40 if realistic else 1.0), yaw_aligned=True)
    hb = HistoryBuffer(N, L, 34, device)
    mppi = MinimalResidualMPPI(cfg, decoder, device, noise_std=(1.1, 1.1, 0.8), noise_clip=2.5, temperature=0.50, num_samples=64)
    mg = torch.Generator(device=device).manual_seed(91777)

    def _pol(obs33, e, step):
        s = e.get_noisy_state_dict() if realistic else e.get_state_dict()
        if step == 0:
            fb.reset(); hb.reset(); ov = tr.reset(s)
        else:
            ov = tr.step_obs(s, e.active)
        hb.push(ov)
        a_fb = fb.act(s)
        if model is None:
            return a_fb
        rp = e.get_ref_preview(knot_idx)
        hc, pmc = hb.get()
        kv, vm = model.encode_history(hc, pmc)
        dp, dR = s["drone_pos"], s["drone_R"]
        def _sc(dkc, dUc):
            ft = build_residual_future_tokens(dkc, rp, dp, knot_idx, dt, drone_R=dR)
            cu = compute_action_cost(dUc, torch.zeros((N, dUc.shape[1], 3), device=device), eval_cfg)
            return model.score_from_cache(kv, vm, ft, cu, eval_cfg)["J_hat"]
        da_y, _ = mppi.select(N, _sc, generator=mg, use_zero_anchor=True, rel_anchor_margin=rel_margin)
        _, r_y2w = extract_yaw_rot(dR)
        return a_fb + torch.einsum("bij,bj->bi", r_y2w, da_y)

    m, _ = evaluate_controller(env, _pol, cfg, split, tm, seed=seed)
    return m


def cmd_eval(args) -> None:
    cfg = copy.deepcopy(load_slung_config(args.config))
    cfg["cable_damping"] = 12.0
    device = torch.device("cuda:0")
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    L = int(cfg["history_len"])
    K = len(cfg["knots"]["indices"])
    model = CrossAttnSequenceValueNet(34, 16, L, K).to(device)
    model.load_state_dict(torch.load(args.ckpt, map_location=device, weights_only=False)["state_dict"])
    model.eval()

    cases = [
        ("straight_ood", cfg, "straight", 0.0),
        ("turn_ood", cfg, "turn", 0.0),
    ]
    if args.full_suite:
        for nm, gxy, dur, stp in [
            ("reverse_negX_3.5m", (-3.5, 0.0), 2.8, 350),
            ("lateral_posY_3.5m", (0.0, 3.5), 2.8, 350),
            ("diag_4.95m", (3.5, 3.5), 3.8, 420),
            ("sprint_1.8s", (3.5, 0.0), 1.8, 300),
        ]:
            c = copy.deepcopy(cfg)
            c["tasks"]["straight"]["goal_payload"] = [gxy[0], gxy[1], 1.0]
            c["tasks"]["straight"]["move_duration_s"] = dur
            c["tasks"]["straight"]["episode_steps"] = stp
            cases.append((nm, c, "straight", 0.0))
        for deg in (45, 120, -135):
            cases.append((f"yaw_{deg}deg", cfg, "straight", math.radians(deg)))

    res = {}
    for name, c_case, tm, yaw_r in cases:
        env = _make_env(c_case, 64, args.realistic, args.split, tm, args.seed, ood_eff=(args.split == "ood_all"))
        if abs(yaw_r) > 1e-6:
            attach_fixed_yaw(env, yaw_r)
        m_fb = _eval_one(env, c_case, c_case, None, args.chassis, args.split, tm, args.seed, args.realistic)
        m_v2 = _eval_one(env, c_case, c_case, model, args.chassis, args.split, tm, args.seed, args.realistic, args.rel_margin)
        res[name] = {"chassis": m_fb, "minv2_cross_attn": m_v2}
        print(
            f"[{name:18s}] Chassis: succ={m_fb['success_rate']*100:5.1f}% cost={m_fb['fixed_horizon_cost']:6.1f} | "
            f"MinV2: succ={m_v2['success_rate']*100:5.1f}% set={m_v2['settle_time_s']:.2f}s cost={m_v2['fixed_horizon_cost']:6.1f} fail={m_v2['physical_fail_rate']*100:4.1f}%"
        )

    (out_dir / "eval_results.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"[v2 Eval] Saved -> {out_dir / 'eval_results.json'}")


@torch.no_grad()
def cmd_bench(args) -> None:
    cfg = load_slung_config(args.config)
    device = torch.device("cuda:0")
    model = CrossAttnSequenceValueNet(34, 16, 32, 6).to(device).eval()
    for B in (1, 16, 64, 256):
        h = torch.randn((B, 32, 34), device=device)
        pm = torch.zeros((B, 32), dtype=torch.bool, device=device)
        f64 = torch.randn((B, 64, 6, 16), device=device)
        c64 = torch.rand((B, 64), device=device)
        f1 = torch.randn((B, 1, 6, 16), device=device)
        c1 = torch.rand((B, 1), device=device)
        for _ in range(10):
            kv, vm = model.encode_history(h, pm)
            model.score_from_cache(kv, vm, f64, c64, cfg)
            model.score_from_cache(kv, vm, f1, c1, cfg)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(100):
            kv, vm = model.encode_history(h, pm)
            model.score_from_cache(kv, vm, f64, c64, cfg)
            model.score_from_cache(kv, vm, f1, c1, cfg)
        torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) / 100.0 * 1000.0
        print(f"B={B:3d} (M=64+1 mean): CrossAttn fp32 = {ms:.3f} ms")


def main():
    p = argparse.ArgumentParser(description="Minimal v2.1 Slung-Load Sequence-Value Control CLI")
    p.add_argument("--config", default=None)
    sub = p.add_subparsers(dest="cmd", required=True)

    pc = sub.add_parser("collect")
    pc.add_argument("--output", required=True)
    pc.add_argument("--waves", type=int, default=2)
    pc.add_argument("--source-envs", type=int, default=32)
    pc.add_argument("--branch-batch", type=int, default=32, help="Origins rolled out in parallel x 32 branches (32 -> 1024 parallel envs)")
    pc.add_argument("--chassis", choices=["geo", "geo3di", "flat3di", "lqr_flat"], default="lqr_flat")
    pc.add_argument("--realistic", action="store_true")
    pc.add_argument("--dagger-ckpt", default=None)
    pc.add_argument("--merge-with", default=None)
    pc.add_argument("--seed", type=int, default=501)

    pt = sub.add_parser("train")
    pt.add_argument("--dataset", required=True)
    pt.add_argument("--output", required=True)
    pt.add_argument("--epochs", type=int, default=300)
    pt.add_argument("--seeds", type=int, nargs="+", default=[11, 22, 33])
    pt.add_argument("--no-d4", action="store_true")
    pt.add_argument("--lam-diff", type=float, default=0.5)
    pt.add_argument("--tilt", action="store_true")
    pt.add_argument("--kl-cap", type=float, default=0.15)
    pt.add_argument("--alpha-floor", type=float, default=0.50)

    pe = sub.add_parser("eval")
    pe.add_argument("--ckpt", required=True)
    pe.add_argument("--output", required=True)
    pe.add_argument("--chassis", choices=["geo", "geo3di", "flat3di", "lqr_flat"], default="lqr_flat")
    pe.add_argument("--realistic", action="store_true")
    pe.add_argument("--split", default="ood_all")
    pe.add_argument("--seed", type=int, default=91000)
    pe.add_argument("--rel-margin", type=float, default=0.0)
    pe.add_argument("--full-suite", action="store_true")

    sub.add_parser("bench")
    args = p.parse_args()
    {"collect": cmd_collect, "train": cmd_train, "eval": cmd_eval, "bench": cmd_bench}[args.cmd](args)


if __name__ == "__main__":
    main()
