"""Reproducible CEM-MPPI Hybrid patch, paired 5-seed evaluation, critic-exploitation diagnostic, and B=1 timing."""
from __future__ import annotations

import copy
import json
import math
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch


def patch_minimal_v2() -> None:
    p = Path("mbrl/minimal_v2.py")
    src = p.read_text(encoding="utf-8")
    if 'stage1_mode: str = "mppi"' in src:
        print("[Patch] mbrl/minimal_v2.py already patched.", flush=True)
        return

    old_init = """        two_stage: bool = True,
        refine_scale: float = 0.40,
        top3_guard: bool = True,
    ):
        self.cfg = cfg
        self.decoder = decoder
        self.device = torch.device(device)
        self.num_samples = int(num_samples)
        self.temperature = float(temperature)
        self.noise_std = torch.tensor(noise_std, device=self.device, dtype=torch.float32)
        self.noise_clip = float(noise_clip)
        self.ess_target = None if ess_target is None else float(ess_target)
        self.two_stage = bool(two_stage)
        self.refine_scale = float(refine_scale)
        self.top3_guard = bool(top3_guard)"""

    new_init = """        two_stage: bool = True,
        refine_scale: float = 0.40,
        top3_guard: bool = True,
        stage1_mode: str = "mppi",
        stage2_mode: str = "mppi_pooled",
        elite_k: int = 6,
    ):
        self.cfg = cfg
        self.decoder = decoder
        self.device = torch.device(device)
        self.num_samples = int(num_samples)
        self.temperature = float(temperature)
        self.noise_std = torch.tensor(noise_std, device=self.device, dtype=torch.float32)
        self.noise_clip = float(noise_clip)
        self.ess_target = None if ess_target is None else float(ess_target)
        self.two_stage = bool(two_stage)
        self.refine_scale = float(refine_scale)
        self.top3_guard = bool(top3_guard)
        self.stage1_mode = str(stage1_mode)
        self.stage2_mode = str(stage2_mode)
        self.elite_k = int(elite_k)"""

    old_sel = """            w1 = self._compute_weights(c1)
            center = torch.einsum("bn,bnkd->bkd", w1, dk1).clamp(-clip_max, clip_max)

            dk2 = self._sample_antithetic(B, n2, center, self.refine_scale, clip_max, generator)
            dU2 = torch.einsum("hk,bnkc->bnhc", self.decoder.W_interp, dk2)
            c2 = score_fn(dk2, dU2)

            dk = torch.cat((dk1, dk2), dim=1)
            costs = torch.cat((c1, c2), dim=1)
        else:
            dk = self._sample_antithetic(B, N, None, 1.0, clip_max, generator)
            dU = torch.einsum("hk,bnkc->bnhc", self.decoder.W_interp, dk)
            costs = score_fn(dk, dU)
            j_zero = costs[:, 0]

        j_min = costs.min(dim=-1).values
        weights = self._compute_weights(costs)
        dk_mean = torch.einsum("bn,bnkd->bkd", weights, dk).clamp(-clip_max, clip_max)"""

    new_sel = """            if self.stage1_mode == "cem_elite":
                ek1 = min(self.elite_k, c1.shape[1])
                e_idx1 = c1.topk(ek1, dim=-1, largest=False).indices
                b_idx1 = torch.arange(B, device=self.device)[:, None]
                center = dk1[b_idx1, e_idx1].mean(dim=1).clamp(-clip_max, clip_max)
            else:
                w1 = self._compute_weights(c1)
                center = torch.einsum("bn,bnkd->bkd", w1, dk1).clamp(-clip_max, clip_max)

            dk2 = self._sample_antithetic(B, n2, center, self.refine_scale, clip_max, generator)
            dU2 = torch.einsum("hk,bnkc->bnhc", self.decoder.W_interp, dk2)
            c2 = score_fn(dk2, dU2)

            dk = torch.cat((dk1, dk2), dim=1)
            costs = torch.cat((c1, c2), dim=1)
        else:
            dk = self._sample_antithetic(B, N, None, 1.0, clip_max, generator)
            dU = torch.einsum("hk,bnkc->bnhc", self.decoder.W_interp, dk)
            costs = score_fn(dk, dU)
            j_zero = costs[:, 0]

        j_min = costs.min(dim=-1).values
        if self.two_stage and N >= 16 and self.stage2_mode == "mppi_stage2":
            weights = self._compute_weights(c2)
            dk_mean = torch.einsum("bn,bnkd->bkd", weights, dk2).clamp(-clip_max, clip_max)
        elif self.two_stage and N >= 16 and self.stage2_mode == "cem_elite":
            ek2 = min(self.elite_k, c2.shape[1])
            e_idx2 = c2.topk(ek2, dim=-1, largest=False).indices
            b_idx2 = torch.arange(B, device=self.device)[:, None]
            dk_mean = dk2[b_idx2, e_idx2].mean(dim=1).clamp(-clip_max, clip_max)
        else:
            weights = self._compute_weights(costs)
            dk_mean = torch.einsum("bn,bnkd->bkd", weights, dk).clamp(-clip_max, clip_max)"""

    assert old_init in src, "old_init not found"
    assert old_sel in src, "old_sel not found"
    src = src.replace(old_init, new_init, 1).replace(old_sel, new_sel, 1)
    p.write_text(src, encoding="utf-8")
    print("[Patch] Patched mbrl/minimal_v2.py cleanly.", flush=True)


def main() -> None:
    patch_minimal_v2()

    from envs.slung_load import load_slung_config
    from envs.slung_load_realistic import RealisticSlungEnv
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
    from mbrl.slung_control import (
        KnotDecoder,
        compute_action_cost,
        compute_branch_labels,
        compute_step_components,
    )
    from slung_pipeline import evaluate_controller

    device = torch.device("cuda:0")
    base_cfg = copy.deepcopy(load_slung_config("configs/slung_load.json"))
    base_cfg["cable_damping"] = 12.0
    decoder = KnotDecoder(base_cfg, device)
    K, H, L, dt = decoder.num_knots, decoder.horizon, int(base_cfg["history_len"]), float(base_cfg["dt"])
    knot_idx = decoder.knot_indices

    out_path = Path("runs/v2_full/cem_mppi_hybrid_study.json")
    results: Dict[str, object] = {}

    # 1. Paired 5-seed closed-loop comparison (exact same budget: 66 evals/step)
    tasks = ["straight_ood", "turn_ood", "whip_4m_1.6s", "whip_uturn_180deg", "whip_climb_3d"]
    seeds = [11, 22, 33, 44, 55]
    planners = {
        "mppi_2stage": dict(stage1_mode="mppi", stage2_mode="mppi_pooled", elite_k=6),
        "cem_2stage": dict(stage1_mode="cem_elite", stage2_mode="cem_elite", elite_k=6),
        "cem_mppi_hybrid": dict(stage1_mode="cem_elite", stage2_mode="mppi_stage2", elite_k=6),
    }

    models = {}
    for sd in seeds:
        ck = torch.load(f"runs/v2_full/realistic/rel_tilt_seed{sd}.pt", map_location=device, weights_only=False)
        m = CrossAttnSequenceValueNet(34, 16, L, K).to(device)
        m.load_state_dict(ck["state_dict"])
        m.eval()
        models[sd] = m

    closed_loop: Dict[str, Dict[str, dict]] = {p: {} for p in planners}
    N_eval = 320
    for tname in tasks:
        tcfg, tm = make_canonical_eval_cfg(base_cfg, tname)
        env = RealisticSlungEnv(
            tcfg, num_envs=N_eval, device="cuda:0", mass_split="ood_all", task_mode=tm, seed=20260,
            thrust_eff_range=(0.88, 1.05),
        )
        for pname, pkw in planners.items():
            rows = []
            for sd in seeds:
                model = models[sd]
                fb = NominalLQRFlatnessController(N_eval, tcfg, device)
                tr = ObsV2Tracker(N_eval, dt, device, ema_beta=0.40, yaw_aligned=True)
                hb = HistoryBuffer(N_eval, L, 34, device)
                planner = MinimalResidualMPPI(
                    tcfg, decoder, device,
                    noise_std=(1.1, 1.1, 0.8), noise_clip=2.5, temperature=0.50,
                    num_samples=64, ess_target=8.0, two_stage=True, refine_scale=0.40, top3_guard=True,
                    **pkw,
                )
                mg = torch.Generator(device=device).manual_seed(91777)

                @torch.no_grad()
                def _pol(obs33, e, step, _fb=fb, _tr=tr, _hb=hb, _m=model, _pl=planner, _mg=mg, _tc=tcfg):
                    s = e.get_noisy_state_dict()
                    if step == 0:
                        _fb.reset(); _hb.reset(); ov = _tr.reset(s)
                    else:
                        ov = _tr.step_obs(s, e.active)
                    _hb.push(ov)
                    a_fb = _fb.act(s)
                    rp = e.get_ref_preview(knot_idx)
                    hc, pmc = _hb.get()
                    kv, vm = _m.encode_history(hc, pmc)
                    dp, dR = s["drone_pos"], s["drone_R"]

                    def _sc(dkc, dUc):
                        ft = build_residual_future_tokens(dkc, rp, dp, knot_idx, dt, drone_R=dR)
                        cu = compute_action_cost(dUc, torch.zeros((N_eval, dUc.shape[1], 3), device=device), _tc)
                        return _m.score_from_cache(kv, vm, ft, cu, _tc)["J_hat"]

                    da_y, _ = _pl.select(N_eval, _sc, generator=_mg, use_zero_anchor=True)
                    _, r_y2w = extract_yaw_rot(dR)
                    return a_fb + torch.einsum("bij,bj->bi", r_y2w, da_y)

                m_res, _ = evaluate_controller(env, _pol, tcfg, "ood_all", tm, seed=7000 + sd)
                rows.append(m_res)

            succs = [r["success_rate"] * 100.0 for r in rows]
            fails = [r["physical_fail_rate"] * 100.0 for r in rows]
            timeouts = [(1.0 - r["success_rate"] - r["physical_fail_rate"]) * 100.0 for r in rows]
            costs = [r["fixed_horizon_cost"] for r in rows]
            slacks = [r.get("slack_time_s", 0.0) for r in rows]
            closed_loop[pname][tname] = {
                "succ_mean": round(float(np.mean(succs)), 2),
                "succ_std": round(float(np.std(succs)), 2),
                "fail_mean": round(float(np.mean(fails)), 2),
                "timeout_mean": round(float(np.mean(timeouts)), 2),
                "cost_mean": round(float(np.mean(costs)), 1),
                "slack_mean_s": round(float(np.mean(slacks)), 3),
                "per_seed_succ": [round(x, 2) for x in succs],
            }
            print(
                f"[{tname:18s} | {pname:15s}] succ={np.mean(succs):5.2f}±{np.std(succs):4.2f}% "
                f"| fail={np.mean(fails):4.2f}% | to={np.mean(timeouts):4.2f}% | cost={np.mean(costs):6.1f} | slack={np.mean(slacks):.3f}s",
                flush=True,
            )

    # Compute 5-task means per seed
    summary_5task = {}
    for pname in planners:
        seed_means = [float(np.mean([closed_loop[pname][t]["per_seed_succ"][i] for t in tasks])) for i in range(len(seeds))]
        summary_5task[pname] = {
            "mean": round(float(np.mean(seed_means)), 2),
            "std": round(float(np.std(seed_means)), 2),
            "per_seed": [round(x, 2) for x in seed_means],
            "evals_per_step": 66,
        }
        print(f"==> 5-Task Mean [{pname:15s}]: {np.mean(seed_means):.2f} ± {np.std(seed_means):.2f}%", flush=True)

    results["closed_loop_5seed"] = closed_loop
    results["summary_5task"] = summary_5task
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    # 2. Critic-Exploitation & Aggregation Diagnostic (TRUE Genesis rollouts on 32 realistic OOD origins)
    print("\n[Diag] Running Section XI-1 & XI-3 Critic-Exploitation & Aggregation Diagnostic...", flush=True)
    tcfg_d, tm_d = make_canonical_eval_cfg(base_cfg, "whip_uturn_180deg")
    B_orig = 32
    env_src = RealisticSlungEnv(
        tcfg_d, num_envs=B_orig, device="cuda:0", mass_split="ood_all", task_mode=tm_d, seed=31415,
        thrust_eff_range=(0.88, 1.05), enable_gust_noise=False, enable_obs_noise=False,
    )
    fb_src = NominalLQRFlatnessController(B_orig, tcfg_d, device)
    tr_src = ObsV2Tracker(B_orig, dt, device, ema_beta=0.40, yaw_aligned=True)
    hb_src = HistoryBuffer(B_orig, L, 34, device)
    env_src.reset()
    fb_src.reset(); hb_src.reset()
    s0 = env_src.get_state_dict()
    hb_src.push(tr_src.reset(s0))
    # Advance to t=1.4s (step 70, peak whip reversal!)
    for step in range(70):
        a_fb = fb_src.act(env_src.get_state_dict())
        env_src.step(a_fb)
        hb_src.push(tr_src.step_obs(env_src.get_state_dict(), env_src.active))

    s_orig = env_src.get_state_dict()
    st_full = env_src.get_full_state()
    fb_st = (fb_src.e_i.clone(), fb_src.a_hat.clone(), fb_src.prev_a_ref.clone(), fb_src.has_prev.clone())
    rp_o = env_src.get_ref_preview(knot_idx)
    hc_o, pmc_o = hb_src.get()
    m11 = models[11]
    kv_o, vm_o = m11.encode_history(hc_o, pmc_o)
    dp_o, dR_o = s_orig["drone_pos"], s_orig["drone_R"]

    def _sc_o(dkc, dUc):
        ft = build_residual_future_tokens(dkc, rp_o, dp_o, knot_idx, dt, drone_R=dR_o)
        cu = compute_action_cost(dUc, torch.zeros((B_orig, dUc.shape[1], 3), device=device), tcfg_d)
        return m11.score_from_cache(kv_o, vm_o, ft, cu, tcfg_d)["J_hat"]

    hyb = MinimalResidualMPPI(
        tcfg_d, decoder, device, noise_std=(1.1, 1.1, 0.8), noise_clip=2.5,
        num_samples=64, ess_target=8.0, two_stage=True, refine_scale=0.40, top3_guard=True,
        stage1_mode="cem_elite", stage2_mode="mppi_stage2", elite_k=6,
    )
    gen_d = torch.Generator(device=device).manual_seed(4242)
    dk1 = hyb._sample_antithetic(B_orig, 32, None, 1.0, 2.5, gen_d)
    dU1 = torch.einsum("hk,bnkc->bnhc", decoder.W_interp, dk1)
    c1 = _sc_o(dk1, dU1)
    b_i = torch.arange(B_orig, device=device)
    dk_zero = torch.zeros((B_orig, K, 3), device=device)
    dk1_best = dk1[b_i, c1.argmin(dim=-1)]
    e_idx1 = c1.topk(6, dim=-1, largest=False).indices
    dk1_elite = dk1[b_i[:, None], e_idx1].mean(dim=1).clamp(-2.5, 2.5)

    dk2 = hyb._sample_antithetic(B_orig, 32, dk1_elite, 0.40, 2.5, gen_d)
    dU2 = torch.einsum("hk,bnkc->bnhc", decoder.W_interp, dk2)
    c2 = _sc_o(dk2, dU2)
    dk2_best = dk2[b_i, c2.argmin(dim=-1)]
    w2 = hyb._compute_weights(c2)
    dk2_mppi = torch.einsum("bn,bnkd->bkd", w2, dk2).clamp(-2.5, 2.5)
    dk_all = torch.cat((dk1, dk2), dim=1)
    c_all = torch.cat((c1, c2), dim=1)
    t3_idx = c_all.topk(3, dim=-1, largest=False).indices
    dk_top3 = dk_all[b_i[:, None], t3_idx].mean(dim=1).clamp(-2.5, 2.5)

    # Evaluate all 6 candidate sequences in TRUE Genesis physics (B_orig * 6 = 192 parallel envs)
    cand_names = ["zero_anchor", "stage1_best", "stage1_cem_elite", "stage2_best", "stage2_mppi_mean", "top3_elite_mean"]
    dk_stack = torch.stack([dk_zero, dk1_best, dk1_elite, dk2_best, dk2_mppi, dk_top3], dim=1)  # [B, 6, K, 3]
    dU_stack = torch.einsum("hk,bnkc->bnhc", decoder.W_interp, dk_stack)
    pred_J = _sc_o(dk_stack, dU_stack)  # [B, 6]

    M_diag = len(cand_names)
    env_br = RealisticSlungEnv(
        tcfg_d, num_envs=B_orig * M_diag, device="cuda:0", mass_split="ood_all", task_mode=tm_d, seed=31416,
        thrust_eff_range=(0.88, 1.05), enable_gust_noise=False, enable_obs_noise=False,
    )
    fb_br = NominalLQRFlatnessController(B_orig * M_diag, tcfg_d, device)
    st_rep = {k: v.repeat_interleave(M_diag, dim=0) for k, v in st_full.items()}
    env_br.set_full_state(st_rep)
    fb_br.e_i.copy_(fb_st[0].repeat_interleave(M_diag, dim=0))
    fb_br.a_hat.copy_(fb_st[1].repeat_interleave(M_diag, dim=0))
    fb_br.prev_a_ref.copy_(fb_st[2].repeat_interleave(M_diag, dim=0))
    fb_br.has_prev.copy_(fb_st[3].repeat_interleave(M_diag, dim=0))

    dU_flat = dU_stack.reshape(B_orig * M_diag, H, 3)
    _, r_y2w_flat = extract_yaw_rot(dR_o.repeat_interleave(M_diag, dim=0))
    sc_b = torch.zeros((B_orig * M_diag, H, 4), device=device)
    sf_b = torch.zeros((B_orig * M_diag, H), dtype=torch.bool, device=device)
    for h in range(H):
        sb = env_br.get_state_dict()
        afb = fb_br.act(sb)
        da_w = torch.einsum("bij,bj->bi", r_y2w_flat, dU_flat[:, h, :])
        _, _, info = env_br.step(afb + da_w)
        sc_b[:, h] = compute_step_components(env_br.get_state_dict(), tcfg_d)
        sf_b[:, h] = info["failed"]

    lab = compute_branch_labels(
        sc_b.reshape(B_orig, M_diag, H, 4),
        sf_b.reshape(B_orig, M_diag, H),
        dU_stack,
        torch.zeros((B_orig, M_diag, 3), device=device),
        tcfg_d,
    )
    true_J = lab["J"]  # [B, 6]
    diag_out = {}
    for ci, cname in enumerate(cand_names):
        p_j = pred_J[:, ci].cpu().numpy()
        t_j = true_J[:, ci].cpu().numpy()
        t_0 = true_J[:, 0].cpu().numpy()
        anorm = dk_stack[:, ci].norm(dim=-1).mean(dim=-1).cpu().numpy()
        diag_out[cname] = {
            "pred_J_mean": round(float(np.mean(p_j)), 2),
            "true_J_mean": round(float(np.mean(t_j)), 2),
            "pred_bias": round(float(np.mean(p_j - t_j)), 2),
            "true_gain_vs_zero": round(float(np.mean(t_0 - t_j)), 2),
            "improved_frac_pct": round(float(np.mean(t_j < t_0) * 100.0), 1),
            "knot_norm_mean": round(float(np.mean(anorm)), 3),
        }
        print(f"  [{cname:18s}] pred={np.mean(p_j):6.1f} | true={np.mean(t_j):6.1f} | gain_vs_0={np.mean(t_0-t_j):+6.1f} ({np.mean(t_j<t_0)*100:4.1f}% better) | ||dk||={np.mean(anorm):.2f}", flush=True)
    results["exploitation_diagnostic"] = diag_out

    # 3. Synchronized B=1 GPU & CPU timing for all 3 planners (66 evals)
    print("\n[Timing] Synchronized B=1 GPU (100 iters) & CPU (60 iters) for all 3 planners...", flush=True)
    timing = {}
    for dev_name, n_it in [("cuda", 100), ("cpu", 60)]:
        d_t = torch.device("cuda:0" if dev_name == "cuda" else "cpu")
        m_t = copy.deepcopy(models[11]).to(d_t).eval()
        dec_t = KnotDecoder(base_cfg, d_t)
        ki_t = dec_t.knot_indices
        h_t = torch.randn((1, L, 34), device=d_t)
        pm_t = torch.zeros((1, L), dtype=torch.bool, device=d_t)
        rp_t = torch.randn((1, K, 9), device=d_t)
        dp_t = torch.zeros((1, 3), device=d_t)
        dR_t = torch.eye(3, device=d_t).unsqueeze(0)
        timing[dev_name] = {}
        for pname, pkw in planners.items():
            pl_t = MinimalResidualMPPI(
                base_cfg, dec_t, d_t, noise_std=(1.1, 1.1, 0.8), noise_clip=2.5,
                num_samples=64, ess_target=8.0, two_stage=True, refine_scale=0.40, top3_guard=True, **pkw,
            )
            g_t = torch.Generator(device=d_t).manual_seed(99)

            @torch.no_grad()
            def _one():
                kv, vm = m_t.encode_history(h_t, pm_t)
                def _s(dkc, dUc):
                    ft = build_residual_future_tokens(dkc, rp_t, dp_t, ki_t, dt, drone_R=dR_t)
                    cu = compute_action_cost(dUc, torch.zeros((1, dUc.shape[1], 3), device=d_t), base_cfg)
                    return m_t.score_from_cache(kv, vm, ft, cu, base_cfg)["J_hat"]
                pl_t.select(1, _s, generator=g_t, use_zero_anchor=True)

            for _ in range(15):
                _one()
            if dev_name == "cuda":
                torch.cuda.synchronize()
            ts = []
            for _ in range(n_it):
                t0 = time.perf_counter()
                _one()
                if dev_name == "cuda":
                    torch.cuda.synchronize()
                ts.append((time.perf_counter() - t0) * 1000.0)
            timing[dev_name][pname] = {
                "p50_ms": round(float(np.percentile(ts, 50)), 2),
                "p95_ms": round(float(np.percentile(ts, 95)), 2),
                "miss_20ms_pct": round(float(np.mean(np.array(ts) > 20.0) * 100.0), 2),
            }
            print(f"  [{dev_name:4s} | {pname:15s}] p50={np.percentile(ts,50):.2f} ms | p95={np.percentile(ts,95):.2f} ms", flush=True)

    results["timing_b1"] = timing
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nALL_DONE -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
