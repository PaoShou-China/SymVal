"""Fast 20-second completion of Part 2 (True-Physics Exploitation Diagnostic) & Part 3 (B=1 Timing) merged into cem_mppi_hybrid_study.json."""
from __future__ import annotations

import copy
import json
import time
from pathlib import Path

import numpy as np
import torch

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


@torch.no_grad()
def main() -> None:
    device = torch.device("cuda:0")
    base_cfg = copy.deepcopy(load_slung_config("configs/slung_load.json"))
    base_cfg["cable_damping"] = 12.0
    decoder = KnotDecoder(base_cfg, device)
    K, H, L, dt = decoder.num_knots, decoder.horizon, int(base_cfg["history_len"]), float(base_cfg["dt"])
    knot_idx = decoder.knot_indices

    out_path = Path("runs/v2_full/cem_mppi_hybrid_study.json")
    results = json.loads(out_path.read_text(encoding="utf-8"))

    ck = torch.load("runs/v2_full/realistic/rel_tilt_seed11.pt", map_location=device, weights_only=False)
    m11 = CrossAttnSequenceValueNet(34, 16, L, K).to(device)
    m11.load_state_dict(ck["state_dict"])
    m11.eval()

    # Part 2: Critic-Exploitation & Aggregation Diagnostic (TRUE Genesis rollouts on 32 OOD origins)
    print("[Diag] Running Section XI-1 & XI-3 True-Physics Diagnostic...", flush=True)
    tcfg_d, tm_d = make_canonical_eval_cfg(base_cfg, "whip_uturn_180deg")
    B_orig = 32
    env_src = RealisticSlungEnv(
        tcfg_d, num_envs=B_orig, device="cuda:0", mass_split="ood_all", task_mode=tm_d, seed=31415,
        thrust_eff_range=(0.88, 1.05), enable_gust_noise=False, enable_obs_noise=False,
    )
    fb_src = NominalLQRFlatnessController(B_orig, tcfg_d, device)
    tr_src = ObsV2Tracker(B_orig, dt, device, ema_beta=0.40, yaw_aligned=True)
    hb_src = HistoryBuffer(B_orig, L, 34, device)
    env_src.reset(); fb_src.reset(); hb_src.reset()
    hb_src.push(tr_src.reset(env_src.get_state_dict()))
    for _ in range(70):
        a_fb = fb_src.act(env_src.get_state_dict())
        env_src.step(a_fb)
        hb_src.push(tr_src.step_obs(env_src.get_state_dict(), env_src.active))

    s_orig = env_src.get_state_dict()
    st_full = env_src.get_full_state()
    fb_st = (fb_src.e_i.clone(), fb_src.a_hat.clone(), fb_src.prev_a_ref.clone(), fb_src.has_prev.clone())
    rp_o = env_src.get_ref_preview(knot_idx)
    hc_o, pmc_o = hb_src.get()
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

    cand_names = ["zero_anchor", "stage1_best", "stage1_cem_elite", "stage2_best", "stage2_mppi_mean", "top3_elite_mean"]
    dk_stack = torch.stack([dk_zero, dk1_best, dk1_elite, dk2_best, dk2_mppi, dk_top3], dim=1)
    dU_stack = torch.einsum("hk,bnkc->bnhc", decoder.W_interp, dk_stack)
    pred_J = _sc_o(dk_stack, dU_stack)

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
        sn_b = env_br.get_state_dict()
        sc_b[:, h] = compute_step_components(
            sn_b["payload_pos"], sn_b["payload_vel"], sn_b["swing_angle"], sn_b["swing_vel"],
            sn_b["p_ref"], sn_b["v_ref"], tcfg_d,
        )
        sf_b[:, h] = info["failed"]

    lab = compute_branch_labels(
        sc_b.reshape(B_orig, M_diag, H, 4),
        sf_b.reshape(B_orig, M_diag, H),
        dU_stack,
        torch.zeros((B_orig, M_diag, 3), device=device),
        tcfg_d,
    )
    true_J = lab["J"]
    diag_out = {}
    for ci, cname in enumerate(cand_names):
        p_j = pred_J[:, ci].detach().cpu().numpy()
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

    # Part 3: Synchronized B=1 GPU (100 iters) & CPU (60 iters) timing for all 3 planners (66 evals)
    planners = {
        "mppi_2stage": dict(stage1_mode="mppi", stage2_mode="mppi_pooled", elite_k=6),
        "cem_2stage": dict(stage1_mode="cem_elite", stage2_mode="cem_elite", elite_k=6),
        "cem_mppi_hybrid": dict(stage1_mode="cem_elite", stage2_mode="mppi_stage2", elite_k=6),
    }
    print("\n[Timing] Synchronized B=1 GPU (100 iters) & CPU (60 iters) for all 3 planners...", flush=True)
    timing = {}
    for dev_name, n_it in [("cuda", 100), ("cpu", 60)]:
        d_t = torch.device("cuda:0" if dev_name == "cuda" else "cpu")
        m_t = copy.deepcopy(m11).to(d_t).eval()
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
    print(f"DONE -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
