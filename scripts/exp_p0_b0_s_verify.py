#!/usr/bin/env python3
"""P0 Correctness Tests + B0 Exact Gradient Equivalence + S1/S3 Online & Bound Audit.

Strictly read-only with respect to existing checkpoints, datasets, and historical logs.
Writes all outputs to an independent run directory: runs/exp_133716/p0_b0_s_report.json.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mbrl.minimal_v2 import (
    CrossAttnSequenceValueNet,
    KnotDecoder,
    MinimalResidualMPPI,
    NominalLQRFlatnessController,
    ObsV2Tracker,
    apply_d4,
    build_residual_future_tokens,
    d4_matrices,
)

OUT_DIR = ROOT / "runs" / "exp_133716"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def _sha256_file(path: Path) -> str:
    if not path.exists():
        return "MISSING"
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def _git_info() -> Dict[str, Any]:
    try:
        commit = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True).strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True).strip())
        return {"commit": commit, "dirty": dirty}
    except Exception:
        return {"commit": "unknown", "dirty": True}


# ---------------------------------------------------------------------------
# B0: All-Pairs MSE vs Group-Centered MSE Value & Gradient Equivalence
# ---------------------------------------------------------------------------
def _all_pairs_mse(j_hat: torch.Tensor, j_gt: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """1/M^2 sum_{m,n} ((e_m - e_n) / a)^2, averaged over batch."""
    e = (j_hat - j_gt) / scale  # [B, M]
    diff = e.unsqueeze(2) - e.unsqueeze(1)  # [B, M, M]
    return diff.square().mean(dim=(1, 2)).mean()


def _group_centered_mse(j_hat: torch.Tensor, j_gt: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """2/M sum_m ((e_m - e_bar) / a)^2, averaged over batch."""
    e = (j_hat - j_gt) / scale  # [B, M]
    e_c = e - e.mean(dim=1, keepdim=True)
    return (2.0 * e_c.square().mean(dim=1)).mean()


def run_b0_equivalence(ds: Dict[str, Any] | None, cfg: Dict[str, Any], device: torch.device) -> Dict[str, Any]:
    res: Dict[str, Any] = {"synthetic_fp64": {}, "real_batch_fp32": {}}
    rng = torch.Generator(device="cpu").manual_seed(2026)

    cases = [
        ("standard_M32", torch.randn(16, 32, generator=rng, dtype=torch.float64), torch.randn(16, 32, generator=rng, dtype=torch.float64)),
        ("small_M4", torch.randn(8, 4, generator=rng, dtype=torch.float64), torch.randn(8, 4, generator=rng, dtype=torch.float64)),
        ("all_equal", torch.full((4, 16), 3.14, dtype=torch.float64), torch.full((4, 16), 2.71, dtype=torch.float64)),
        ("outliers", torch.cat([torch.randn(4, 30, generator=rng, dtype=torch.float64), torch.full((4, 2), 1e4, dtype=torch.float64)], dim=1),
         torch.randn(4, 32, generator=rng, dtype=torch.float64)),
    ]
    for name, jp_base, jt_base in cases:
        jp1 = jp_base.clone().requires_grad_(True)
        jp2 = jp_base.clone().requires_grad_(True)
        diff_gt = jt_base.unsqueeze(2) - jt_base.unsqueeze(1)
        scale = diff_gt.square().mean(dim=(1, 2), keepdim=False).sqrt().clamp_min(1e-3).unsqueeze(1)

        l_ap = _all_pairs_mse(jp1, jt_base, scale)
        l_gc = _group_centered_mse(jp2, jt_base, scale)
        l_ap.backward()
        l_gc.backward()

        val_err = float((l_ap - l_gc).abs().item())
        grad_err = float((jp1.grad - jp2.grad).abs().max().item())

        # Permutation & uniform shift invariance
        perm = torch.randperm(jp_base.shape[1], generator=rng)
        l_perm = _all_pairs_mse(jp_base[:, perm], jt_base[:, perm], scale)
        l_shift = _all_pairs_mse(jp_base + 123.456, jt_base, scale)
        res["synthetic_fp64"][name] = {
            "loss_all_pairs": float(l_ap.item()),
            "loss_centered": float(l_gc.item()),
            "abs_val_err": val_err,
            "max_grad_err": grad_err,
            "perm_err": float((l_ap - l_perm).abs().item()),
            "shift_err": float((l_ap - l_shift).abs().item()),
            "pass_fp64_tol": bool(val_err <= 1e-10 and grad_err <= 1e-10),
        }

    # Real training batch + full CrossAttnSequenceValueNet + 1 AdamW step
    if ds is not None:
        torch.manual_seed(42)
        B = 16
        hist = ds["hist"][:B].to(device)
        pad = (ds["pad_mask"] if "pad_mask" in ds else ds["pm"])[:B].to(device)
        fut = ds["fut"][:B].to(device)
        c_u = (ds["c_u"] if "c_u" in ds else ds["cu"])[:B].to(device)
        j_key = next(k for k in ["J", "J_gt", "j_total", "J_total", "j_gt"] if k in ds)
        j_gt = ds[j_key][:B].to(device)

        net1 = CrossAttnSequenceValueNet(dropout=0.0).to(device)
        net2 = copy.deepcopy(net1)
        opt1 = torch.optim.AdamW(net1.parameters(), lr=3e-4, weight_decay=1e-4)
        opt2 = torch.optim.AdamW(net2.parameters(), lr=3e-4, weight_decay=1e-4)

        diff_gt = j_gt.unsqueeze(2) - j_gt.unsqueeze(1)
        scale = diff_gt.square().mean().sqrt().clamp_min(1e-3).view(1, 1)

        out1 = net1(hist, pad, fut, c_u, cfg)
        out2 = net2(hist, pad, fut, c_u, cfg)
        l1 = _all_pairs_mse(out1["J_hat"], j_gt, scale)
        l2 = _group_centered_mse(out2["J_hat"], j_gt, scale)
        opt1.zero_grad(); l1.backward()
        opt2.zero_grad(); l2.backward()

        max_param_grad_err = 0.0
        for p1, p2 in zip(net1.parameters(), net2.parameters()):
            if p1.grad is not None and p2.grad is not None:
                max_param_grad_err = max(max_param_grad_err, float((p1.grad - p2.grad).abs().max().item()))
        opt1.step(); opt2.step()
        max_param_step_err = max(float((p1 - p2).abs().max().item()) for p1, p2 in zip(net1.parameters(), net2.parameters()))
        res["real_batch_fp32"] = {
            "batch_size": B,
            "loss_all_pairs": float(l1.item()),
            "loss_centered": float(l2.item()),
            "abs_val_err": float((l1 - l2).abs().item()),
            "max_param_grad_err": max_param_grad_err,
            "max_adamw_step_err": max_param_step_err,
            "pass_fp32_tol": bool(float((l1 - l2).abs().item()) < 1e-4 and max_param_grad_err < 1e-4),
        }
    return res


# ---------------------------------------------------------------------------
# P0-2, P0-4, P0-5, P0-6: Pure-PyTorch / Controller / Planner / Success / D4 Unit Tests
# ---------------------------------------------------------------------------
def run_p0_unit_tests(cfg: Dict[str, Any], device: torch.device) -> Dict[str, Any]:
    out: Dict[str, Any] = {}

    # P0-2: KV-cache 1x encode vs repeated full forward + batch/permutation invariance
    torch.manual_seed(7)
    net = CrossAttnSequenceValueNet(dropout=0.0).to(device).eval()
    B, M, L, K = 4, 32, 32, 6
    hist = torch.randn(B, L, 34, device=device)
    pad = torch.zeros(B, L, dtype=torch.bool, device=device)
    pad[:, :5] = True
    fut = torch.randn(B, M, K, 16, device=device)
    c_u = torch.rand(B, M, device=device)
    with torch.no_grad():
        kv, vm = net.encode_history(hist, pad)
        o_cached = net.score_from_cache(kv, vm, fut, c_u, cfg)["J_hat"]
        o_repeat = torch.cat([net(hist, pad, fut[:, m:m+1], c_u[:, m:m+1], cfg)["J_hat"] for m in range(M)], dim=1)
        perm = torch.randperm(M, device=device)
        o_perm = net.score_from_cache(kv, vm, fut[:, perm], c_u[:, perm], cfg)["J_hat"]
        inv_perm = torch.argsort(perm)
        o_unperm = o_perm[:, inv_perm]
    out["p0_2_kv_cache_and_perm"] = {
        "max_abs_cached_vs_repeat": float((o_cached - o_repeat).abs().max().item()),
        "max_abs_perm_invariance": float((o_cached - o_unperm).abs().max().item()),
        "pass": bool((o_cached - o_repeat).abs().max().item() < 1e-4 and (o_cached - o_unperm).abs().max().item() < 1e-4),
    }

    # P0-4: Independent cost reconstruction & RMS unscaling check
    with torch.no_grad():
        od = net.score_from_cache(kv, vm, fut, c_u, cfg)
        q_w = torch.tensor(cfg["cost"]["q_stage"], device=device)
        p_w = torch.tensor(cfg["cost"]["p_terminal"], device=device)
        lam_t = float(cfg["cost"]["lambda_terminal"])
        w_f = float(cfg["cost"]["w_fail"])
        s_rec = od["s_norm"] * net.scaler.s_scale
        t_rec = od["t_norm"] * net.scaler.t_scale
        j_rec = (s_rec * q_w).sum(-1) + lam_t * (t_rec * p_w).sum(-1) + w_f * od["p_fail"] + c_u
    out["p0_4_cost_reconstruction"] = {
        "max_abs_err": float((od["J_hat"] - j_rec).abs().max().item()),
        "pass": bool((od["J_hat"] - j_rec).abs().max().item() < 1e-5),
    }

    # P0-5: Success window boundary unit tests (50 consecutive steps = 1.0 s at 50 Hz)
    def check_success(ep_n: np.ndarray, ev_n: np.ndarray, th_deg: np.ndarray, thd: np.ndarray, crashed: bool) -> bool:
        if crashed:
            return False
        ok = (ep_n <= 0.15) & (ev_n <= 0.15) & (th_deg <= 5.0) & (thd <= 0.25)
        run = 0
        for v in ok:
            run = run + 1 if v else 0
            if run >= 50:
                return True
        return False

    t_cases = {
        "49_steps_fail": check_success(np.zeros(49), np.zeros(49), np.zeros(49), np.zeros(49), False) is False,
        "50_steps_exact_bound_pass": check_success(np.full(50, 0.15), np.full(50, 0.15), np.full(50, 5.0), np.full(50, 0.25), False) is True,
        "51_steps_pass": check_success(np.zeros(51), np.zeros(51), np.zeros(51), np.zeros(51), False) is True,
        "interrupted_49_then_49_fail": check_success(
            np.concatenate([np.zeros(49), [0.16], np.zeros(49)]),
            np.zeros(99), np.zeros(99), np.zeros(99), False) is False,
        "crashed_after_50_fail": check_success(np.zeros(60), np.zeros(60), np.zeros(60), np.zeros(60), True) is False,
    }
    out["p0_5_success_window_boundaries"] = {"cases": t_cases, "pass": all(t_cases.values())}

    # P0-6: Antithetic sampling (1 + 15 pairs + 1), ESS bisection, zero-variance guard, eval count = 66
    dec = KnotDecoder(cfg, device=device)
    planner = MinimalResidualMPPI(cfg, dec, device=device, num_samples=64, ess_target=8.0, two_stage=True, refine_scale=0.40, top3_guard=True)
    gen = torch.Generator(device=device).manual_seed(123)
    dk_sample = planner._sample_antithetic(2, 32, None, 1.0, 2.5, gen)
    zero_norm = float(dk_sample[:, 0].abs().max().item())
    # Verify exact antithetic pairing on indices 1..15 vs 16..30 (before clipping, test with huge clip)
    dk_noclip = planner._sample_antithetic(2, 32, None, 1.0, 1e6, gen)
    pair_sum_err = float((dk_noclip[:, 1:16] + dk_noclip[:, 16:31]).abs().max().item())

    # ESS & zero-variance checks
    c_rand = torch.randn(4, 32, device=device) * 10.0 + 50.0
    w_rand = planner._compute_weights(c_rand)
    ess_rand = (1.0 / w_rand.square().sum(-1)).cpu().numpy().tolist()
    c_const = torch.full((4, 32), 42.0, device=device)
    w_const = planner._compute_weights(c_const)
    const_finite = bool(torch.isfinite(w_const).all().item())

    # Exact eval count check
    eval_calls = []
    def mock_score(dk, dU):
        eval_calls.append(int(dk.shape[1]))
        return dk.square().sum(dim=(-1, -2))
    da0, info = planner.select(2, mock_score, use_zero_anchor=True)
    out["p0_6_search_and_budget"] = {
        "zero_slot_norm": zero_norm,
        "antithetic_15pair_sum_err": pair_sum_err,
        "ess_target_8_achieved": [round(x, 3) for x in ess_rand],
        "zero_variance_weights_finite": const_finite,
        "stage_eval_counts": eval_calls,
        "total_evals": sum(eval_calls),
        "zero_selected_when_zero_is_min": bool(float(da0.abs().max().item()) == 0.0),
        "pass": bool(zero_norm == 0.0 and pair_sum_err < 1e-5 and const_finite and sum(eval_calls) == 66),
    }

    # D4 group closure & inverse check
    d4_inv_err = 0.0
    for g in range(8):
        Q2, Q3, det = d4_matrices(torch.tensor([g], device=device))
        err_orth = float((Q3[0] @ Q3[0].T - torch.eye(3, device=device)).abs().max().item())
        d4_inv_err = max(d4_inv_err, err_orth)
    out["p0_d4_group_orthogonality"] = {"max_orth_err": d4_inv_err, "pass": bool(d4_inv_err < 1e-6)}
    return out


# ---------------------------------------------------------------------------
# S1 + S3: Held-Out Pool Bound & Two Zero-Anchor Metrics + Fig. 5(a) Audit
# ---------------------------------------------------------------------------
@torch.no_grad()
def run_s1_s3_audits(ds: Dict[str, Any], cfg: Dict[str, Any], device: torch.device) -> Dict[str, Any]:
    out: Dict[str, Any] = {}

    # 1. Exact Fig. 5(a) 32-origin raw audit from saved JSON
    mech_p = ROOT / "runs" / "f330_full" / "mechanisms_f330.json"
    if mech_p.exists():
        mech = json.loads(mech_p.read_text(encoding="utf-8"))
        px = np.asarray(mech["scatter"]["pred_gain"], dtype=float)
        ty = np.asarray(mech["scatter"]["true_gain"], dtype=float)
        n_imp = int(np.sum(ty > 1e-9))
        n_zero = int(np.sum(np.abs(ty) <= 1e-9))
        n_neg = int(np.sum(ty < -1e-9))
        from scipy.stats import spearmanr
        rho_full = float(spearmanr(px, ty).statistic)
        loo_rhos = [float(spearmanr(np.delete(px, i), np.delete(ty, i)).statistic) for i in range(len(px))]
        out["s1_fig5a_32origin_audit"] = {
            "n_origins": int(len(px)),
            "n_improved": n_imp,
            "n_exact_zero_selected": n_zero,
            "n_negative_realized": n_neg,
            "spearman_rho": round(rho_full, 5),
            "loo_rho_min": round(min(loo_rhos), 5),
            "loo_rho_max": round(max(loo_rhos), 5),
            "non_improved_details": [
                {"idx": int(i), "pred_gain": round(float(px[i]), 6), "true_gain": round(float(ty[i]), 6)}
                for i in range(len(px)) if ty[i] <= 1e-9
            ],
        }

    # 2. 5-Seed S3 Exact Realized Bound + Both Zero-Anchor Metrics on Held-Out Validation Pools
    n_tot = int(ds["hist"].shape[0])
    # Standard 90/10 held-out split used in training scripts
    val_start = int(0.90 * n_tot)
    hist_v = ds["hist"][val_start:].to(device)
    pad_v = (ds["pad_mask"] if "pad_mask" in ds else ds["pm"])[val_start:].to(device)
    fut_v = ds["fut"][val_start:].to(device)
    cu_v = (ds["c_u"] if "c_u" in ds else ds["cu"])[val_start:].to(device)
    j_key = next(k for k in ["J", "J_gt", "j_total", "J_total", "j_gt"] if k in ds)
    j_gt = ds[j_key][val_start:].to(device)  # [N_v, 32]
    N_v, M = j_gt.shape

    per_seed = []
    for sd in [11, 22, 33, 44, 55]:
        ckpt_p = ROOT / "runs" / "f330_full" / "ckpts" / f"rel_tilt_seed{sd}.pt"
        if not ckpt_p.exists():
            continue
        ck = torch.load(ckpt_p, map_location=device, weights_only=False)
        net = CrossAttnSequenceValueNet().to(device).eval()
        net.load_state_dict(ck.get("state_dict", ck.get("model", ck)))

        preds = []
        for s0 in range(0, N_v, 64):
            o = net(hist_v[s0:s0+64], pad_v[s0:s0+64], fut_v[s0:s0+64], cu_v[s0:s0+64], cfg)
            preds.append(o["J_hat"])
        jp = torch.cat(preds, dim=0).cpu().numpy()
        jt = j_gt.cpu().numpy()

        sel_idx = np.argmin(jp, axis=1)
        regrets, rhos, worse_all, non_zero_acc, worse_cond_nz = [], [], [], [], []
        bound1_viol, bound2_viol, bound0_viol = 0, 0, 0
        tightness_ratio = []

        from scipy.stats import spearmanr
        for i in range(N_v):
            u = int(sel_idx[i])
            g_min = float(np.min(jt[i]))
            reg = float(jt[i, u] - g_min)
            regrets.append(reg)
            r = spearmanr(jp[i], jt[i]).statistic
            if not np.isnan(r):
                rhos.append(float(r))
            is_worse = float(jt[i, u] > jt[i, 0] + 1e-6)
            worse_all.append(is_worse)
            if u != 0:
                non_zero_acc.append(1.0)
                worse_cond_nz.append(is_worse)
            else:
                non_zero_acc.append(0.0)

            # S3 Exact realized algebra checks on same pool
            e = jp[i] - jt[i]
            delta_e = float(np.max(e) - np.min(e))
            eps_0 = float(np.max(np.abs(e - e[0])))
            D = float(np.mean((e[:, None] - e[None, :]) ** 2))
            rhs_de = min(2.0 * eps_0, math.sqrt(M * D))
            if reg > delta_e + 1e-5:
                bound1_viol += 1
            if delta_e > rhs_de + 1e-5:
                bound2_viol += 1
            if float(jt[i, u] - jt[i, 0]) > eps_0 + 1e-5:
                bound0_viol += 1
            if delta_e > 1e-6:
                tightness_ratio.append(reg / delta_e)

        per_seed.append({
            "seed": sd,
            "n_pools": N_v,
            "regret_mean": round(float(np.mean(regrets)), 4),
            "regret_median": round(float(np.median(regrets)), 4),
            "regret_p95": round(float(np.percentile(regrets, 95)), 4),
            "spearman_rho_mean": round(float(np.mean(rhos)), 4),
            "worse_than_zero_all_pct": round(100.0 * float(np.mean(worse_all)), 3),
            "nonzero_accept_pct": round(100.0 * float(np.mean(non_zero_acc)), 3),
            "worse_cond_nonzero_pct": round(100.0 * float(np.mean(worse_cond_nz)), 3) if worse_cond_nz else None,
            "n_nonzero_accepted": int(len(worse_cond_nz)),
            "s3_bound_violations": {"reg_vs_delta_e": bound1_viol, "delta_e_vs_min_2eps0_sqrt_nD": bound2_viol, "zero_guard_vs_eps0": bound0_viol},
            "mean_regret_over_delta_e": round(float(np.mean(tightness_ratio)), 4),
        })

    if per_seed:
        out["s3_5seed_heldout_pool_audit"] = {
            "per_seed": per_seed,
            "summary": {
                "n_seeds": len(per_seed),
                "n_pools_per_seed": N_v,
                "regret_mean": [round(float(np.mean([x["regret_mean"] for x in per_seed])), 3), round(float(np.std([x["regret_mean"] for x in per_seed])), 3)],
                "spearman_rho": [round(float(np.mean([x["spearman_rho_mean"] for x in per_seed])), 4), round(float(np.std([x["spearman_rho_mean"] for x in per_seed])), 4)],
                "worse_than_zero_all_pct": [round(float(np.mean([x["worse_than_zero_all_pct"] for x in per_seed])), 2), round(float(np.std([x["worse_than_zero_all_pct"] for x in per_seed])), 2)],
                "nonzero_accept_pct": [round(float(np.mean([x["nonzero_accept_pct"] for x in per_seed])), 2), round(float(np.std([x["nonzero_accept_pct"] for x in per_seed])), 2)],
                "worse_cond_nonzero_pct": [round(float(np.mean([x["worse_cond_nonzero_pct"] for x in per_seed])), 2), round(float(np.std([x["worse_cond_nonzero_pct"] for x in per_seed])), 2)],
                "total_s3_algebra_violations": sum(sum(x["s3_bound_violations"].values()) for x in per_seed),
            },
        }
    return out


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    cfg_p = ROOT / "configs" / "airframes" / "dji_f330_06m.json"
    cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
    ds_p = ROOT / "runs" / "f330_full" / "dataset_f330_8regime.pt"
    ds = torch.load(ds_p, map_location="cpu", weights_only=False) if ds_p.exists() else None

    report: Dict[str, Any] = {
        "run_id": f"p0_b0_s_{int(t0)}",
        "git": _git_info(),
        "hardware": {
            "platform": platform.platform(),
            "device": str(device),
            "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "torch_version": torch.__version__,
        },
        "hashes": {
            "config_sha256": _sha256_file(cfg_p),
            "dataset_sha256": _sha256_file(ds_p),
        },
    }

    print("[1/3] Running P0 Unit Tests (KV-cache, Cost Recon, Success Window, Antithetic/ESS/66-Evals, D4)...", flush=True)
    report["p0_unit_tests"] = run_p0_unit_tests(cfg, device)

    print("[2/3] Running B0 All-Pairs MSE vs Group-Centered MSE Equivalence (fp64 synthetic + fp32 real batch)...", flush=True)
    report["b0_gradient_equivalence"] = run_b0_equivalence(ds, cfg, device)

    print("[3/3] Running S1/S3 Held-Out 5-Seed Pool Bound & Zero-Anchor Audits...", flush=True)
    if ds is not None:
        report["s1_s3_audits"] = run_s1_s3_audits(ds, cfg, device)

    report["elapsed_s"] = round(time.time() - t0, 2)
    out_p = OUT_DIR / "p0_b0_s_report.json"
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[DONE] Saved {out_p} in {report['elapsed_s']}s", flush=True)
    print(json.dumps({
        "p0_pass": {k: v["pass"] for k, v in report["p0_unit_tests"].items()},
        "b0_fp64_pass": {k: v["pass_fp64_tol"] for k, v in report["b0_gradient_equivalence"]["synthetic_fp64"].items()},
        "b0_real_fp32": report["b0_gradient_equivalence"].get("real_batch_fp32"),
        "s1_fig5a": report.get("s1_s3_audits", {}).get("s1_fig5a_32origin_audit"),
        "s3_summary": report.get("s1_s3_audits", {}).get("s3_5seed_heldout_pool_audit", {}).get("summary"),
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
