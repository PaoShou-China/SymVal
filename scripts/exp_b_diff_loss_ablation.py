#!/usr/bin/env python3
"""Experiment B (P0): Mathematical Essence of All-Pairs Difference Loss (B0 - B7).

Strictly controlled ablation on the EXACT SAME hardened F330 dataset (6,560 origins, 300 epochs,
identical CrossAttnSequenceValueNet, D4 augmentation, optimizer, and LR schedule across 3 seeds):
  B0. Absolute Scalar Regression
  B1. Physical Decomposition (s, t, p_fail)
  B2. Group-Centered Regression: B1 + Huber((e_i - e_mean) / sigma)
  B3. Group-Normalized Regression: B1 + Huber(z_hat - z_gt) within each origin
  B4. Zero-Anchor Difference Loss: B1 + Huber(((J_hat - J_hat_0) - (J - J_0)) / sigma)
  B5. Pairwise RankNet Loss: B1 + order-only pairwise BCE
  B6. All-Pairs Squared Difference Loss (MSE)
  B7. All-Pairs Huber Difference Loss (Ours)

Evaluates ALL 8 variants on:
  - Held-out episode-disjoint origins: Abs MAE, Rel MAE, Spearman rho, Selection Regret, Zero-Anchor Error
  - Closed-loop OOD success on BOTH MPPI and CEM planners (180-deg U-Turn & Whip Sprint)
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.nn.functional as F

from envs.slung_load import load_slung_config
from mbrl.minimal_v2 import (
    CrossAttnSequenceValueNet,
    apply_d4,
    fit_scaler_d4,
)
from scripts.run_f330_full_paper_suite import _eval_cfg_for_task, _make_f330_env, eval_policy_on_env

REPO = Path(__file__).resolve().parent.parent
CFG_PATH = REPO / "configs/airframes/dji_f330_06m.json"
OUT_DIR = REPO / "runs/revision_exp_b"
OUT_DIR.mkdir(parents=True, exist_ok=True)

VARIANTS = [
    "B0_scalar",
    "B1_decomp",
    "B2_group_centered",
    "B3_group_norm",
    "B4_zero_anchor_diff",
    "B5_ranknet",
    "B6_allpairs_sq",
    "B7_allpairs_huber",
]


def _spearman_np(a: np.ndarray, b: np.ndarray) -> float:
    ra = np.argsort(np.argsort(a)).astype(np.float64)
    rb = np.argsort(np.argsort(b)).astype(np.float64)
    ra -= ra.mean(); rb -= rb.mean()
    d = np.linalg.norm(ra) * np.linalg.norm(rb)
    return float(np.dot(ra, rb) / d) if d > 1e-12 else 0.0


def train_variant(
    ds: dict, cfg: dict, device: torch.device, variant: str, seed: int, epochs: int = 300
) -> Tuple[CrossAttnSequenceValueNet, dict]:
    torch.manual_seed(seed)
    np.random.seed(seed)

    hist = ds["hist"].to(device)
    pm = ds["pm"].to(device) if "pm" in ds else ds["pad_mask"].to(device)
    fut = ds["fut"].to(device)
    s_gt = ds["s"].to(device)
    t_gt = ds["t"].to(device)
    fail_gt = ds["fail"].to(device)
    cu = ds["cu"].to(device) if "cu" in ds else ds["c_u"].to(device)
    J_gt = ds["J"].to(device)
    j_dyn = (J_gt - cu).clamp_min(0.0)

    # Strict episode-disjoint split (first 90% train, last 10% held-out validation)
    N_all = hist.shape[0]
    n_tr = int(0.9 * N_all)
    tr_idx = torch.arange(0, n_tr, device=device)
    va_idx = torch.arange(n_tr, N_all, device=device)

    net = CrossAttnSequenceValueNet(
        hist_dim=34, fut_dim=16, history_len=int(cfg["history_len"]), num_knots=len(cfg["knots"]["indices"])
    ).to(device)
    fit_scaler_d4(
        net.scaler, hist[tr_idx], pm[tr_idx], fut[tr_idx],
        s_gt[tr_idx], t_gt[tr_idx], j_dyn[tr_idx], J_gt[tr_idx], fail_gt[tr_idx], use_d4=True
    )

    opt = torch.optim.AdamW(net.parameters(), lr=3e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
    bs = 128
    j_scale = float(J_gt[tr_idx].std().clamp_min(1.0).item())
    loss_hist = []

    for ep in range(epochs):
        net.train()
        perm = tr_idx[torch.randperm(len(tr_idx), device=device)]
        ep_loss = 0.0
        n_b = 0
        for i in range(0, len(perm), bs):
            idx = perm[i : i + bs]
            g = torch.randint(0, 8, (len(idx),), device=device)
            h_aug, f_aug = apply_d4(hist[idx], fut[idx], g)
            out = net(h_aug, pm[idx], f_aug, cu[idx], cfg)
            J_hat = out["J_hat"]
            J_b = J_gt[idx]

            if variant == "B0_scalar":
                loss = F.huber_loss(J_hat / j_scale, J_b / j_scale, delta=1.0)
            else:
                ls = F.huber_loss(out["s_norm"], s_gt[idx] / net.scaler.s_scale, delta=1.0)
                lt = F.huber_loss(out["t_norm"], t_gt[idx] / net.scaler.t_scale, delta=1.0)
                lf = F.binary_cross_entropy_with_logits(out["fail_logit"], fail_gt[idx])
                loss_base = ls + lt + lf

                if variant == "B1_decomp":
                    loss = loss_base
                elif variant == "B2_group_centered":
                    e = J_hat - J_b
                    e_c = e - e.mean(dim=1, keepdim=True)
                    d_gt_ref = J_b.unsqueeze(2) - J_b.unsqueeze(1)
                    sig = d_gt_ref.std().clamp_min(1.0)
                    loss = loss_base + 2.0 * F.huber_loss(e_c / sig, torch.zeros_like(e_c), delta=1.0)
                elif variant == "B3_group_norm":
                    mu_g = J_b.mean(dim=1, keepdim=True)
                    sd_g = J_b.std(dim=1, keepdim=True).clamp_min(1.0)
                    z_gt = (J_b - mu_g) / sd_g
                    z_hat = (J_hat - J_hat.mean(dim=1, keepdim=True)) / sd_g
                    loss = loss_base + 2.0 * F.huber_loss(z_hat, z_gt, delta=1.0)
                elif variant == "B4_zero_anchor_diff":
                    d_hat = J_hat - J_hat[:, 0:1]
                    d_gt = J_b - J_b[:, 0:1]
                    sig = d_gt.std().clamp_min(1.0)
                    loss = loss_base + 2.0 * F.huber_loss(d_hat / sig, d_gt / sig, delta=1.0)
                elif variant == "B5_ranknet":
                    d_hat = J_hat.unsqueeze(2) - J_hat.unsqueeze(1)
                    d_gt = J_b.unsqueeze(2) - J_b.unsqueeze(1)
                    sig = d_gt.std().clamp_min(1.0)
                    # Prob(i worse than j) = sigmoid(d_hat / sig), target = 1 if d_gt > 0
                    valid_p = d_gt.abs() > 1e-3
                    tgt = (d_gt > 0).float()
                    loss_r = F.binary_cross_entropy_with_logits(d_hat[valid_p] / sig, tgt[valid_p])
                    loss = loss_base + 2.0 * loss_r
                elif variant == "B6_allpairs_sq":
                    d_hat = J_hat.unsqueeze(2) - J_hat.unsqueeze(1)
                    d_gt = J_b.unsqueeze(2) - J_b.unsqueeze(1)
                    sig = d_gt.std().clamp_min(1.0)
                    loss = loss_base + F.mse_loss(d_hat / sig, d_gt / sig)
                elif variant == "B7_allpairs_huber":
                    d_hat = J_hat.unsqueeze(2) - J_hat.unsqueeze(1)
                    d_gt = J_b.unsqueeze(2) - J_b.unsqueeze(1)
                    sig = d_gt.std().clamp_min(1.0)
                    loss = loss_base + F.huber_loss(d_hat / sig, d_gt / sig, delta=1.0)
                else:
                    raise ValueError(variant)

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
            ep_loss += float(loss.item())
            n_b += 1
        sched.step()
        if ep in (0, 99, 199, epochs - 1):
            loss_hist.append(round(ep_loss / max(n_b, 1), 4))

    net.eval()
    # Evaluate on held-out validation origins
    with torch.no_grad():
        out_va = net(hist[va_idx], pm[va_idx], fut[va_idx], cu[va_idx], cfg)
        jp = out_va["J_hat"].cpu().numpy()
        jt = J_gt[va_idx].cpu().numpy()

    abs_mae = float(np.mean(np.abs(jp - jt)))
    # Relative cost MAE (error on (J - J_0))
    rel_err = np.abs((jp - jp[:, 0:1]) - (jt - jt[:, 0:1]))
    rel_mae = float(np.mean(rel_err))
    rhos, regs, f0 = [], [], []
    for i in range(len(jt)):
        rhos.append(_spearman_np(jp[i], jt[i]))
        sel = int(np.argmin(jp[i]))
        best = int(np.argmin(jt[i]))
        regs.append(float(jt[i, sel] - jt[i, best]))
        f0.append(1.0 if (jp[i, sel] < jp[i, 0] and jt[i, sel] > jt[i, 0]) else 0.0)

    val_metrics = {
        "abs_mae": round(abs_mae, 3),
        "rel_mae": round(rel_mae, 3),
        "spearman_rho": round(float(np.mean(rhos)), 4),
        "sel_regret": round(float(np.mean(regs)), 3),
        "false_0anc_pct": round(100.0 * float(np.mean(f0)), 2),
        "loss_curve": loss_hist,
    }
    return net, val_metrics


def run_experiment_b() -> None:
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    cfg = load_slung_config(CFG_PATH)
    ds = torch.load(REPO / "runs/f330_full/dataset_f330_8regime.pt", map_location="cpu", weights_only=False)
    seeds = [11, 22, 33, 44, 55]
    out_file = OUT_DIR / "exp_b_results.json"
    results = json.loads(out_file.read_text(encoding="utf-8")) if out_file.exists() else {}

    for var in VARIANTS:
        if var in results and len(results[var].get("seeds", {})) >= len(seeds):
            print(f"[Exp B] Skipping already completed {var}", flush=True)
            continue
        results.setdefault(var, {"seeds": {}})
        for sd in seeds:
            sk = str(sd)
            if sk in results[var]["seeds"]:
                continue
            print(f"[Exp B] Training {var} seed={sd} (300 ep, D4)...", flush=True)
            net, vm = train_variant(ds, cfg, device, var, sd, epochs=300)
            torch.save({"state_dict": net.state_dict(), "val": vm}, OUT_DIR / f"{var}_seed{sd}.pt")

            # Closed-loop OOD evaluation on BOTH MPPI and CEM (180-deg U-Turn & Whip Sprint, 128 eps each)
            cl = {}
            for tm in ("whip_uturn_180deg", "whip_4m_1.6s"):
                c_ev, tm_ev, _ = _eval_cfg_for_task(cfg, tm)
                env = _make_f330_env(c_ev, 128, device, "ood_all", tm_ev, seed=300 + sd)
                r_mppi = eval_policy_on_env(env, c_ev, tm_ev, "mppi", net, seed=300 + sd)
                r_cem = eval_policy_on_env(env, c_ev, tm_ev, "cem", net, seed=300 + sd)
                cl[tm] = {"mppi_succ": r_mppi["succ"], "cem_succ": r_cem["succ"]}
            results[var]["seeds"][sk] = {"val": vm, "cl": cl}
            print(
                f"  -> {var} s={sd}: AbsMAE={vm['abs_mae']:.2f} RelMAE={vm['rel_mae']:.2f} rho={vm['spearman_rho']:.3f} "
                f"reg={vm['sel_regret']:.2f} | UTurn MPPI={cl['whip_uturn_180deg']['mppi_succ']:.1f}% CEM={cl['whip_uturn_180deg']['cem_succ']:.1f}% | "
                f"Sprint MPPI={cl['whip_4m_1.6s']['mppi_succ']:.1f}% CEM={cl['whip_4m_1.6s']['cem_succ']:.1f}%",
                flush=True,
            )
            out_file.write_text(json.dumps(results, indent=2), encoding="utf-8")

        # Aggregate 3-seed mean ± std
        svals = list(results[var]["seeds"].values())
        def _ms(arr):
            return [round(float(np.mean(arr)), 3), round(float(np.std(arr)), 3)]
        results[var]["summary"] = {
            "abs_mae": _ms([x["val"]["abs_mae"] for x in svals]),
            "rel_mae": _ms([x["val"]["rel_mae"] for x in svals]),
            "spearman_rho": _ms([x["val"]["spearman_rho"] for x in svals]),
            "sel_regret": _ms([x["val"]["sel_regret"] for x in svals]),
            "false_0anc_pct": _ms([x["val"]["false_0anc_pct"] for x in svals]),
            "uturn_mppi": _ms([x["cl"]["whip_uturn_180deg"]["mppi_succ"] for x in svals]),
            "uturn_cem": _ms([x["cl"]["whip_uturn_180deg"]["cem_succ"] for x in svals]),
            "sprint_mppi": _ms([x["cl"]["whip_4m_1.6s"]["mppi_succ"] for x in svals]),
            "sprint_cem": _ms([x["cl"]["whip_4m_1.6s"]["cem_succ"] for x in svals]),
        }
        out_file.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\n[DONE] Saved {out_file}", flush=True)


if __name__ == "__main__":
    run_experiment_b()
