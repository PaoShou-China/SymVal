#!/usr/bin/env python3
"""Zero-retraining cost-weight sensitivity test + fair bandwidth-tuned L1-LQR audit (5 seeds)."""
from __future__ import annotations

import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from envs.slung_load import load_slung_config
from mbrl.minimal_v2 import (
    MinimalResidualMPPI,
    NominalLQRFlatnessController,
    ObsV2Tracker,
    build_residual_future_tokens,
    extract_yaw_rot,
)
from mbrl.seq_value import HistoryBuffer
from mbrl.slung_control import KnotDecoder, compute_action_cost
from scripts.run_f330_full_paper_suite import (
    CKPT_DIR,
    FIVE_TASKS,
    L1AdaptiveEstimator,
    SEEDS,
    _eval_cfg_for_task,
    _load_critic,
    _make_f330_env,
)


def _eval_symval_with_weights(env, cfg_base: dict, model, seed: int, cfg_mod: dict) -> dict:
    device = env.device
    B = env.num_envs
    dt = float(cfg_mod["dt"])
    fb = NominalLQRFlatnessController(B, cfg_base, device)
    tr = ObsV2Tracker(B, dt, device, ema_beta=0.40, yaw_aligned=True)
    hb = HistoryBuffer(B, int(cfg_mod["history_len"]), 34, device)
    dec = KnotDecoder(cfg_mod, device)
    mppi = MinimalResidualMPPI(
        cfg_mod, dec, device,
        ess_target=8.0, two_stage=True, refine_scale=0.40, top3_guard=True,
        stage1_mode="cem_elite", stage2_mode="cem_elite", elite_k=6,
    )
    gen = torch.Generator(device=device).manual_seed(seed + 3030)

    # Sync cost weight buffers inside model to cfg_mod (zero retraining!)
    model._cost_q_buf.copy_(torch.tensor(cfg_mod["cost"]["q_stage"], dtype=torch.float32, device=device))
    model._cost_p_buf.copy_(torch.tensor(cfg_mod["cost"]["p_terminal"], dtype=torch.float32, device=device))
    model._cost_buf_synced = True

    env.generator.manual_seed(seed + 999)
    env.reset()
    fb.reset()
    s0 = env.get_noisy_state_dict()
    hb.reset()
    hb.push(tr.reset(s0))

    sq_err = torch.zeros(B, device=device)
    cnt = torch.zeros(B, device=device)
    max_sw = torch.zeros(B, device=device)
    effort = torch.zeros(B, device=device)

    max_steps = int(env.max_steps.max().item())
    for st in range(max_steps):
        if not env.active.any():
            break
        s_true = env.get_state_dict()
        sn = env.get_noisy_state_dict()
        if st > 0:
            hb.push(tr.step_obs(sn, env.active))
        act_f = env.active.float()
        perr = (s_true["payload_pos"] - s_true["p_ref"]).norm(dim=-1)
        sq_err += (perr * perr) * act_f
        cnt += act_f
        max_sw = torch.maximum(max_sw, s_true["swing_angle"] * act_f)

        a_fb = fb.act(sn)
        h, pm = hb.get()
        rp = env.get_ref_preview(dec.knot_indices)
        kv, vm = model.encode_history(h, pm)
        dp, dR = sn["drone_pos"], sn["drone_R"]

        def _sc(dkc, dUc):
            ft = build_residual_future_tokens(dkc, rp, dp, dec.knot_indices, dt, drone_R=dR)
            cu = compute_action_cost(dUc, torch.zeros((B, dUc.shape[1], 3), device=device), cfg_mod)
            return model.score_from_cache(kv, vm, ft, cu, cfg_mod)["J_hat"]

        da_y, _ = mppi.select(B, _sc, generator=gen, use_zero_anchor=True)
        _, r_y2w = extract_yaw_rot(dR)
        a_cmd = a_fb + torch.einsum("bij,bj->bi", r_y2w, da_y)
        effort += (a_cmd.norm(dim=-1) ** 2) * dt * act_f
        env.step(a_cmd)

    rmse = torch.sqrt(sq_err / cnt.clamp_min(1.0)).mean().item()
    return {
        "succ": float(env.settled.float().mean().item() * 100.0),
        "rmse_m": float(rmse),
        "max_swing_deg": float(np.degrees(max_sw.mean().item())),
        "effort": float(effort.mean().item()),
    }


def _eval_l1_tuned(env, c_ev: dict, seed: int, alpha_s: float, omega_c: float, clip: float) -> float:
    device = env.device
    B = env.num_envs
    dt = float(c_ev["dt"])
    fb = NominalLQRFlatnessController(B, c_ev, device)
    l1 = L1AdaptiveEstimator(B, dt, device, alpha_s=alpha_s, omega_c=omega_c, clip=clip)
    env.generator.manual_seed(seed + 999)
    env.reset()
    fb.reset()
    l1.reset()
    a_prev = torch.zeros((B, 3), device=device)
    max_steps = int(env.max_steps.max().item())
    for _ in range(max_steps):
        if not env.active.any():
            break
        sn = env.get_noisy_state_dict()
        a_fb = fb.act(sn)
        sig = l1.update(sn["drone_vel"], a_prev)
        a_cmd = a_fb - sig
        a_prev = a_cmd.clamp(-5.0, 6.0)
        env.step(a_cmd)
    return float(env.settled.float().mean().item() * 100.0)


def main() -> None:
    t0 = time.perf_counter()
    device = torch.device("cuda:0")
    cfg = load_slung_config(REPO / "configs/airframes/dji_f330_06m.json")
    out_dir = REPO / "runs/exp_133716"
    out_dir.mkdir(parents=True, exist_ok=True)

    # ── Part 1: Zero-Retraining Cost-Weight Sensitivity (5 seeds x 320 eps on whip_uturn_180deg) ──
    print("=== PART 1: Zero-Retraining Cost-Weight Sensitivity (whip_uturn_180deg, 5 seeds) ===", flush=True)
    models = {sd: _load_critic(CKPT_DIR / f"rel_tilt_seed{sd}.pt", device) for sd in SEEDS}
    c_ut, tm_ut, yaw_ut = _eval_cfg_for_task(cfg, "whip_uturn_180deg")
    env_ut = _make_f330_env(c_ut, 320, device, "ood_all", tm_ut, 9200, yaw120=yaw_ut)

    weight_presets = {
        "default_bryson": {"q_stage": [2.0, 0.5, 1.2, 0.3], "p_terminal": [4.0, 1.5, 2.5, 0.8], "w_action": 0.015},
        "equal_unit":     {"q_stage": [1.0, 1.0, 1.0, 1.0], "p_terminal": [2.0, 2.0, 2.0, 2.0], "w_action": 0.015},
        "swing_0.5x":     {"q_stage": [2.0, 0.5, 0.6, 0.15], "p_terminal": [4.0, 1.5, 1.25, 0.4], "w_action": 0.015},
        "swing_2.0x":     {"q_stage": [2.0, 0.5, 2.4, 0.6], "p_terminal": [4.0, 1.5, 5.0, 1.6], "w_action": 0.015},
        "pos_2.0x":       {"q_stage": [4.0, 0.5, 1.2, 0.3], "p_terminal": [8.0, 1.5, 2.5, 0.8], "w_action": 0.015},
        "action_3.0x":    {"q_stage": [2.0, 0.5, 1.2, 0.3], "p_terminal": [4.0, 1.5, 2.5, 0.8], "w_action": 0.045},
    }
    weight_res = {}
    for wname, wspec in weight_presets.items():
        c_mod = copy.deepcopy(c_ut)
        c_mod["cost"].update(wspec)
        per_s = [_eval_symval_with_weights(env_ut, c_ut, models[sd], sd, c_mod) for sd in SEEDS]
        weight_res[wname] = {
            "succ_mean": round(float(np.mean([x["succ"] for x in per_s])), 2),
            "succ_std": round(float(np.std([x["succ"] for x in per_s])), 2),
            "rmse_m": round(float(np.mean([x["rmse_m"] for x in per_s])), 3),
            "max_swing_deg": round(float(np.mean([x["max_swing_deg"] for x in per_s])), 2),
            "effort": round(float(np.mean([x["effort"] for x in per_s])), 1),
        }
        print(f"  [Weight {wname:15s}] succ={weight_res[wname]['succ_mean']:5.2f}±{weight_res[wname]['succ_std']:4.2f}% | RMSE={weight_res[wname]['rmse_m']:.3f}m | swing={weight_res[wname]['max_swing_deg']:.1f}deg | eff={weight_res[wname]['effort']:.1f}", flush=True)
    del env_ut; torch.cuda.empty_cache()

    # ── Part 2: Fair Bandwidth-Tuned L1-LQR Audit (sweep omega_c, then 5-seed x 5-task) ──
    print("=== PART 2: Fair Bandwidth-Tuned L1-LQR Audit ===", flush=True)
    c_st, tm_st, _ = _eval_cfg_for_task(cfg, "straight_ood")
    env_st = _make_f330_env(c_st, 320, device, "ood_all", tm_st, 9100)
    sweep = {}
    best_cfg, best_s = (5.0, 2.0, 2.5), -1.0
    for alpha_s, omega_c, clip in [(5.0, 1.5, 2.0), (5.0, 2.5, 2.5), (5.0, 4.0, 2.5), (8.0, 6.0, 3.0), (10.0, 12.0, 3.5)]:
        s_val = _eval_l1_tuned(env_st, c_st, 11, alpha_s, omega_c, clip)
        k = f"a{alpha_s}_w{omega_c}_c{clip}"
        sweep[k] = round(s_val, 2)
        print(f"  [L1 sweep {k:16s}] straight_ood={s_val:5.1f}%", flush=True)
        if s_val > best_s:
            best_s = s_val
            best_cfg = (alpha_s, omega_c, clip)
    del env_st; torch.cuda.empty_cache()

    print(f"  -> Best L1-LQR config: alpha_s={best_cfg[0]}, omega_c={best_cfg[1]}, clip={best_cfg[2]} ({best_s:.1f}%)", flush=True)
    l1_5task = {}
    for tm in FIVE_TASKS:
        c_ev, tm_ev, yaw120 = _eval_cfg_for_task(cfg, tm)
        env = _make_f330_env(c_ev, 320, device, "ood_all", tm_ev, 9100, yaw120=yaw120)
        vals = [_eval_l1_tuned(env, c_ev, sd, *best_cfg) for sd in SEEDS]
        l1_5task[tm] = {"mean": round(float(np.mean(vals)), 2), "std": round(float(np.std(vals)), 2)}
        print(f"  [L1 tuned 5s] {tm:18s}: {l1_5task[tm]['mean']:5.2f}±{l1_5task[tm]['std']:4.2f}%", flush=True)
        del env; torch.cuda.empty_cache()
    l1_5task["mean_5task"] = round(float(np.mean([l1_5task[t]["mean"] for t in FIVE_TASKS])), 2)
    print(f"  -> L1-LQR tuned 5-task mean: {l1_5task['mean_5task']:.2f}%", flush=True)

    report = {
        "weight_sensitivity_uturn_5seed": weight_res,
        "l1_bandwidth_sweep": sweep,
        "l1_best_params": {"alpha_s": best_cfg[0], "omega_c": best_cfg[1], "clip": best_cfg[2]},
        "l1_tuned_5task_5seed": l1_5task,
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    out_p = out_dir / "weight_and_l1_audit.json"
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[DONE] Saved {out_p} in {report['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
