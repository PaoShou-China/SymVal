#!/usr/bin/env python3
"""5-seed bulky/irregular payload aerodynamic drag & combined-DR evaluation."""
from __future__ import annotations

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
from envs.slung_load_realistic import RealisticSlungEnv
from scripts.run_f330_full_paper_suite import (
    CKPT_DIR,
    SEEDS,
    HistTFActor,
    _eval_cfg_for_task,
    _load_critic,
    eval_policy_on_env,
)


def main() -> None:
    t0 = time.perf_counter()
    cfg = load_slung_config(str(REPO / "configs/airframes/dji_f330_06m.json"))
    dev = torch.device("cuda:0")
    af = cfg["airframe"]

    critics, htfs = {}, {}
    for sd in SEEDS:
        critics[sd] = _load_critic(CKPT_DIR / f"rel_tilt_seed{sd}.pt", dev)
        a = HistTFActor(34, 128, 4, 6).to(dev).eval()
        a.load_state_dict(torch.load(CKPT_DIR / f"hist_tf_seed{sd}.pt", map_location=dev, weights_only=False)["state_dict"])
        htfs[sd] = a

    tasks = ["straight_ood", "whip_uturn_180deg"]
    drags = [
        ("compact_1x", 0.0020),
        ("box_5x", 0.0100),
        ("box_10x", 0.0200),
        ("bulky_20x", 0.0400),
    ]

    out = {"by_drag": {}, "combined_dr_stress": {}}
    for tm in tasks:
        out["by_drag"][tm] = {}
        c_ev, tm_ev, _ = _eval_cfg_for_task(cfg, tm)
        for label, dp in drags:
            lqr_s, htf_s, our_s = [], [], []
            env = RealisticSlungEnv(
                c_ev,
                num_envs=320,
                device=str(dev),
                mass_split="ood_all",
                task_mode=tm_ev,
                seed=9300,
                hook_offset_m=float(af["hook_offset_m"]),
                action_delay_steps=int(af["action_delay_steps"]),
                motor_tau_range=tuple(af["motor_tau_range_s"]),
                thrust_eff_range=tuple(af["thrust_eff_range"]),
                wind_speed_max=2.5,
                gust_std=0.4,
                cable_damping_override=12.0,
                drag_quad_p_range=(dp, dp),
                drag_quad_p_log_uniform=False,
            )
            for sd in SEEDS:
                lqr_s.append(eval_policy_on_env(env, c_ev, tm_ev, "lqr_flat", seed=sd)["succ"])
                htf_s.append(eval_policy_on_env(env, c_ev, tm_ev, "hist_tf", model=htfs[sd], seed=sd)["succ"])
                our_s.append(eval_policy_on_env(env, c_ev, tm_ev, "cem", model=critics[sd], seed=sd)["succ"])
            del env
            torch.cuda.empty_cache()
            out["by_drag"][tm][label] = {
                "drag_quad_p": dp,
                "lqr": [round(float(np.mean(lqr_s)), 2), round(float(np.std(lqr_s)), 2)],
                "hist_tf": [round(float(np.mean(htf_s)), 2), round(float(np.std(htf_s)), 2)],
                "ours": [round(float(np.mean(our_s)), 2), round(float(np.std(our_s)), 2)],
            }
            print(
                f"[{tm:17s} | {label:10s} dp={dp:.3f}] "
                f"LQR={np.mean(lqr_s):5.1f} | HTF={np.mean(htf_s):5.1f} | Ours={np.mean(our_s):5.1f}+-{np.std(our_s):.1f}",
                flush=True,
            )

        # Combined Plan-A DR stress test (all randomized simultaneously + OOD mass/wind)
        lqr_c, htf_c, our_c = [], [], []
        env = RealisticSlungEnv(
            c_ev,
            num_envs=320,
            device=str(dev),
            mass_split="ood_all",
            task_mode=tm_ev,
            seed=9600,
            hook_offset_m=float(af["hook_offset_m"]),
            action_delay_steps=int(af["action_delay_steps"]),
            motor_tau_range=(0.012, 0.028),
            thrust_eff_range=(0.85, 1.08),
            wind_speed_max=3.5,
            gust_std=0.6,
            cable_damping_override=12.0,
            motor_asym_range=(0.95, 1.05),
            cable_dropout_prob=0.03,
            drag_quad_p_range=(0.001, 0.030),
            drag_quad_p_log_uniform=True,
            quad_drag_scale_range=(0.75, 1.25),
            hook_offset_range=(0.02, 0.07),
        )
        for sd in SEEDS:
            lqr_c.append(eval_policy_on_env(env, c_ev, tm_ev, "lqr_flat", seed=sd)["succ"])
            htf_c.append(eval_policy_on_env(env, c_ev, tm_ev, "hist_tf", model=htfs[sd], seed=sd)["succ"])
            our_c.append(eval_policy_on_env(env, c_ev, tm_ev, "cem", model=critics[sd], seed=sd)["succ"])
        del env
        torch.cuda.empty_cache()
        out["combined_dr_stress"][tm] = {
            "lqr": [round(float(np.mean(lqr_c)), 2), round(float(np.std(lqr_c)), 2)],
            "hist_tf": [round(float(np.mean(htf_c)), 2), round(float(np.std(htf_c)), 2)],
            "ours": [round(float(np.mean(our_c)), 2), round(float(np.std(our_c)), 2)],
        }
        print(
            f"[{tm:17s} | COMBINED_DR_STRESS] "
            f"LQR={np.mean(lqr_c):5.1f} | HTF={np.mean(htf_c):5.1f} | Ours={np.mean(our_c):5.1f}+-{np.std(our_c):.1f}",
            flush=True,
        )

    out["elapsed_s"] = round(time.perf_counter() - t0, 1)
    out_path = REPO / "runs/exp_133716/bulky_payload_drag_5seed.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"SAVED {out_path} ({out['elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()
