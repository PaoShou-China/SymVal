#!/usr/bin/env python3
"""Evaluate existing 5-seed DR-PPO checkpoints across all 10 realistic F330 tasks (Table III)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from envs.slung_load import load_slung_config
from scripts.run_f330_full_paper_suite import (
    ResidualDRPPO,
    _eval_cfg_for_task,
    _make_f330_env,
    eval_policy_on_env,
)

TASKS_10 = [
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


def main() -> None:
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    cfg = load_slung_config(ROOT / "configs/airframes/dji_f330_06m.json")
    seeds = [11, 22, 33, 44, 55]

    actors = {}
    for sd in seeds:
        ck = torch.load(ROOT / f"runs/f330_full/ckpts/residual_dr_ppo_seed{sd}.pt", map_location=device, weights_only=False)
        actor = ResidualDRPPO(34 * 4).to(device).eval()
        actor.load_state_dict(ck["state_dict"] if "state_dict" in ck else ck)
        actors[sd] = actor

    per_task: dict = {}
    per_seed_means = {sd: [] for sd in seeds}
    for task in TASKS_10:
        c_t, tm_t, _ = _eval_cfg_for_task(cfg, task)
        vals = []
        for sd in seeds:
            env = _make_f330_env(c_t, 320, device, "ood_all", tm_t, seed=7000 + sd)
            r = eval_policy_on_env(env, c_t, tm_t, "dr_ppo", actors[sd], seed=7000 + sd)
            s_val = float(r["succ"])
            vals.append(s_val)
            per_seed_means[sd].append(s_val)
        per_task[task] = [round(float(np.mean(vals)), 2), round(float(np.std(vals)), 2)]
        print(f"  [DR-PPO 5s] {task:20s}: {per_task[task][0]:.1f}±{per_task[task][1]:.1f}%", flush=True)

    nom5 = [np.mean([per_seed_means[sd][i] for i in range(5)]) for sd in seeds]
    whip5 = [np.mean([per_seed_means[sd][i] for i in range(5, 10)]) for sd in seeds]
    all10 = [np.mean(per_seed_means[sd]) for sd in seeds]
    out = {
        "seeds": seeds,
        "episodes_per_task_per_seed": 320,
        "per_task": per_task,
        "nominal_5_mean": [round(float(np.mean(nom5)), 2), round(float(np.std(nom5)), 2)],
        "whip_5_mean": [round(float(np.mean(whip5)), 2), round(float(np.std(whip5)), 2)],
        "mean_10task": [round(float(np.mean(all10)), 2), round(float(np.std(all10)), 2)],
    }
    out_p = ROOT / "runs/exp_133716/ppo_5seed_10task.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[DONE] Saved {out_p}: 10-Task Mean = {out['mean_10task'][0]:.1f}±{out['mean_10task'][1]:.1f}%", flush=True)


if __name__ == "__main__":
    main()
