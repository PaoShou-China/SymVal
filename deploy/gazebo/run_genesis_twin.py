#!/usr/bin/env python3
"""1:1 Genesis paired twin benchmark matching `deploy/gazebo/run_gazebo_closed_loop.py` exactly.

Runs the exact same 20 OOD episodes (5 canonical tasks x 4 OOD conditions: identical payload mass,
thrust efficiency eta, motor lag tau_m, wind_xy, obs noise, 1-step delay, and rel_tilt_seed11.pt)
in Genesis `RealisticSlungEnv` so Genesis vs. Gazebo Sim 8 (DART 400 Hz) can be compared 1:1.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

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
from mbrl.slung_control import KnotDecoder, compute_action_cost

PAIRED_TASKS = ["straight_ood", "turn_ood", "whip_4m_1.6s", "whip_uturn_180deg", "whip_climb_3d"]
PAIRED_CONDITIONS = [
    (0.08, 0.96, 0.030, (1.2, 0.4)),
    (0.12, 1.02, 0.028, (-1.4, 0.7)),
    (0.60, 0.94, 0.032, (1.5, -0.6)),
    (0.65, 0.98, 0.030, (1.2, 0.8)),
]


@torch.no_grad()
def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = load_slung_config(REPO_ROOT / "configs/slung_load.json")
    ck = torch.load(REPO_ROOT / "runs/v2_full/realistic/rel_tilt_seed11.pt", map_location=device, weights_only=False)
    critic = CrossAttnSequenceValueNet(34, 16).to(device).eval()
    critic.load_state_dict(ck.get("state_dict", ck.get("model", ck)))
    decoder = KnotDecoder(cfg, device)

    B = len(PAIRED_CONDITIONS)
    masses = torch.tensor([c[0] for c in PAIRED_CONDITIONS], dtype=torch.float32, device=device)
    etas = torch.tensor([c[1] for c in PAIRED_CONDITIONS], dtype=torch.float32, device=device)
    taus = torch.tensor([c[2] for c in PAIRED_CONDITIONS], dtype=torch.float32, device=device)
    winds = torch.tensor([[c[3][0], c[3][1], 0.0] for c in PAIRED_CONDITIONS], dtype=torch.float32, device=device)

    results = []
    for task in PAIRED_TASKS:
        c_ev, tm_ev = make_canonical_eval_cfg(cfg, task)
        env = RealisticSlungEnv(
            num_envs=B,
            cfg=c_ev,
            mass_split="ood_all",
            task_mode=tm_ev,
            device=device,
            seed=11,
            enable_obs_noise=True,
            enable_gust_noise=False,
            action_delay_steps=1,
            hook_offset_m=0.05,
        )
        ep_steps = int(c_ev["tasks"]["turn" if tm_ev == "turn_ood" else "straight"]["episode_steps"])

        for planner in ("lqr_flat", "cem"):
            env.reset(masses=masses)
            env.thrust_eff.copy_(etas)
            env.motor_asym.fill_(1.0)
            env.motor_tau.copy_(taus)
            env.wind_mean.copy_(winds)
            env.wind_gust.zero_()

            lqr = NominalLQRFlatnessController(B, c_ev, device=device)
            lqr.reset()
            obs_tr = ObsV2Tracker(B, float(c_ev["dt"]), device=device)
            hist_buf = HistoryBuffer(B, int(c_ev["history_len"]), 34, device=device)
            s0 = env.get_noisy_state_dict()
            hist_buf.reset()
            hist_buf.push(obs_tr.reset(s0))

            mppi = None
            gen = torch.Generator(device=device).manual_seed(11)
            if planner == "cem":
                mppi = MinimalResidualMPPI(
                    c_ev, decoder, device=device, ess_target=8.0, two_stage=True,
                    refine_scale=0.40, top3_guard=True, stage1_mode="cem_elite",
                    stage2_mode="cem_elite", elite_k=6,
                )

            pos_errs = [[] for _ in range(B)]
            swings = [[] for _ in range(B)]
            for _ in range(ep_steps):
                sd_true = env.get_state_dict()
                sd_n = env.get_noisy_state_dict()
                e_p = (sd_true["payload_pos"] - sd_true["p_ref"]).norm(dim=-1).cpu().numpy()
                sw = np.degrees(sd_true["swing_angle"].cpu().numpy())
                for i in range(B):
                    pos_errs[i].append(float(e_p[i]))
                    swings[i].append(float(sw[i]))

                a_fb = lqr.act(sd_n)
                delta_a = torch.zeros_like(a_fb)
                if mppi is not None:
                    hist_buf.push(obs_tr.step_obs(sd_n))
                    hist, pm = hist_buf.get()
                    rp = env.get_ref_preview(decoder.knot_indices)
                    _, R_y2w = extract_yaw_rot(sd_n["drone_R"])
                    kv_cache, vm4 = critic.encode_history(hist, pm)

                    def score_fn(dk: torch.Tensor, dU: torch.Tensor) -> torch.Tensor:
                        fut = build_residual_future_tokens(
                            dk, rp, sd_n["drone_pos"], decoder.knot_indices, float(c_ev["dt"]), drone_R=sd_n["drone_R"]
                        )
                        c_u = compute_action_cost(dU, torch.zeros((B, dU.shape[1], 3), device=device), c_ev)
                        return critic.score_from_cache(kv_cache, vm4, fut, c_u, c_ev)["J_hat"]

                    da_yaw, _ = mppi.select(B, score_fn, generator=gen, use_zero_anchor=True)
                    delta_a = (R_y2w @ da_yaw[..., None]).squeeze(-1)

                env.step((a_fb + delta_a).clamp(-8.0, 8.0))

            for i, (mp, eta, tau_m, wind) in enumerate(PAIRED_CONDITIONS):
                succ = bool(env.settled[i].item() and not env.failed[i].item())
                crashed = bool(env.failed[i].item())
                errs_i = np.asarray(pos_errs[i])
                sw_i = np.asarray(swings[i])
                rec = {
                    "task": task,
                    "planner": planner,
                    "payload_mass_kg": mp,
                    "thrust_eff": eta,
                    "tau_m_s": tau_m,
                    "wind_xy_mps": list(wind),
                    "success": succ,
                    "crashed": crashed,
                    "rmse_m": round(float(np.sqrt(np.mean(errs_i**2))), 4),
                    "final_err_m": round(float(errs_i[-1]), 4),
                    "max_swing_deg": round(float(np.max(sw_i)), 2),
                }
                results.append(rec)

    summary = {}
    for pl in ("lqr_flat", "cem"):
        sub = [r for r in results if r["planner"] == pl]
        summary[pl] = {
            "overall_succ_pct": round(100.0 * sum(r["success"] for r in sub) / len(sub), 1),
            "overall_crash_pct": round(100.0 * sum(r["crashed"] for r in sub) / len(sub), 1),
            "mean_rmse_m": round(float(np.mean([r["rmse_m"] for r in sub])), 4),
            "mean_max_swing_deg": round(float(np.mean([r["max_swing_deg"] for r in sub])), 2),
            "per_task_succ_pct": {
                t: round(
                    100.0
                    * sum(r["success"] for r in sub if r["task"] == t)
                    / max(sum(1 for r in sub if r["task"] == t), 1),
                    1,
                )
                for t in PAIRED_TASKS
            },
        }
    print("=== GENESIS 1:1 TWIN 20-EPISODE SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)

    out_path = REPO_ROOT / "runs/v2_full/genesis_1to1_twin_results.json"
    out_path.write_text(
        json.dumps({"simulator": "Genesis 1.4.7 CUDA (1:1 twin)", "summary": summary, "episodes": results}, indent=2),
        encoding="utf-8",
    )
    print(f"[saved] {out_path}", flush=True)


if __name__ == "__main__":
    main()
