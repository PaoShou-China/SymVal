"""Stage 3 E17 Cross-Engine Zero-Shot Sim-to-Sim Transfer: Genesis 1.4.7 -> MuJoCo RK4 Native Tendon.

Transfers ALL 5 Genesis-trained seeds (11, 22, 33, 44, 55) ZERO-SHOT (zero fine-tuning) into
the completely independent MuJoCo RK4 native unilateral inextensible spatial-tendon simulator
(stiffness=0, damping=0, exact efc_force tension & severe_slack) in BOTH:
  - Clean MuJoCo (Straight, Turn, Reverse -3.5 m, Yaw +120 deg)
  - Full 5-Effect Realistic MuJoCo (Straight, Turn, Reverse -3.5 m, Yaw +120 deg)
across all 6 unseen OOD/holdout masses {0.08, 0.12, 0.25, 0.45, 0.60, 0.65} kg.
"""

from __future__ import annotations

import copy
import json
import math
import time
from pathlib import Path
from typing import List

import numpy as np
import torch

from envs.slung_load import load_slung_config
from envs.slung_load_mujoco import MuJoCoSlungEnv
from mbrl.minimal_v2 import (
    CrossAttnSequenceValueNet,
    MinimalResidualMPPI,
    NominalLQRFlatnessController,
    ObsV2Tracker,
    build_residual_future_tokens,
    extract_yaw_rot,
)
from mbrl.seq_value import HistoryBuffer
from mbrl.slung_control import GeometricSlungController, KnotDecoder, compute_action_cost, compute_step_components


@torch.no_grad()
def eval_mujoco_case(
    cfg: dict,
    task_id: int,
    yaw_rad: float,
    chassis_name: str,
    model: CrossAttnSequenceValueNet | None,
    device: torch.device,
    masses: List[float],
    realistic: bool = False,
) -> dict:
    decoder = KnotDecoder(cfg, device)
    knot_idx = decoder.knot_indices
    L, dt = int(cfg["history_len"]), float(cfg["dt"])
    max_T = int(cfg["tasks"]["turn" if task_id == 1 else "straight"]["episode_steps"])
    q_vec = torch.tensor(cfg["cost"]["q_stage"], device=device)
    fail_ub = float((torch.tensor(cfg["cost"]["fail_step_floor"], device=device) * q_vec).sum().item())

    # Deterministic realistic disturbance scenarios per mass (covering wind + eff sag + motor lag + noise)
    wind_table = [(1.8, -1.0), (-1.5, 1.4), (0.8, 1.9), (-2.0, -0.8), (1.3, 1.5), (-1.2, -1.6)]
    eff_table = [0.92, 1.03, 0.90, 0.96, 0.89, 1.02]
    tau_table = [0.026, 0.032, 0.030, 0.034, 0.028, 0.033]

    succs, fails, costs, rmses, sets, sw_pks, sw_terms, slacks = [], [], [], [], [], [], [], []
    for i_m, mp in enumerate(masses):
        env = MuJoCoSlungEnv(
            cfg, device, yaw_rad=yaw_rad, cable_mode="native_tendon", realistic=realistic,
            hook_offset_m=0.05, action_delay_steps=1, motor_tau=tau_table[i_m % len(tau_table)],
            thrust_eff=eff_table[i_m % len(eff_table)], wind_xy=wind_table[i_m % len(wind_table)],
            enable_obs_noise=realistic, seed=7000 + i_m,
        )
        fb = GeometricSlungController(1, cfg, device) if chassis_name == "geo" else NominalLQRFlatnessController(1, cfg, device)
        tr = ObsV2Tracker(1, dt, device, ema_beta=(0.40 if realistic else 1.0), yaw_aligned=True)
        hb = HistoryBuffer(1, L, 34, device)
        mppi = MinimalResidualMPPI(cfg, decoder, device, noise_std=(1.1, 1.1, 0.8) if realistic else (1.0, 1.0, 0.7), noise_clip=2.5, temperature=0.50, num_samples=64)
        mg = torch.Generator(device=device).manual_seed(91777)

        env.reset(mp, task_id=task_id)
        fb.reset(); hb.reset()
        sn = env.get_noisy_state_dict() if realistic else env.get_state_dict()
        hb.push(tr.reset(sn))
        tot_c, pe_sq, sw_pk, sw_t_sq, sw_t_cnt, ex_n = 0.0, 0.0, 0.0, 0.0, 0, 0

        for step in range(max_T):
            a_fb = fb.act(sn)
            if model is not None:
                rp = env.get_ref_preview(knot_idx)
                hc, pmc = hb.get()
                kv, vm = model.encode_history(hc, pmc)
                dp, dR = sn["drone_pos"], sn["drone_R"]
                def _sc(dkc, dUc):
                    ft = build_residual_future_tokens(dkc, rp, dp, knot_idx, dt, drone_R=dR)
                    cu = compute_action_cost(dUc, torch.zeros((1, dUc.shape[1], 3), device=device), cfg)
                    return model.score_from_cache(kv, vm, ft, cu, cfg)["J_hat"]
                da_y, _ = mppi.select(1, _sc, generator=mg, use_zero_anchor=True)
                _, r_y2w = extract_yaw_rot(dR)
                act = a_fb + torch.einsum("bij,bj->bi", r_y2w, da_y)
            else:
                act = a_fb

            s_true, failed = env.step(act)
            sn = env.get_noisy_state_dict() if realistic else s_true
            hb.push(tr.step_obs(sn))
            if failed:
                tot_c += fail_ub * (max_T - step)
                break
            ex_n += 1
            pe = float((s_true["payload_pos"] - s_true["p_ref"]).norm().item())
            th = float(s_true["swing_angle"].item())
            pe_sq += pe * pe
            sw_pk = max(sw_pk, math.degrees(th))
            if step >= max_T - 100:
                sw_t_sq += th * th
                sw_t_cnt += 1
            comp = compute_step_components(s_true["payload_pos"], s_true["payload_vel"], s_true["swing_angle"], s_true["swing_vel"], s_true["p_ref"], s_true["v_ref"], cfg)
            tot_c += float((comp * q_vec).sum().item())

        succs.append(1.0 if (env.settled and not env.failed) else 0.0)
        fails.append(1.0 if env.failed else 0.0)
        costs.append(tot_c)
        rmses.append(math.sqrt(pe_sq / max(ex_n, 1)))
        sw_pks.append(sw_pk)
        sw_terms.append(math.degrees(math.sqrt(sw_t_sq / max(sw_t_cnt, 1))))
        slacks.append(env.slack_total * dt)
        if env.settled and not env.failed:
            sets.append(env.settle_step * dt)

    return {
        "success_rate": round(float(np.mean(succs)), 4),
        "fail_rate": round(float(np.mean(fails)), 4),
        "settle_time_s": round(float(np.mean(sets)), 3) if sets else float("nan"),
        "fixed_horizon_cost": round(float(np.mean(costs)), 2),
        "payload_rmse_m": round(float(np.mean(rmses)), 4),
        "swing_peak_deg": round(float(np.mean(sw_pks)), 2),
        "swing_terminal_rms_deg": round(float(np.mean(sw_terms)), 2),
        "slack_time_s": round(float(np.mean(slacks)), 4),
    }


def _agg(rows: List[dict]) -> dict:
    out = {}
    for k in ("success_rate", "fail_rate", "settle_time_s", "fixed_horizon_cost", "payload_rmse_m", "swing_peak_deg", "swing_terminal_rms_deg", "slack_time_s"):
        vals = [float(r[k]) for r in rows if math.isfinite(float(r[k]))]
        if vals:
            out[k] = {"mean": round(float(np.mean(vals)), 4), "std": round(float(np.std(vals)), 4)}
    return out


def main() -> None:
    t0 = time.perf_counter()
    device = torch.device("cuda:0")
    out_dir = Path("runs/v2_full/mujoco_sim2sim")
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = copy.deepcopy(load_slung_config())
    cfg["cable_damping"] = 12.0
    masses = [0.08, 0.12, 0.25, 0.45, 0.60, 0.65]
    seeds = [11, 22, 33, 44, 55]

    c_rev = copy.deepcopy(cfg); c_rev["tasks"]["straight"]["goal_payload"] = [-3.5, 0.0, 1.0]
    c_whip = copy.deepcopy(cfg)
    c_whip["tasks"]["straight"]["goal_payload"] = [4.0, 0.0, 1.0]
    c_whip["tasks"]["straight"]["move_duration_s"] = 1.6
    c_whip["tasks"]["straight"]["episode_steps"] = 300
    c_whip["acceptance"]["corridor_xy_margin_m"] = 3.0
    c_whip["acceptance"]["severe_slack_single_steps"] = 35
    c_whip["acceptance"]["severe_slack_total_steps"] = 70
    c_whip["acceptance"]["severe_slack_max_events"] = 10
    cases = [
        ("straight_ood", cfg, 0, 0.0),
        ("turn_ood", cfg, 1, 0.0),
        ("reverse_negX_3.5m", c_rev, 0, 0.0),
        ("yaw_120deg", cfg, 0, math.radians(120.0)),
        ("whip_4m_1.6s", c_whip, 0, 0.0),
    ]

    report = {"cable_mode": "native_tendon (stiffness=0, damping=0, RK4)", "masses": masses}
    for regime, realistic, ckpt_tpl in [
        ("clean_mujoco", False, "runs/v2_full/clean/seed{sd}.pt"),
        ("realistic_mujoco", True, "runs/v2_full/realistic/tilt_seed{sd}.pt"),
    ]:
        models = {}
        for sd in seeds:
            m = CrossAttnSequenceValueNet(34, 16, int(cfg["history_len"]), len(cfg["knots"]["indices"])).to(device)
            m.load_state_dict(torch.load(ckpt_tpl.format(sd=sd), map_location=device, weights_only=False)["state_dict"])
            m.eval()
            models[sd] = m
        res_reg = {}
        for nm, c_case, tid, yr in cases:
            r_geo = eval_mujoco_case(c_case, tid, yr, "geo", None, device, masses, realistic=realistic)
            r_lqr = eval_mujoco_case(c_case, tid, yr, "lqr_flat", None, device, masses, realistic=realistic)
            s_rows = [eval_mujoco_case(c_case, tid, yr, "lqr_flat", models[sd], device, masses, realistic=realistic) for sd in seeds]
            res_reg[nm] = {"geo": r_geo, "lqr_flat": r_lqr, "genesis_to_mujoco_5seed": _agg(s_rows)}
            ag = res_reg[nm]["genesis_to_mujoco_5seed"]
            print(
                f"[E17 {regime:16s} | {nm:17s}] Geo={r_geo['success_rate']*100:5.1f}%({r_geo['fixed_horizon_cost']:6.1f}) "
                f"LQR={r_lqr['success_rate']*100:5.1f}%({r_lqr['fixed_horizon_cost']:6.1f}) | "
                f"Gen->MJ(5s)={ag['success_rate']['mean']*100:5.1f}%({ag['fixed_horizon_cost']['mean']:6.1f}+-{ag['fixed_horizon_cost']['std']:4.1f}, f={ag['fail_rate']['mean']*100:3.1f}%)",
                flush=True,
            )
        report[regime] = res_reg

    report["total_wall_s"] = round(time.perf_counter() - t0, 1)
    (out_dir / "mujoco_sim2sim_results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[STAGE 3 MUJOCO SIM2SIM COMPLETE in {report['total_wall_s']}s] -> {out_dir / 'mujoco_sim2sim_results.json'}", flush=True)


if __name__ == "__main__":
    main()
