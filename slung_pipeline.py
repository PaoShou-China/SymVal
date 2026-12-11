"""Unified CLI pipeline for slung-load sequence-value predictive control (G1-G5 + audit).

Subcommands:
  g1      Evaluate geometric baseline & train/evaluate task-matched Actor (straight + turn).
  collect Collect same-origin 32-branch dataset with source-episode splits.
  g2      Train & evaluate offline action selection models (A-F) + necessity diagnostics.
  g3      Closed-loop evaluation comparing geometric, actor, nominal MPPI, and value MPPIs.
  g4      Terminal mechanism ablation (no terminal / aux-only / full terminal in planning).
  g5      TILT bounded distribution tilting vs uniform (same total simulation budget).
  audit   Independent recomputation of branch labels, splits, and closed-loop metrics.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

from envs.slung_load import (
    SlungLoadEnv,
    load_slung_config,
    sample_payload_masses,
    slung_reference,
    swing_metrics_from_cable,
)
from mbrl.seq_value import (
    HistoryBuffer,
    SequenceValueNet,
    build_future_tokens,
    compute_value_loss,
)
from mbrl.slung_control import (
    GeometricSlungController,
    KnotDecoder,
    NominalSlungRollout,
    SlungActor,
    SlungMPPI,
    combine_total_cost,
    compute_action_cost,
    compute_branch_labels,
    compute_step_components,
)


def _config_hash(cfg: dict) -> str:
    return hashlib.sha256(json.dumps(cfg, sort_keys=True).encode("utf-8")).hexdigest()[:16]


def _ensure_new_dir(path: Path, allow_existing: bool = False) -> Path:
    if path.exists() and not allow_existing:
        raise FileExistsError(f"Output directory already exists (refusing to overwrite): {path}")
    path.mkdir(parents=True, exist_ok=True)
    return path


@torch.no_grad()
def evaluate_controller(
    env: SlungLoadEnv,
    policy_fn,
    cfg: dict,
    mass_split: str,
    task_mode: str,
    seed: int = 1000,
    record_raw: bool = False,
) -> Tuple[Dict[str, float], Optional[Dict[str, torch.Tensor]]]:
    """Run full-episode closed-loop evaluation on GPU without early-termination cheating."""
    env.mass_split = mass_split
    env.task_mode = task_mode
    env.generator.manual_seed(seed)
    obs = env.reset()
    N = env.num_envs
    device = env.device
    max_T = int(env.max_steps.max().item())
    acc_cfg = cfg["acceptance"]
    dt = float(cfg["dt"])

    pos_err_sq_sum = torch.zeros(N, device=device)
    sw_sq_sum = torch.zeros(N, device=device)
    sw_max = torch.zeros(N, device=device)
    sw_term_sq_sum = torch.zeros(N, device=device)
    sw_term_cnt = torch.zeros(N, device=device)
    term_vel_list = []
    term_swv_list = []
    max_hold = torch.zeros(N, device=device, dtype=torch.long)
    sat_sum = torch.zeros(N, device=device)
    du_sq_sum = torch.zeros(N, device=device)
    exec_steps = torch.zeros(N, device=device)
    total_cost = torch.zeros(N, device=device)
    prev_a = torch.zeros((N, 3), device=device)

    p_goal_all, _, _ = slung_reference(torch.full((N,), 100.0, device=device), env.task_id, cfg)
    p_start_all = env.get_state_dict()["payload_pos"].clone()

    raw_buf = None
    if record_raw:
        raw_buf = {
            "payload_pos": torch.zeros((max_T, N, 3), device="cpu"),
            "payload_vel": torch.zeros((max_T, N, 3), device="cpu"),
            "p_ref": torch.zeros((max_T, N, 3), device="cpu"),
            "v_ref": torch.zeros((max_T, N, 3), device="cpu"),
            "swing_angle": torch.zeros((max_T, N), device="cpu"),
            "swing_vel": torch.zeros((max_T, N), device="cpu"),
            "tension_min": torch.zeros((max_T, N), device="cpu"),
            "action_exec": torch.zeros((max_T, N, 3), device="cpu"),
            "executed": torch.zeros((max_T, N), dtype=torch.bool, device="cpu"),
            "step_fail": torch.zeros((max_T, N), dtype=torch.bool, device="cpu"),
            "payload_mass": env.payload_mass.cpu().clone(),
            "task_id": env.task_id.cpu().clone(),
        }

    q_vec = torch.tensor(cfg["cost"]["q_stage"], device=device, dtype=torch.float32)
    fail_step_ub = (torch.tensor(cfg["cost"]["fail_step_floor"], device=device) * q_vec).sum()
    t0 = time.perf_counter()

    for step in range(max_T):
        act = policy_fn(obs, env, step)
        obs, done, info = env.step(act)
        ex = info["executed"]
        ex_f = ex.float()
        s = info["state"]

        pe = (s["payload_pos"] - s["p_ref"]).norm(dim=-1)
        th = s["swing_angle"]
        pos_err_sq_sum += ex_f * pe.square()
        sw_sq_sum += ex_f * th.square()
        sw_max = torch.where(ex, torch.maximum(sw_max, th), sw_max)
        if step >= max_T - 100:  # last 2.0 s
            sw_term_sq_sum += ex_f * th.square()
            sw_term_cnt += ex_f
            term_vel_list.append(s["payload_vel"].norm(dim=-1))
            term_swv_list.append(s["swing_vel"])
        max_hold = torch.maximum(max_hold, env.hold_steps)
        sat_sum += ex_f * info["motor_sat"]
        du = (info["action_exec"] - prev_a).norm(dim=-1)
        du_sq_sum += ex_f * du.square()
        prev_a = torch.where(ex[:, None], info["action_exec"], prev_a)
        exec_steps += ex_f

        comp = compute_step_components(
            s["payload_pos"], s["payload_vel"], s["swing_angle"], s["swing_vel"], s["p_ref"], s["v_ref"], cfg
        )
        step_c = (comp * q_vec).sum(dim=-1)
        step_c = torch.where(ex & (~info["failed"]), step_c, fail_step_ub)
        total_cost += step_c

        if raw_buf is not None:
            raw_buf["payload_pos"][step] = s["payload_pos"].cpu()
            raw_buf["payload_vel"][step] = s["payload_vel"].cpu()
            raw_buf["p_ref"][step] = s["p_ref"].cpu()
            raw_buf["v_ref"][step] = s["v_ref"].cpu()
            raw_buf["swing_angle"][step] = s["swing_angle"].cpu()
            raw_buf["swing_vel"][step] = s["swing_vel"].cpu()
            raw_buf["tension_min"][step] = info["tension_min"].cpu()
            raw_buf["action_exec"][step] = info["action_exec"].cpu()
            raw_buf["executed"][step] = ex.cpu()
            raw_buf["step_fail"][step] = info["step_fail"].cpu()

    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0

    # Anti-zero-exec check
    p_end = env.get_state_dict()["payload_pos"]
    progress = (p_end - p_start_all).norm(dim=-1) / (p_goal_all - p_start_all).norm(dim=-1).clamp_min(1e-6)
    zero_exec = (progress < 0.20) | (exec_steps / float(max_T) < 0.5)

    success = env.settled & (~env.failed) & (~zero_exec)
    arrived = env.arrived & (~env.failed)

    denom = exec_steps.clamp_min(1.0)
    pos_rmse = (pos_err_sq_sum / denom).sqrt()
    sw_rms_deg = torch.rad2deg((sw_sq_sum / denom).sqrt())
    sw_max_deg = torch.rad2deg(sw_max)
    sw_term_deg = torch.rad2deg((sw_term_sq_sum / sw_term_cnt.clamp_min(1.0)).sqrt())
    sat_rate = sat_sum / denom
    du_rms = (du_sq_sum / denom).sqrt()

    arr_times = env.arrival_step[arrived].float() * dt
    set_times = env.settle_step[success].float() * dt

    metrics = {
        "num_envs": N,
        "mass_split": mass_split,
        "task_mode": task_mode,
        "success_rate": float(success.float().mean().item()),
        "arrival_rate": float(arrived.float().mean().item()),
        "arrival_time_s": float(arr_times.mean().item()) if len(arr_times) > 0 else float("nan"),
        "settle_time_s": float(set_times.mean().item()) if len(set_times) > 0 else float("nan"),
        "payload_pos_rmse_m": float(pos_rmse.mean().item()),
        "swing_peak_deg": float(sw_max_deg.mean().item()),
        "swing_rms_deg": float(sw_rms_deg.mean().item()),
        "swing_term_rms_deg": float(sw_term_deg.mean().item()),
        "term_vel_p90_mps": float(torch.stack(term_vel_list, dim=0).quantile(0.90).item()) if term_vel_list else float("nan"),
        "term_swv_p90_rps": float(torch.stack(term_swv_list, dim=0).quantile(0.90).item()) if term_swv_list else float("nan"),
        "max_dwell_p10_steps": float(max_hold.float().quantile(0.10).item()),
        "slack_events_mean": float(env.slack_events.float().mean().item()),
        "slack_duration_s": float((env.slack_total.float() * dt).mean().item()),
        "motor_sat_rate": float(sat_rate.mean().item()),
        "action_du_rms": float(du_rms.mean().item()),
        "effective_exec_ratio": float((exec_steps / float(max_T)).mean().item()),
        "physical_fail_rate": float(env.failed.float().mean().item()),
        "zero_exec_rate": float(zero_exec.float().mean().item()),
        "fixed_horizon_cost": float(total_cost.mean().item()),
        "wall_time_s": float(elapsed),
        "valid_transitions_per_s": float(exec_steps.sum().item() / max(elapsed, 1e-6)),
    }
    return metrics, raw_buf


def run_g1(args) -> None:
    """G1: Validate classical geometric baseline & train task-matched knot-proposing Actor."""
    cfg = load_slung_config(args.config)
    out_dir = _ensure_new_dir(Path(args.output), allow_existing=args.allow_existing)
    device = torch.device("cuda:0")
    N = args.num_envs
    env = SlungLoadEnv(cfg, num_envs=N, device="cuda:0", mass_split="train", task_mode="straight", seed=args.seed)
    geo = GeometricSlungController(N, cfg, device)
    decoder = KnotDecoder(cfg, device)

    results = {"config_hash": _config_hash(cfg), "geometric": {}, "actor": {}}

    # 1. Evaluate Geometric Baseline on straight & turn across nominal, train, holdout, ood_all
    for task_mode in ("straight", "turn"):
        results["geometric"][task_mode] = {}
        for split in ("nominal", "train", "holdout", "ood_all"):
            def geo_policy(obs, e, step):
                if step == 0:
                    geo.reset()
                return geo.act(e.get_state_dict())

            m, raw = evaluate_controller(
                env, geo_policy, cfg, split, task_mode, seed=args.seed + 100, record_raw=(split == "holdout" and task_mode == "straight")
            )
            results["geometric"][task_mode][split] = m
            print(
                f"[G1 Geo] {task_mode:8s} | {split:7s} | succ={m['success_rate']*100:5.1f}% | "
                f"arr={m['arrival_time_s']:.2f}s | set={m['settle_time_s']:.2f}s | "
                f"rmse={m['payload_pos_rmse_m']:.3f}m | sw_rms={m['swing_rms_deg']:.2f}deg | "
                f"sw_term={m['swing_term_rms_deg']:.2f}deg | slack={m['slack_duration_s']:.3f}s | fail={m['physical_fail_rate']*100:.1f}%"
            )
            if raw is not None:
                torch.save(raw, out_dir / "geo_straight_holdout_raw.pt")

    # 2. Collect expert trajectories (with DAgger-style state perturbation) to train task-matched Actor
    print("[G1] Collecting expert trajectories for Actor BC training...")
    H = decoder.horizon
    K = decoder.num_knots
    knot_idx = decoder.knot_indices
    obs_list, ref_list, target_knots_list = [], [], []

    for ep_round in range(6):
        task_mode = "straight" if ep_round < 4 else "turn"
        env.mass_split = "train"
        env.task_mode = task_mode
        env.generator.manual_seed(args.seed + 500 + ep_round)
        obs = env.reset(init_pos_noise=0.08 if ep_round % 2 == 1 else 0.0)
        geo.reset()
        max_T = int(env.max_steps.max().item())

        ep_obs = torch.zeros((max_T, N, env.obs_dim), device=device)
        ep_ref = torch.zeros((max_T, N, K, 9), device=device)
        ep_act = torch.zeros((max_T, N, 3), device=device)
        ep_valid = torch.zeros((max_T, N), dtype=torch.bool, device=device)

        for t in range(max_T):
            ep_obs[t] = obs
            ep_ref[t] = env.get_ref_preview(knot_idx)
            a_geo = geo.act(env.get_state_dict())
            # Add small exploration noise in half the rounds for recovery coverage
            if ep_round % 2 == 1 and t < max_T - 60:
                a_noisy = a_geo + 0.35 * torch.randn_like(a_geo)
            else:
                a_noisy = a_geo
            obs, _, info = env.step(a_noisy)
            ep_act[t] = a_geo.clamp(env.act_low, env.act_high)
            ep_valid[t] = info["executed"] & (~info["failed"])

        # Build K-knot targets from future expert actions (clamped at episode end)
        t_indices = torch.arange(0, max_T - 10, 2, device=device)
        fut_t = (t_indices[:, None] + knot_idx[None, :]).clamp_max(max_T - 1)  # [T_sub, K]
        # Gather: ep_act is [max_T, N, 3]
        tk = ep_act[fut_t]  # [T_sub, K, N, 3] -> permute to [T_sub, N, K, 3]
        tk = tk.permute(0, 2, 1, 3)
        ok = ep_valid[t_indices]
        obs_list.append(ep_obs[t_indices][ok].cpu())
        ref_list.append(ep_ref[t_indices][ok].cpu())
        target_knots_list.append(tk[ok].cpu())

    X_obs = torch.cat(obs_list, dim=0)
    X_ref = torch.cat(ref_list, dim=0)
    Y_knots = torch.cat(target_knots_list, dim=0)
    print(f"[G1] Actor dataset: {len(X_obs)} samples")

    torch.manual_seed(args.seed)
    actor = SlungActor(env.obs_dim, K, 3, hidden=256).to(device)
    opt = torch.optim.AdamW(actor.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.actor_epochs)
    bs = 1024
    num_samples = len(X_obs)

    for epoch in range(args.actor_epochs):
        perm = torch.randperm(num_samples)
        loss_sum = 0.0
        steps = 0
        for i in range(0, num_samples, bs):
            idx = perm[i : i + bs]
            bo = X_obs[idx].to(device)
            br = X_ref[idx].to(device)
            by = Y_knots[idx].to(device)
            pred = actor(bo, br)
            # Emphasize knot 0 (executed step) + all knots
            loss = F.smooth_l1_loss(pred, by) + 0.5 * F.smooth_l1_loss(pred[:, 0], by[:, 0])
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(actor.parameters(), 2.0)
            opt.step()
            loss_sum += float(loss.item())
            steps += 1
        sched.step()
        if (epoch + 1) % 5 == 0 or epoch == args.actor_epochs - 1:
            print(f"[G1 Actor] epoch {epoch+1:2d}/{args.actor_epochs} | loss={loss_sum/max(steps,1):.4f}")

    actor.eval()
    torch.save({"actor": actor.state_dict(), "cfg": cfg, "config_hash": _config_hash(cfg), "seed": args.seed}, out_dir / "actor.pt")

    # 3. Evaluate standalone Actor on straight & turn
    for task_mode in ("straight", "turn"):
        results["actor"][task_mode] = {}
        for split in ("nominal", "train", "holdout", "ood_all"):
            def actor_policy(obs, e, step):
                rp = e.get_ref_preview(knot_idx)
                knots = actor(obs, rp)
                return knots[:, 0, :]

            m, _ = evaluate_controller(env, actor_policy, cfg, split, task_mode, seed=args.seed + 100)
            results["actor"][task_mode][split] = m
            print(
                f"[G1 Act] {task_mode:8s} | {split:7s} | succ={m['success_rate']*100:5.1f}% | "
                f"arr={m['arrival_time_s']:.2f}s | set={m['settle_time_s']:.2f}s | "
                f"rmse={m['payload_pos_rmse_m']:.3f}m | sw_rms={m['swing_rms_deg']:.2f}deg | "
                f"sw_term={m['swing_term_rms_deg']:.2f}deg | slack={m['slack_duration_s']:.3f}s | fail={m['physical_fail_rate']*100:.1f}%"
            )

    (out_dir / "g1_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"[G1] Saved results and actor to {out_dir}")


def _phase_bucket(step: int, task_id: int, cfg: dict) -> int:
    """Physical task phase label for coverage statistics ONLY (never privileged model input):
    0=init/accel, 1=cruise, 2=brake, 3=settle_near_goal.
    """
    t = step * float(cfg["dt"])
    T_move = float(cfg["tasks"]["turn" if task_id == 1 else "straight"]["move_duration_s"])
    if t < 0.35 * T_move:
        return 0
    if t < 0.70 * T_move:
        return 1
    if t < 1.15 * T_move:
        return 2
    return 3


@torch.no_grad()
def run_collect(args) -> None:
    """Collect same-origin 32-branch dataset with full state restoration & source-episode splits."""
    cfg = load_slung_config(args.config)
    out_dir = _ensure_new_dir(Path(args.output), allow_existing=args.allow_existing)
    device = torch.device("cuda:0")
    ckpt = torch.load(args.actor, map_location=device, weights_only=False)
    decoder = KnotDecoder(cfg, device)
    K = decoder.num_knots
    H = decoder.horizon
    L = int(cfg["history_len"])
    knot_idx = decoder.knot_indices

    actor = SlungActor(SlungLoadEnv.obs_dim, K, 3, hidden=256).to(device)
    actor.load_state_dict(ckpt["actor"])
    actor.eval()

    # Source rollout env (small batch, e.g. 16 episodes per wave) and branch rollout env (B_par * 32)
    M = 32
    src_envs = args.source_envs
    branch_batch = args.branch_origins_per_batch  # e.g. 4 origins x 32 branches = 128 parallel Genesis envs
    env_src = SlungLoadEnv(cfg, num_envs=src_envs, device="cuda:0", mass_split="train", task_mode="mixed", seed=args.seed)
    env_br = SlungLoadEnv(cfg, num_envs=branch_batch * M, device="cuda:0", mass_split="train", task_mode="mixed", seed=args.seed + 7)
    geo = GeometricSlungController(src_envs, cfg, device)
    hist_buf = HistoryBuffer(src_envs, L, env_src.obs_dim, device)

    # Precompute time-correlated Cholesky for smooth branch proposals
    idx_t = knot_idx.float() * float(cfg["dt"])
    cov = torch.exp(-(idx_t[:, None] - idx_t[None, :]).abs() / float(cfg["mppi"]["corr_tau_s"])) + 1e-4 * torch.eye(K, device=device)
    L_time = torch.linalg.cholesky(cov)

    gen = torch.Generator(device=device).manual_seed(args.seed + 12345)

    all_hist, all_pad, all_knots, all_prev, all_ref, all_dpos = [], [], [], [], [], []
    all_s, all_t, all_fail, all_cu, all_J = [], [], [], [], []
    all_ep_id, all_step, all_mass, all_task, all_phase = [], [], [], [], []
    # Also save a small subset of raw step components for independent audit
    audit_raw_records = []

    next_ep_id = 0
    phase_counts = [0, 0, 0, 0]
    t_start = time.perf_counter()

    for wave in range(args.waves):
        # Mix source policies: wave%3==0 -> geometric, 1 -> actor, 2 -> noisy actor exploration
        src_mode = wave % 3
        env_src.mass_split = "train"
        env_src.task_mode = "mixed"
        env_src.generator.manual_seed(args.seed + 1000 + wave)
        obs = env_src.reset(init_pos_noise=0.06 if src_mode == 2 else 0.0)
        geo.reset()
        hist_buf.reset()
        hist_buf.push(obs)

        ep_ids = torch.arange(next_ep_id, next_ep_id + src_envs, dtype=torch.long)
        next_ep_id += src_envs
        max_T = int(env_src.max_steps.max().item())

        # Sample origin steps covering all physical phases
        origin_steps = set(range(12, max_T - H - 5, args.origin_stride))
        pending_origins = []

        for step in range(max_T - H):
            if step in origin_steps:
                h_cur, pm_cur = hist_buf.get()
                st_full = env_src.get_full_state()
                rp_cur = env_src.get_ref_preview(knot_idx)
                act_prop = actor(obs, rp_cur)
                for e_i in range(src_envs):
                    if not env_src.active[e_i] or env_src.failed[e_i]:
                        continue
                    if step >= int(env_src.max_steps[e_i].item()) - H:
                        continue
                    pending_origins.append(
                        (
                            {k: v[e_i].clone() for k, v in st_full.items()},
                            h_cur[e_i].clone(),
                            pm_cur[e_i].clone(),
                            rp_cur[e_i].clone(),
                            act_prop[e_i].clone(),
                            int(ep_ids[e_i].item()),
                            step,
                        )
                    )

            if src_mode == 0:
                a = geo.act(env_src.get_state_dict())
            elif src_mode == 1:
                a = actor(obs, env_src.get_ref_preview(knot_idx))[:, 0, :]
            else:
                a = actor(obs, env_src.get_ref_preview(knot_idx))[:, 0, :] + 0.5 * torch.randn((src_envs, 3), device=device, generator=gen)
            obs, _, _ = env_src.step(a)
            hist_buf.push(obs)

        # Roll out all pending origins in parallel GPU batches of `branch_batch` origins x 32 branches
        for b0 in range(0, len(pending_origins), branch_batch):
            chunk = pending_origins[b0 : b0 + branch_batch]
            B_c = len(chunk)
            if B_c == 0:
                continue
            # Pad to branch_batch if last chunk is smaller
            pad_n = branch_batch - B_c
            chunk_pad = chunk + [chunk[-1]] * pad_n

            # Broadcast each origin state to M=32 slots
            st_keys = chunk_pad[0][0].keys()
            br_state = {}
            for k in st_keys:
                stacked = torch.stack([c[0][k] for c in chunk_pad], dim=0)  # [branch_batch, ...]
                rep = stacked.unsqueeze(1).expand(branch_batch, M, *stacked.shape[1:]).reshape(branch_batch * M, *stacked.shape[1:])
                br_state[k] = rep.clone()
            env_br.set_full_state(br_state)

            prop_knots = torch.stack([c[4] for c in chunk_pad], dim=0)  # [B_p, K, 3]
            prev_a = torch.stack([c[0]["prev_action"] for c in chunk_pad], dim=0)  # [B_p, 3]

            # Build 32 branches per origin:
            # 0: Actor reference (1)
            # 1..15: Small correlated perturbations (15)
            # 16..23: Larger bounded correlated perturbations (8)
            # 24..31: Independent smooth candidates (8)
            eps = torch.randn((branch_batch, M, K, 3), device=device, generator=gen)
            corr = torch.einsum("kl,bmld->bmkd", L_time, eps)

            knots = torch.zeros((branch_batch, M, K, 3), device=device)
            knots[:, 0] = prop_knots
            knots[:, 1:16] = prop_knots[:, None] + (corr[:, 1:16] * 0.45).clamp(-1.2, 1.2)
            knots[:, 16:24] = prop_knots[:, None] + (corr[:, 16:24] * 1.4).clamp(-3.0, 3.0)
            knots[:, 24:32] = (corr[:, 24:32] * 2.2).clamp(-4.5, 4.5)
            knots = knots.clamp(decoder.act_low, decoder.act_high)

            prev_exp = prev_a[:, None, :].expand(branch_batch, M, 3)
            U = decoder.decode(knots, prev_exp)  # [branch_batch, M, H, 3]
            U_flat = U.reshape(branch_batch * M, H, 3)

            step_comps = torch.zeros((branch_batch * M, H, 4), device=device)
            step_fails = torch.zeros((branch_batch * M, H), dtype=torch.bool, device=device)

            for h in range(H):
                _, _, info = env_br.step(U_flat[:, h, :])
                s = info["state"]
                step_comps[:, h, :] = compute_step_components(
                    s["payload_pos"], s["payload_vel"], s["swing_angle"], s["swing_vel"], s["p_ref"], s["v_ref"], cfg
                )
                step_fails[:, h] = info["failed"]

            step_comps = step_comps.reshape(branch_batch, M, H, 4)[:B_c]
            step_fails = step_fails.reshape(branch_batch, M, H)[:B_c]
            U_valid = U[:B_c]
            knots_valid = knots[:B_c]
            prev_valid = prev_a[:B_c]
            prev_valid_exp = prev_valid[:, None, :].expand(B_c, M, 3)
            labels = compute_branch_labels(step_comps, step_fails, U_valid, prev_valid_exp, cfg)

            if len(audit_raw_records) < 16:
                audit_raw_records.append(
                    {
                        "step_comps": step_comps[0].cpu(),
                        "step_fails": step_fails[0].cpu(),
                        "U": U_valid[0].cpu(),
                        "prev_action": prev_valid_exp[0].cpu(),
                        "labels": {k: v[0].cpu() for k, v in labels.items()},
                    }
                )

            all_hist.append(torch.stack([c[1] for c in chunk], dim=0).cpu())
            all_pad.append(torch.stack([c[2] for c in chunk], dim=0).cpu())
            all_ref.append(torch.stack([c[3] for c in chunk], dim=0).cpu())
            all_dpos.append(torch.stack([c[0]["drone_pos"] for c in chunk], dim=0).cpu())
            all_knots.append(knots_valid.cpu())
            all_prev.append(prev_valid.cpu())
            all_s.append(labels["s"].cpu())
            all_t.append(labels["t"].cpu())
            all_fail.append(labels["fail"].cpu())
            all_cu.append(labels["c_u"].cpu())
            all_J.append(labels["J"].cpu())
            all_ep_id.append(torch.tensor([c[5] for c in chunk], dtype=torch.long))
            all_step.append(torch.tensor([c[6] for c in chunk], dtype=torch.long))
            all_mass.append(torch.stack([c[0]["payload_mass"] for c in chunk], dim=0).cpu())
            all_task.append(torch.stack([c[0]["task_id"] for c in chunk], dim=0).cpu())
            ph = [_phase_bucket(c[6], int(c[0]["task_id"].item()), cfg) for c in chunk]
            for p_i in ph:
                phase_counts[p_i] += 1
            all_phase.append(torch.tensor(ph, dtype=torch.long))

        print(f"[Collect] wave {wave+1}/{args.waves} done | total origins={sum(len(x) for x in all_ep_id)} | phases={phase_counts}")

    dataset = {
        "config_hash": _config_hash(cfg),
        "cfg": cfg,
        "seed": args.seed,
        "hist": torch.cat(all_hist, dim=0),
        "pad_mask": torch.cat(all_pad, dim=0),
        "ref_preview": torch.cat(all_ref, dim=0),
        "drone_pos": torch.cat(all_dpos, dim=0),
        "knots": torch.cat(all_knots, dim=0),
        "prev_action": torch.cat(all_prev, dim=0),
        "s": torch.cat(all_s, dim=0),
        "t": torch.cat(all_t, dim=0),
        "fail": torch.cat(all_fail, dim=0),
        "c_u": torch.cat(all_cu, dim=0),
        "J": torch.cat(all_J, dim=0),
        "source_episode_id": torch.cat(all_ep_id, dim=0),
        "origin_step": torch.cat(all_step, dim=0),
        "payload_mass": torch.cat(all_mass, dim=0),
        "task_id": torch.cat(all_task, dim=0),
        "phase": torch.cat(all_phase, dim=0),
        "audit_raw_records": audit_raw_records,
    }

    # Strict source-episode split: 70% train / 15% val / 15% test
    unique_eps = torch.unique(dataset["source_episode_id"])
    perm_eps = unique_eps[torch.randperm(len(unique_eps), generator=torch.Generator().manual_seed(args.seed + 999))]
    n_tr = int(0.70 * len(perm_eps))
    n_va = int(0.15 * len(perm_eps))
    train_eps = set(perm_eps[:n_tr].tolist())
    val_eps = set(perm_eps[n_tr : n_tr + n_va].tolist())
    test_eps = set(perm_eps[n_tr + n_va :].tolist())
    assert len(train_eps & val_eps) == 0 and len(train_eps & test_eps) == 0 and len(val_eps & test_eps) == 0

    ep_list = dataset["source_episode_id"].tolist()
    dataset["split"] = torch.tensor(
        [0 if e in train_eps else (1 if e in val_eps else 2) for e in ep_list], dtype=torch.long
    )

    elapsed = time.perf_counter() - t_start
    n_origins = len(dataset["J"])
    summary = {
        "num_origins": n_origins,
        "num_branches_per_origin": M,
        "total_branch_rollouts": n_origins * M,
        "total_sim_steps": n_origins * M * H,
        "num_source_episodes": len(unique_eps),
        "split_counts": {
            "train": int((dataset["split"] == 0).sum().item()),
            "val": int((dataset["split"] == 1).sum().item()),
            "test": int((dataset["split"] == 2).sum().item()),
        },
        "phase_counts": {"accel": phase_counts[0], "cruise": phase_counts[1], "brake": phase_counts[2], "settle": phase_counts[3]},
        "fail_branch_rate": float(dataset["fail"].mean().item()),
        "wall_time_s": elapsed,
    }
    torch.save(dataset, out_dir / "branch_dataset.pt")
    (out_dir / "collect_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[Collect] Saved {n_origins} origins ({n_origins*M} branches) in {elapsed:.1f}s -> {out_dir}")


def _eval_offline_selection(J_hat: torch.Tensor, J_true: torch.Tensor) -> Dict[str, float]:
    """Compute offline selection metrics on [G, M] predicted and true costs."""
    sel_idx = J_hat.argmin(dim=-1)
    best_idx = J_true.argmin(dim=-1)
    j_sel = J_true.gather(1, sel_idx[:, None]).squeeze(1)
    j_best = J_true.gather(1, best_idx[:, None]).squeeze(1)
    r_sel = j_sel - j_best

    q75 = torch.quantile(J_true, 0.75, dim=-1)
    q25 = torch.quantile(J_true, 0.25, dim=-1)
    iqr = (q75 - q25).clamp_min(1e-3)
    near_opt = (r_sel <= 0.10 * iqr).float()
    top1_hit = (sel_idx == best_idx).float()

    # Exploitation gap: true cost of selected - predicted cost of selected
    j_hat_sel = J_hat.gather(1, sel_idx[:, None]).squeeze(1)
    exp_gap = j_sel - j_hat_sel

    # Subset pool scaling check: M=8, 16, 32
    j_sel_8 = J_true[:, :8].gather(1, J_hat[:, :8].argmin(dim=-1, keepdim=True)).squeeze(1).mean().item()
    j_sel_16 = J_true[:, :16].gather(1, J_hat[:, :16].argmin(dim=-1, keepdim=True)).squeeze(1).mean().item()
    j_sel_32 = j_sel.mean().item()

    return {
        "j_sel_mean": float(j_sel_32),
        "j_oracle_mean": float(j_best.mean().item()),
        "r_sel_mean": float(r_sel.mean().item()),
        "r_sel_median": float(r_sel.median().item()),
        "r_sel_norm_median": float((r_sel / iqr).median().item()),
        "near_opt_rate": float(near_opt.mean().item()),
        "top1_exact_rate": float(top1_hit.mean().item()),
        "exploitation_gap": float(exp_gap.mean().item()),
        "j_sel_m8": float(j_sel_8),
        "j_sel_m16": float(j_sel_16),
        "j_sel_m32": float(j_sel_32),
    }


def run_g2(args) -> None:
    """G2: Train & compare offline sequence value models A-E (+ F nominal rollout) + necessity diagnostics."""
    ds = torch.load(args.dataset, map_location="cpu", weights_only=False)
    cfg = ds["cfg"]
    out_dir = _ensure_new_dir(Path(args.output), allow_existing=args.allow_existing)
    device = torch.device("cuda:0")
    decoder = KnotDecoder(cfg, device)
    knot_idx = decoder.knot_indices
    dt = float(cfg["dt"])
    L = int(cfg["history_len"])
    K = decoder.num_knots

    # Build strictly causal future tokens [G, M, K, 16]
    fut_all = build_future_tokens(
        ds["knots"].to(device),
        ds["prev_action"].to(device),
        ds["ref_preview"].to(device),
        ds["drone_pos"].to(device),
        knot_idx,
        dt,
    ).cpu()

    split = ds["split"]
    tr_idx = (split == 0).nonzero(as_tuple=False).squeeze(-1)
    va_idx = (split == 1).nonzero(as_tuple=False).squeeze(-1)
    te_idx = (split == 2).nonzero(as_tuple=False).squeeze(-1)
    print(f"[G2] Splits: train={len(tr_idx)}, val={len(va_idx)}, test={len(te_idx)}")

    model_specs = [
        ("A_state_scalar", "state_scalar", 0.0, True),
        ("B_hist_mlp_scalar", "hist_mlp_scalar", 0.0, True),
        ("C_hist_tf_scalar", "hist_tf_scalar", 0.0, True),
        ("D_hist_tf_decomp", "hist_tf_decomp", 0.0, True),
        ("E_hist_tf_decomp_diff", "hist_tf_decomp", args.lambda_diff, True),
    ]

    results = {"config_hash": ds["config_hash"], "seed": args.seed, "models": {}, "necessity": {}}
    trained_models = {}

    # Keep full dataset tensors resident on GPU to eliminate per-batch H2D copies (~80 MB << 24 GB)
    hist_gpu = ds["hist"].to(device, non_blocking=True)
    pm_gpu = ds["pad_mask"].to(device, non_blocking=True)
    fut_gpu = fut_all.to(device, non_blocking=True)
    s_gpu = ds["s"].to(device, non_blocking=True)
    t_gpu = ds["t"].to(device, non_blocking=True)
    fail_gpu = ds["fail"].to(device, non_blocking=True)
    cu_gpu = ds["c_u"].to(device, non_blocking=True)
    J_gpu = ds["J"].to(device, non_blocking=True)
    tr_idx_gpu = tr_idx.to(device)
    va_idx_gpu = va_idx.to(device)
    te_idx_gpu = te_idx.to(device)
    use_bf16 = bool(getattr(args, "amp_bf16", False))

    for name, arch, lam_diff, use_term in model_specs:
        torch.manual_seed(args.seed)
        model = SequenceValueNet(arch, ds["hist"].shape[-1], fut_all.shape[-1], L, K).to(device)
        # Fit scaler strictly on train split ONLY
        model.scaler.fit(
            hist_gpu[tr_idx_gpu],
            pm_gpu[tr_idx_gpu],
            fut_gpu[tr_idx_gpu],
            s_gpu[tr_idx_gpu],
            t_gpu[tr_idx_gpu],
            J_gpu[tr_idx_gpu] - cu_gpu[tr_idx_gpu],
            J_gpu[tr_idx_gpu],
            fail=fail_gpu[tr_idx_gpu],
            safe_only=bool(args.safe_rms_weighted),
        )
        n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
        bs = args.batch_size
        best_val = 1e18
        best_state = None
        t_train0 = time.perf_counter()

        for ep in range(args.epochs):
            model.train()
            perm = tr_idx_gpu[torch.randperm(len(tr_idx_gpu), device=device)]
            for i in range(0, len(perm), bs):
                b = perm[i : i + bs]
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    pred = model(hist_gpu[b], pm_gpu[b], fut_gpu[b], cu_gpu[b], cfg)
                    loss, _ = compute_value_loss(
                        pred,
                        s_gpu[b],
                        t_gpu[b],
                        fail_gpu[b],
                        J_gpu[b],
                        cu_gpu[b],
                        model.scaler,
                        arch,
                        lambda_diff=lam_diff,
                        use_terminal_loss=use_term,
                        cost_weighted_cfg=cfg if args.safe_rms_weighted else None,
                    )
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
            sched.step()

            # Select best checkpoint on val split ONLY
            model.eval()
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                j_hats = []
                for i in range(0, len(va_idx_gpu), bs):
                    b = va_idx_gpu[i : i + bs]
                    p = model(hist_gpu[b], pm_gpu[b], fut_gpu[b], cu_gpu[b], cfg)
                    j_hats.append(p["J_hat"].float().cpu())
                val_m = _eval_offline_selection(torch.cat(j_hats, dim=0), ds["J"][va_idx])
                if val_m["r_sel_mean"] < best_val:
                    best_val = val_m["r_sel_mean"]
                    best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        torch.cuda.synchronize()
        train_wall_s = time.perf_counter() - t_train0
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
        model.eval()
        trained_models[name] = model
        torch.save(
            {"arch": arch, "state_dict": best_state, "cfg": cfg, "config_hash": ds["config_hash"], "seed": args.seed},
            out_dir / f"{name}.pt",
        )

        # Evaluate on held-out test split + measure GPU inference latency (batch=1 x 64 candidates)
        with torch.no_grad():
            j_hats, s_errs, t_errs = [], [], []
            for i in range(0, len(te_idx_gpu), bs):
                b = te_idx_gpu[i : i + bs]
                p = model(hist_gpu[b], pm_gpu[b], fut_gpu[b], cu_gpu[b], cfg)
                j_hats.append(p["J_hat"].cpu())
                if "s_hat" in p:
                    s_errs.append((p["s_hat"].cpu() - ds["s"][te_idx[i : i + bs]]).abs().mean(dim=(0, 1)))
                    t_errs.append((p["t_hat"].cpu() - ds["t"][te_idx[i : i + bs]]).abs().mean(dim=(0, 1)))
            J_hat_te = torch.cat(j_hats, dim=0)
            te_m = _eval_offline_selection(J_hat_te, ds["J"][te_idx])
            te_m["params"] = n_params
            te_m["val_r_sel_mean"] = float(best_val)
            te_m["train_wall_s"] = round(float(train_wall_s), 2)
            if s_errs:
                te_m["s_mae"] = [round(float(x), 4) for x in torch.stack(s_errs).mean(dim=0).tolist()]
                te_m["t_mae"] = [round(float(x), 4) for x in torch.stack(t_errs).mean(dim=0).tolist()]

            h1 = hist_gpu[te_idx_gpu[:1]]
            pm1 = pm_gpu[te_idx_gpu[:1]]
            f1 = fut_gpu[te_idx_gpu[:1], :32].repeat(1, 2, 1, 1)
            cu1 = cu_gpu[te_idx_gpu[:1], :32].repeat(1, 2)
            for _ in range(10):
                model(h1, pm1, f1, cu1, cfg)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(100):
                model(h1, pm1, f1, cu1, cfg)
            torch.cuda.synchronize()
            te_m["latency_ms_b1_m64"] = (time.perf_counter() - t0) * 10.0

        results["models"][name] = te_m
        print(
            f"[G2 Test] {name:22s} | params={n_params:6d} | train={train_wall_s:4.1f}s | J_sel={te_m['j_sel_mean']:6.2f} "
            f"(oracle={te_m['j_oracle_mean']:6.2f}) | r_sel={te_m['r_sel_mean']:5.2f} | "
            f"near_opt={te_m['near_opt_rate']*100:5.1f}% | exp_gap={te_m['exploitation_gap']:+5.2f} | "
            f"lat={te_m['latency_ms_b1_m64']:.2f}ms"
        )

    # F: Nominal model rollout baseline on the EXACT same test split
    print("[G2] Evaluating F_nominal_rollout on held-out test split...")
    nom = NominalSlungRollout(cfg, device)
    nom_j_hats = []
    with torch.no_grad():
        for i in range(0, len(te_idx), 32):
            b = te_idx[i : i + 32]
            cur_obs = ds["hist"][b, -1, :].to(device)  # observable state at origin
            pq = cur_obs[:, 0:3]
            vq = cur_obs[:, 3:6]
            q_hat = cur_obs[:, 15:18]
            q_hat_dot = cur_obs[:, 18:21]
            pp_obs = pq + float(cfg["cable_length"]) * q_hat
            vp_obs = vq + float(cfg["cable_length"]) * q_hat_dot
            st_obs = {"drone_pos": pq, "drone_vel": vq, "payload_pos_obs": pp_obs, "payload_vel_obs": vp_obs}
            knots_b = ds["knots"][b].to(device)
            prev_b = ds["prev_action"][b].to(device)
            U_b = decoder.decode(knots_b, prev_b[:, None, :].expand(-1, knots_b.shape[1], 3))
            out_nom = nom.evaluate(st_obs, U_b, prev_b, ds["origin_step"][b].to(device), ds["task_id"][b].to(device))
            nom_j_hats.append(out_nom["J"].cpu())
    nom_m = _eval_offline_selection(torch.cat(nom_j_hats, dim=0), ds["J"][te_idx])
    results["models"]["F_nominal_rollout"] = nom_m
    print(
        f"[G2 Test] {'F_nominal_rollout':22s} | params=     0 | J_sel={nom_m['j_sel_mean']:6.2f} "
        f"(oracle={nom_m['j_oracle_mean']:6.2f}) | r_sel={nom_m['r_sel_mean']:5.2f} | "
        f"near_opt={nom_m['near_opt_rate']*100:5.1f}% | exp_gap={nom_m['exploitation_gap']:+5.2f}"
    )

    # Necessity Diagnostics on Model E (and D)
    print("[G2] Running necessity diagnostics on E_hist_tf_decomp_diff...")
    model_e = trained_models["E_hist_tf_decomp_diff"]
    with torch.no_grad():
        h_te = ds["hist"][te_idx].to(device)
        pm_te = ds["pad_mask"][te_idx].to(device)
        f_te = fut_all[te_idx].to(device)
        cu_te = ds["c_u"][te_idx].to(device)
        J_te = ds["J"][te_idx]

        def _score_e(h_in, pm_in):
            outs = []
            for i in range(0, len(te_idx), 64):
                outs.append(model_e(h_in[i : i + 64], pm_in[i : i + 64], f_te[i : i + 64], cu_te[i : i + 64], cfg)["J_hat"].cpu())
            return torch.cat(outs, dim=0)

        # 1. Normal history vs Shuffled-across-origin history (keep current obs intact, swap past!) vs No history
        perm_swap = torch.roll(torch.arange(len(te_idx), device=device), shifts=1)
        h_swapped = h_te.clone()
        h_swapped[:, :-1, :] = h_te[perm_swap, :-1, :]
        pm_swapped = pm_te.clone()
        pm_swapped[:, :-1] = pm_te[perm_swap, :-1]

        pm_nohist = torch.ones_like(pm_te)
        pm_nohist[:, -1] = False
        h_nohist = torch.zeros_like(h_te)
        h_nohist[:, -1, :] = h_te[:, -1, :]

        j_norm = _score_e(h_te, pm_te)
        j_swap = _score_e(h_swapped, pm_swapped)
        j_no = _score_e(h_nohist, pm_nohist)

        results["necessity"]["history_ablation"] = {
            "normal_history": _eval_offline_selection(j_norm, J_te),
            "swapped_past_history": _eval_offline_selection(j_swap, J_te),
            "no_past_history": _eval_offline_selection(j_no, J_te),
        }
        print(
            f"[G2 Diag-Hist] normal r_sel={results['necessity']['history_ablation']['normal_history']['r_sel_mean']:.2f} | "
            f"swapped r_sel={results['necessity']['history_ablation']['swapped_past_history']['r_sel_mean']:.2f} | "
            f"no_hist r_sel={results['necessity']['history_ablation']['no_past_history']['r_sel_mean']:.2f}"
        )

        # 2. Subset where candidates have similar stage cost s but different terminal cost t
        q_v = torch.tensor(cfg["cost"]["q_stage"])
        p_v = torch.tensor(cfg["cost"]["p_terminal"])
        s_tot = (ds["s"][te_idx] * q_v).sum(dim=-1)
        t_tot = (ds["t"][te_idx] * p_v).sum(dim=-1)
        term_ratio = t_tot.std(dim=-1) / (s_tot.std(dim=-1).clamp_min(1e-3))
        hi_term_mask = term_ratio > torch.quantile(term_ratio, 0.75)
        results["necessity"]["high_terminal_variance_subset"] = {
            "count": int(hi_term_mask.sum().item()),
            "E_decomp_diff": _eval_offline_selection(j_norm[hi_term_mask], J_te[hi_term_mask]),
        }

    (out_dir / "g2_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"[G2] Saved models and offline results -> {out_dir}")


@torch.no_grad()
def run_g3(args) -> None:
    """G3: Closed-loop comparison (Geometric, Actor, Nominal MPPI, Scalar/Decomp/Diff Value MPPI)."""
    cfg = load_slung_config(args.config)
    out_dir = _ensure_new_dir(Path(args.output), allow_existing=args.allow_existing)
    device = torch.device("cuda:0")
    N = args.num_envs
    decoder = KnotDecoder(cfg, device)
    K = decoder.num_knots
    L = int(cfg["history_len"])
    knot_idx = decoder.knot_indices
    dt = float(cfg["dt"])

    actor_ckpt = torch.load(args.actor, map_location=device, weights_only=False)
    actor = SlungActor(SlungLoadEnv.obs_dim, K, 3, hidden=256).to(device)
    actor.load_state_dict(actor_ckpt["actor"])
    actor.eval()

    g2_dir = Path(args.g2_dir)
    value_models = {}
    for name in ("B_hist_mlp_scalar", "C_hist_tf_scalar", "D_hist_tf_decomp", "E_hist_tf_decomp_diff"):
        p = g2_dir / f"{name}.pt"
        if p.exists():
            ck = torch.load(p, map_location=device, weights_only=False)
            m = SequenceValueNet(ck["arch"], SlungLoadEnv.obs_dim, 16, L, K).to(device)
            m.load_state_dict(ck["state_dict"])
            m.eval()
            value_models[name] = m

    env = SlungLoadEnv(cfg, num_envs=N, device="cuda:0", mass_split="train", task_mode="straight", seed=args.seed)
    geo = GeometricSlungController(N, cfg, device)
    nom = NominalSlungRollout(cfg, device)
    mppi = SlungMPPI(cfg, decoder, device)
    hist_buf = HistoryBuffer(N, L, env.obs_dim, device)

    tasks = args.tasks.split(",")
    splits = args.splits.split(",")
    if args.methods:
        methods = args.methods.split(",")
    else:
        methods = ["geometric", "actor", "nominal_mppi"] + list(value_models.keys())

    results = {
        "config_hash": _config_hash(cfg),
        "seed": args.seed,
        "num_envs": N,
        "mppi_samples": mppi.num_samples,
        "select_mode": args.select_mode or cfg["mppi"]["select_mode"],
        "antithetic": bool(args.antithetic),
        "temperature": args.temperature if args.temperature is not None else cfg["mppi"]["temperature"],
        "error_gated_min_scale": args.error_gated_min_scale,
        "eval": {},
    }

    for task_mode in tasks:
        results["eval"][task_mode] = {}
        for split in splits:
            results["eval"][task_mode][split] = {}
            for method in methods:
                mppi_gen = torch.Generator(device=device).manual_seed(args.seed + 777)
                mean_better_sum = 0.0
                ess_sum = 0.0
                mppi_steps = 0

                def make_policy(m_name):
                    def policy(obs, e, step):
                        nonlocal mean_better_sum, ess_sum, mppi_steps
                        if step == 0:
                            geo.reset()
                            hist_buf.reset()
                        hist_buf.push(obs)

                        if m_name == "geometric":
                            return geo.act(e.get_state_dict())

                        rp = e.get_ref_preview(knot_idx)
                        prop = actor(obs, rp)
                        if m_name == "actor":
                            return prop[:, 0, :]

                        # Stateless continuous error-gated sampling scale (only current obs, no hard threshold switch)
                        n_scale = None
                        if args.error_gated_min_scale is not None:
                            s_min = float(args.error_gated_min_scale)
                            pos_err_n = obs[:, 21:24].norm(dim=-1) / 0.5
                            vel_err_n = obs[:, 24:27].norm(dim=-1) / 0.5
                            gate = (pos_err_n + vel_err_n).clamp(0.0, 1.0)
                            n_scale = s_min + (1.0 - s_min) * gate

                        if m_name == "nominal_mppi":
                            st = e.get_state_dict()
                            def score_nom(kc, Uc):
                                return nom.evaluate(st, Uc, e.prev_action, e.step_buf, e.task_id)["J"]
                            a_out, diag = mppi.select(
                                prop, e.prev_action, score_nom, generator=mppi_gen,
                                select_mode_override=args.select_mode,
                                antithetic=bool(args.antithetic),
                                temperature_override=args.temperature,
                                noise_scale_per_env=n_scale,
                            )
                        else:
                            vmod = value_models[m_name]
                            h_cur, pm_cur = hist_buf.get()
                            dpos = obs[:, :3]
                            def score_val(kc, Uc):
                                ft = build_future_tokens(kc, e.prev_action, rp, dpos, knot_idx, dt)
                                cu = compute_action_cost(Uc, e.prev_action[:, None, :].expand(-1, Uc.shape[1], 3), cfg)
                                return vmod(h_cur, pm_cur, ft, cu, cfg, lambda_terminal_override=args.lambda_terminal)["J_hat"]
                            a_out, diag = mppi.select(
                                prop, e.prev_action, score_val, generator=mppi_gen,
                                select_mode_override=args.select_mode,
                                antithetic=bool(args.antithetic),
                                temperature_override=args.temperature,
                                noise_scale_per_env=n_scale,
                            )

                        mean_better_sum += float(diag["mean_better"].mean().item())
                        ess_sum += float(diag["ess"].mean().item())
                        mppi_steps += 1
                        return a_out
                    return policy

                rec_raw = (method == "E_hist_tf_decomp_diff" and task_mode == "straight" and split == "holdout")
                m, raw = evaluate_controller(env, make_policy(method), cfg, split, task_mode, seed=args.seed + 200, record_raw=rec_raw)
                if mppi_steps > 0:
                    m["mppi_mean_better_rate"] = mean_better_sum / mppi_steps
                    m["mppi_ess_mean"] = ess_sum / mppi_steps
                results["eval"][task_mode][split][method] = m
                if raw is not None:
                    torch.save(raw, out_dir / f"{method}_{task_mode}_{split}_raw.pt")
                print(
                    f"[G3] {task_mode:8s} | {split:7s} | {method:22s} | succ={m['success_rate']*100:5.1f}% | "
                    f"set={m['settle_time_s']:4.2f}s | rmse={m['payload_pos_rmse_m']:.3f}m | "
                    f"sw_term={m['swing_term_rms_deg']:4.2f}deg | vp90={m['term_vel_p90_mps']:.3f} | "
                    f"swvp90={m['term_swv_p90_rps']:.3f} | dwell10={m['max_dwell_p10_steps']:4.0f} | "
                    f"cost={m['fixed_horizon_cost']:6.1f} | fail={m['physical_fail_rate']*100:4.1f}%"
                )

    (out_dir / "g3_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"[G3] Saved closed-loop results -> {out_dir}")


def run_audit(args) -> None:
    """Independent recomputation audit of branch labels, splits, and closed-loop raw trajectories."""
    report = {"status": "PASS", "checks": {}}

    if args.dataset:
        ds = torch.load(args.dataset, map_location="cpu", weights_only=False)
        cfg = ds["cfg"]
        sp = ds["split"]
        eps = ds["source_episode_id"]
        tr_e = set(eps[sp == 0].tolist())
        va_e = set(eps[sp == 1].tolist())
        te_e = set(eps[sp == 2].tolist())
        leak = len(tr_e & va_e) + len(tr_e & te_e) + len(va_e & te_e)
        report["checks"]["split_source_episode_overlap"] = leak
        if leak != 0:
            report["status"] = "AUDIT_FAIL"

        # Independent recomputation of branch labels from raw step_comps
        max_j_err = 0.0
        max_j_rel = 0.0
        max_s_err = 0.0
        for rec in ds.get("audit_raw_records", []):
            recomp = compute_branch_labels(rec["step_comps"], rec["step_fails"], rec["U"], rec["prev_action"], cfg)
            j_diff = (recomp["J"] - rec["labels"]["J"]).abs()
            max_j_err = max(max_j_err, float(j_diff.max().item()))
            max_j_rel = max(max_j_rel, float((j_diff / rec["labels"]["J"].abs().clamp_min(1.0)).max().item()))
            max_s_err = max(max_s_err, float((recomp["s"] - rec["labels"]["s"]).abs().max().item()))
        report["checks"]["branch_label_max_J_err"] = max_j_err
        report["checks"]["branch_label_max_J_rel_err"] = max_j_rel
        report["checks"]["branch_label_max_s_err"] = max_s_err
        if max_j_rel > 1e-5 or max_j_err > 1e-3 or max_s_err > 1e-3:
            report["status"] = "AUDIT_FAIL"

    if args.raw_traj:
        raw = torch.load(args.raw_traj, map_location="cpu", weights_only=False)
        cfg = load_slung_config(args.config)
        acc = cfg["acceptance"]
        T, N, _ = raw["payload_pos"].shape
        p_goal, _, _ = slung_reference(torch.full((N,), 100.0), raw["task_id"], cfg)
        hold = torch.zeros(N, dtype=torch.long)
        settled = torch.zeros(N, dtype=torch.bool)
        failed = torch.zeros(N, dtype=torch.bool)
        for t in range(T):
            ex = raw["executed"][t]
            failed |= raw["step_fail"][t]
            pe = (raw["payload_pos"][t] - p_goal).norm(dim=-1)
            ve = raw["payload_vel"][t].norm(dim=-1)
            in_s = (
                ex
                & (~failed)
                & (pe <= float(acc["settle_pos_m"]))
                & (ve <= float(acc["settle_vel_mps"]))
                & (raw["swing_angle"][t] <= float(acc["settle_swing_rad"]))
                & (raw["swing_vel"][t] <= float(acc["settle_swing_vel_rps"]))
            )
            hold = torch.where(in_s, hold + 1, torch.zeros_like(hold))
            settled |= hold >= int(acc["hold_steps"])
        report["checks"]["recomputed_success_rate"] = float((settled & (~failed)).float().mean().item())
        report["checks"]["recomputed_fail_rate"] = float(failed.float().mean().item())

    print(json.dumps(report, indent=2))
    if args.output:
        Path(args.output).write_text(json.dumps(report, indent=2), encoding="utf-8")


def _compute_tilted_weights(scores: torch.Tensor, p0: torch.Tensor, kappa: float = 0.30, alpha: float = 0.25) -> Tuple[torch.Tensor, float]:
    """Exponential tilting q_d propto p0_d * exp(beta * z_d) subject to KL(q||p0) <= kappa and q_d >= alpha * p0_d."""
    s = scores.float()
    std = s.std().clamp_min(1e-6)
    z = (s - s.mean()) / std
    if float(s.max() - s.min()) < 1e-6:
        return p0.clone(), 0.0

    def _make_q(beta: float) -> Tuple[torch.Tensor, float]:
        logits = torch.log(p0.clamp_min(1e-9)) + beta * z
        q_raw = torch.softmax(logits, dim=0)
        # Mix with floor alpha * p0 to guarantee coverage q_d >= alpha * p0_d
        q = (1.0 - alpha) * q_raw + alpha * p0
        q = q / q.sum()
        kl = float((q * (torch.log(q.clamp_min(1e-9)) - torch.log(p0.clamp_min(1e-9)))).sum().item())
        return q, kl

    lo, hi = 0.0, 8.0
    for _ in range(30):
        mid = 0.5 * (lo + hi)
        _, kl = _make_q(mid)
        if kl <= kappa:
            lo = mid
        else:
            hi = mid
    return _make_q(lo)


def _sample_masses_from_bins(num_envs: int, bin_edges: List[Tuple[float, float]], probs: torch.Tensor, device: torch.device, gen: torch.Generator) -> torch.Tensor:
    idx = torch.multinomial(probs.to(device), num_envs, replacement=True, generator=gen)
    u = torch.rand(num_envs, device=device, generator=gen)
    lo = torch.tensor([b[0] for b in bin_edges], device=device, dtype=torch.float32)[idx]
    hi = torch.tensor([b[1] for b in bin_edges], device=device, dtype=torch.float32)[idx]
    return lo + u * (hi - lo)


@torch.no_grad()
def _collect_waves_with_mass_sampler(
    cfg: dict,
    actor: SlungActor,
    decoder: KnotDecoder,
    device: torch.device,
    num_waves: int,
    src_envs: int,
    branch_batch: int,
    origin_stride: int,
    seed_offset: int,
    ep_id_start: int,
    mass_sampler_fn,
) -> Dict[str, torch.Tensor]:
    M = 32
    K, H, L = decoder.num_knots, decoder.horizon, int(cfg["history_len"])
    knot_idx = decoder.knot_indices
    env_src = SlungLoadEnv(cfg, num_envs=src_envs, device="cuda:0", mass_split="train", task_mode="mixed", seed=seed_offset)
    env_br = SlungLoadEnv(cfg, num_envs=branch_batch * M, device="cuda:0", mass_split="train", task_mode="mixed", seed=seed_offset + 7)
    geo = GeometricSlungController(src_envs, cfg, device)
    hist_buf = HistoryBuffer(src_envs, L, env_src.obs_dim, device)
    idx_t = knot_idx.float() * float(cfg["dt"])
    cov = torch.exp(-(idx_t[:, None] - idx_t[None, :]).abs() / float(cfg["mppi"]["corr_tau_s"])) + 1e-4 * torch.eye(K, device=device)
    L_time = torch.linalg.cholesky(cov)
    gen = torch.Generator(device=device).manual_seed(seed_offset + 12345)

    all_hist, all_pad, all_knots, all_prev, all_ref, all_dpos = [], [], [], [], [], []
    all_s, all_t, all_fail, all_cu, all_J = [], [], [], [], []
    all_ep_id, all_step, all_mass, all_task = [], [], [], []
    next_ep_id = ep_id_start

    for wave in range(num_waves):
        src_mode = wave % 3
        env_src.task_mode = "mixed"
        env_src.generator.manual_seed(seed_offset + 1000 + wave)
        masses = mass_sampler_fn(src_envs, wave, gen)
        obs = env_src.reset(masses=masses, init_pos_noise=0.06 if src_mode == 2 else 0.0)
        geo.reset()
        hist_buf.reset()
        hist_buf.push(obs)
        ep_ids = torch.arange(next_ep_id, next_ep_id + src_envs, dtype=torch.long)
        next_ep_id += src_envs
        max_T = int(env_src.max_steps.max().item())
        origin_steps = set(range(12, max_T - H - 5, origin_stride))
        pending = []

        for step in range(max_T - H):
            if step in origin_steps:
                h_cur, pm_cur = hist_buf.get()
                st_full = env_src.get_full_state()
                rp_cur = env_src.get_ref_preview(knot_idx)
                act_prop = actor(obs, rp_cur)
                for e_i in range(src_envs):
                    if not env_src.active[e_i] or env_src.failed[e_i]:
                        continue
                    if step >= int(env_src.max_steps[e_i].item()) - H:
                        continue
                    pending.append((
                        {k: v[e_i].clone() for k, v in st_full.items()},
                        h_cur[e_i].clone(), pm_cur[e_i].clone(), rp_cur[e_i].clone(), act_prop[e_i].clone(),
                        int(ep_ids[e_i].item()), step,
                    ))
            if src_mode == 0:
                a = geo.act(env_src.get_state_dict())
            elif src_mode == 1:
                a = actor(obs, env_src.get_ref_preview(knot_idx))[:, 0, :]
            else:
                a = actor(obs, env_src.get_ref_preview(knot_idx))[:, 0, :] + 0.5 * torch.randn((src_envs, 3), device=device, generator=gen)
            obs, _, _ = env_src.step(a)
            hist_buf.push(obs)

        for b0 in range(0, len(pending), branch_batch):
            chunk = pending[b0 : b0 + branch_batch]
            B_c = len(chunk)
            if B_c == 0:
                continue
            chunk_pad = chunk + [chunk[-1]] * (branch_batch - B_c)
            br_state = {}
            for k in chunk_pad[0][0].keys():
                stacked = torch.stack([c[0][k] for c in chunk_pad], dim=0)
                br_state[k] = stacked.unsqueeze(1).expand(branch_batch, M, *stacked.shape[1:]).reshape(branch_batch * M, *stacked.shape[1:]).clone()
            env_br.set_full_state(br_state)
            prop_knots = torch.stack([c[4] for c in chunk_pad], dim=0)
            prev_a = torch.stack([c[0]["prev_action"] for c in chunk_pad], dim=0)
            eps = torch.randn((branch_batch, M, K, 3), device=device, generator=gen)
            corr = torch.einsum("kl,bmld->bmkd", L_time, eps)
            knots = torch.zeros((branch_batch, M, K, 3), device=device)
            knots[:, 0] = prop_knots
            knots[:, 1:16] = prop_knots[:, None] + (corr[:, 1:16] * 0.45).clamp(-1.2, 1.2)
            knots[:, 16:24] = prop_knots[:, None] + (corr[:, 16:24] * 1.4).clamp(-3.0, 3.0)
            knots[:, 24:32] = (corr[:, 24:32] * 2.2).clamp(-4.5, 4.5)
            knots = knots.clamp(decoder.act_low, decoder.act_high)
            U = decoder.decode(knots, prev_a[:, None, :].expand(branch_batch, M, 3))
            U_flat = U.reshape(branch_batch * M, H, 3)
            step_comps = torch.zeros((branch_batch * M, H, 4), device=device)
            step_fails = torch.zeros((branch_batch * M, H), dtype=torch.bool, device=device)
            for h in range(H):
                _, _, info = env_br.step(U_flat[:, h, :])
                s = info["state"]
                step_comps[:, h, :] = compute_step_components(
                    s["payload_pos"], s["payload_vel"], s["swing_angle"], s["swing_vel"], s["p_ref"], s["v_ref"], cfg
                )
                step_fails[:, h] = info["failed"]
            step_comps = step_comps.reshape(branch_batch, M, H, 4)[:B_c]
            step_fails = step_fails.reshape(branch_batch, M, H)[:B_c]
            prev_v = prev_a[:B_c]
            labels = compute_branch_labels(step_comps, step_fails, U[:B_c], prev_v[:, None, :].expand(B_c, M, 3), cfg)
            all_hist.append(torch.stack([c[1] for c in chunk], dim=0).cpu())
            all_pad.append(torch.stack([c[2] for c in chunk], dim=0).cpu())
            all_ref.append(torch.stack([c[3] for c in chunk], dim=0).cpu())
            all_dpos.append(torch.stack([c[0]["drone_pos"] for c in chunk], dim=0).cpu())
            all_knots.append(knots[:B_c].cpu())
            all_prev.append(prev_v.cpu())
            all_s.append(labels["s"].cpu())
            all_t.append(labels["t"].cpu())
            all_fail.append(labels["fail"].cpu())
            all_cu.append(labels["c_u"].cpu())
            all_J.append(labels["J"].cpu())
            all_ep_id.append(torch.tensor([c[5] for c in chunk], dtype=torch.long))
            all_step.append(torch.tensor([c[6] for c in chunk], dtype=torch.long))
            all_mass.append(torch.stack([c[0]["payload_mass"] for c in chunk], dim=0).cpu())
            all_task.append(torch.stack([c[0]["task_id"] for c in chunk], dim=0).cpu())

    return {
        "hist": torch.cat(all_hist, dim=0), "pad_mask": torch.cat(all_pad, dim=0),
        "ref_preview": torch.cat(all_ref, dim=0), "drone_pos": torch.cat(all_dpos, dim=0),
        "knots": torch.cat(all_knots, dim=0), "prev_action": torch.cat(all_prev, dim=0),
        "s": torch.cat(all_s, dim=0), "t": torch.cat(all_t, dim=0),
        "fail": torch.cat(all_fail, dim=0), "c_u": torch.cat(all_cu, dim=0), "J": torch.cat(all_J, dim=0),
        "source_episode_id": torch.cat(all_ep_id, dim=0), "origin_step": torch.cat(all_step, dim=0),
        "payload_mass": torch.cat(all_mass, dim=0), "task_id": torch.cat(all_task, dim=0),
    }


def _train_single_model_e(ds: dict, cfg: dict, device: torch.device, epochs: int, seed: int, lambda_diff: float = 0.5) -> SequenceValueNet:
    decoder = KnotDecoder(cfg, device)
    L, K, dt = int(cfg["history_len"]), decoder.num_knots, float(cfg["dt"])
    fut_all = build_future_tokens(
        ds["knots"].to(device), ds["prev_action"].to(device), ds["ref_preview"].to(device),
        ds["drone_pos"].to(device), decoder.knot_indices, dt,
    ).cpu()
    n = len(ds["J"])
    # 85/15 source-episode split for train/val
    ue = torch.unique(ds["source_episode_id"])
    perm_e = ue[torch.randperm(len(ue), generator=torch.Generator().manual_seed(seed + 77))]
    tr_e = set(perm_e[: int(0.85 * len(perm_e))].tolist())
    mask_tr = torch.tensor([int(e) in tr_e for e in ds["source_episode_id"].tolist()], dtype=torch.bool)
    tr_idx = mask_tr.nonzero(as_tuple=False).squeeze(-1)
    va_idx = (~mask_tr).nonzero(as_tuple=False).squeeze(-1)

    torch.manual_seed(seed)
    model = SequenceValueNet("hist_tf_decomp", ds["hist"].shape[-1], fut_all.shape[-1], L, K).to(device)
    model.scaler.fit(
        ds["hist"][tr_idx].to(device), ds["pad_mask"][tr_idx].to(device), fut_all[tr_idx].to(device),
        ds["s"][tr_idx].to(device), ds["t"][tr_idx].to(device),
        (ds["J"][tr_idx] - ds["c_u"][tr_idx]).to(device), ds["J"][tr_idx].to(device),
        fail=ds["fail"][tr_idx].to(device), safe_only=True,
    )
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    best_val, best_st = 1e18, None
    bs = 32
    for _ in range(epochs):
        model.train()
        perm = tr_idx[torch.randperm(len(tr_idx))]
        for i in range(0, len(perm), bs):
            b = perm[i : i + bs]
            pred = model(ds["hist"][b].to(device), ds["pad_mask"][b].to(device), fut_all[b].to(device), ds["c_u"][b].to(device), cfg)
            loss, _ = compute_value_loss(
                pred, ds["s"][b].to(device), ds["t"][b].to(device), ds["fail"][b].to(device),
                ds["J"][b].to(device), ds["c_u"][b].to(device), model.scaler, "hist_tf_decomp",
                lambda_diff=lambda_diff, cost_weighted_cfg=cfg,
            )
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0); opt.step()
        sched.step()
        model.eval()
        with torch.no_grad():
            jh = [model(ds["hist"][va_idx[i:i+bs]].to(device), ds["pad_mask"][va_idx[i:i+bs]].to(device), fut_all[va_idx[i:i+bs]].to(device), ds["c_u"][va_idx[i:i+bs]].to(device), cfg)["J_hat"].cpu() for i in range(0, len(va_idx), bs)]
            vm = _eval_offline_selection(torch.cat(jh, dim=0), ds["J"][va_idx])
            if vm["r_sel_mean"] < best_val:
                best_val = vm["r_sel_mean"]
                best_st = {k: v.cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict({k: v.to(device) for k, v in best_st.items()})
    model.eval()
    return model


def run_g5_tilt(args) -> None:
    """G5: Equal-budget TILT ablation (uniform vs tilt_cost vs tilt_rsel with KL<=0.30, alpha=0.25)."""
    cfg = load_slung_config(args.config)
    out_dir = _ensure_new_dir(Path(args.output), allow_existing=args.allow_existing)
    device = torch.device("cuda:0")
    decoder = KnotDecoder(cfg, device)
    K, L, dt = decoder.num_knots, int(cfg["history_len"]), float(cfg["dt"])

    actor_ckpt = torch.load(args.actor, map_location=device, weights_only=False)
    actor = SlungActor(SlungLoadEnv.obs_dim, K, 3, hidden=256).to(device)
    actor.load_state_dict(actor_ckpt["actor"]); actor.eval()

    # Fixed external held-out test set from reference dataset for fair apples-to-apples offline comparison
    ref_ds = torch.load(args.ref_dataset, map_location="cpu", weights_only=False)
    te_idx = (ref_ds["split"] == 2).nonzero(as_tuple=False).squeeze(-1)
    fut_te = build_future_tokens(
        ref_ds["knots"][te_idx].to(device), ref_ds["prev_action"][te_idx].to(device),
        ref_ds["ref_preview"][te_idx].to(device), ref_ds["drone_pos"][te_idx].to(device),
        decoder.knot_indices, dt,
    )

    # 6 mass bins spanning strictly the frozen train_ranges (ZERO holdout/OOD leakage)
    bins = [(0.15, 0.19), (0.19, 0.23), (0.27, 0.35), (0.35, 0.43), (0.47, 0.51), (0.51, 0.55)]
    p0 = torch.tensor([b[1] - b[0] for b in bins], dtype=torch.float32)
    p0 = p0 / p0.sum()

    # Shared base 3 waves (48 source episodes) for all 3 regimes so budget is 100% matched (6 waves total each)
    print("[G5 TILT] Collecting shared base 3 waves (48 episodes)...")
    base_ds = _collect_waves_with_mass_sampler(
        cfg, actor, decoder, device, num_waves=3, src_envs=16, branch_batch=4,
        origin_stride=22, seed_offset=args.seed + 5000, ep_id_start=0,
        mass_sampler_fn=lambda n, w, g: _sample_masses_from_bins(n, bins, p0, device, g),
    )

    # Compute per-bin task cost (for tilt_cost) and per-bin finite-bank r_sel (for tilt_rsel) on base_ds ONLY
    bin_cost = torch.zeros(len(bins))
    for bi, (lo, hi) in enumerate(bins):
        m = (base_ds["payload_mass"] >= lo) & (base_ds["payload_mass"] <= hi)
        bin_cost[bi] = base_ds["J"][m, 0].mean() if m.any() else base_ds["J"][:, 0].mean()
    q_cost, kl_cost = _compute_tilted_weights(bin_cost, p0, kappa=0.30, alpha=0.25)

    print("[G5 TILT] Training interim model on base 3 waves to measure training-pool r_sel...")
    interim_model = _train_single_model_e(base_ds, cfg, device, epochs=20, seed=args.seed)
    fut_base = build_future_tokens(
        base_ds["knots"].to(device), base_ds["prev_action"].to(device),
        base_ds["ref_preview"].to(device), base_ds["drone_pos"].to(device), decoder.knot_indices, dt,
    )
    with torch.no_grad():
        jh_b = torch.cat([
            interim_model(base_ds["hist"][i:i+64].to(device), base_ds["pad_mask"][i:i+64].to(device), fut_base[i:i+64], base_ds["c_u"][i:i+64].to(device), cfg)["J_hat"].cpu()
            for i in range(0, len(base_ds["J"]), 64)
        ], dim=0)
    sel_b = jh_b.argmin(dim=-1)
    rsel_b = base_ds["J"].gather(1, sel_b[:, None]).squeeze(1) - base_ds["J"].min(dim=-1).values
    bin_rsel = torch.zeros(len(bins))
    for bi, (lo, hi) in enumerate(bins):
        m = (base_ds["payload_mass"] >= lo) & (base_ds["payload_mass"] <= hi)
        bin_rsel[bi] = rsel_b[m].mean() if m.any() else rsel_b.mean()
    q_rsel, kl_rsel = _compute_tilted_weights(bin_rsel, p0, kappa=0.30, alpha=0.25)

    print(f"[G5] p0       = {[round(x, 3) for x in p0.tolist()]}")
    print(f"[G5] q_cost   = {[round(x, 3) for x in q_cost.tolist()]} (KL={kl_cost:.4f})")
    print(f"[G5] q_rsel   = {[round(x, 3) for x in q_rsel.tolist()]} (KL={kl_rsel:.4f})")

    regimes = [
        ("uniform", p0, 0.0),
        ("tilt_cost", q_cost, kl_cost),
        ("tilt_rsel", q_rsel, kl_rsel),
    ]
    results = {
        "bins": bins,
        "p0": p0.tolist(),
        "bin_cost": bin_cost.tolist(),
        "bin_rsel": bin_rsel.tolist(),
        "regimes": {},
    }

    env_eval = SlungLoadEnv(cfg, num_envs=64, device="cuda:0", mass_split="holdout", task_mode="straight", seed=211)
    mppi = SlungMPPI(cfg, decoder, device)
    hb = HistoryBuffer(64, L, env_eval.obs_dim, device)

    for r_idx, (r_name, q_dist, kl_val) in enumerate(regimes):
        print(f"[G5 TILT] Collecting 3 adaptive waves for regime={r_name}...")
        extra_ds = _collect_waves_with_mass_sampler(
            cfg, actor, decoder, device, num_waves=3, src_envs=16, branch_batch=4,
            origin_stride=22, seed_offset=args.seed + 6000 + 100 * r_idx, ep_id_start=1000 * (r_idx + 1),
            mass_sampler_fn=lambda n, w, g, qd=q_dist: _sample_masses_from_bins(n, bins, qd, device, g),
        )
        merged = {k: torch.cat((base_ds[k], extra_ds[k]), dim=0) for k in base_ds.keys()}
        model = _train_single_model_e(merged, cfg, device, epochs=40, seed=args.seed)
        torch.save({"arch": "hist_tf_decomp", "state_dict": model.state_dict(), "cfg": cfg}, out_dir / f"E_{r_name}.pt")

        # Offline evaluation on identical external held-out test set
        with torch.no_grad():
            jh_te = torch.cat([
                model(ref_ds["hist"][te_idx[i:i+64]].to(device), ref_ds["pad_mask"][te_idx[i:i+64]].to(device), fut_te[i:i+64], ref_ds["c_u"][te_idx[i:i+64]].to(device), cfg)["J_hat"].cpu()
                for i in range(0, len(te_idx), 64)
            ], dim=0)
        off_m = _eval_offline_selection(jh_te, ref_ds["J"][te_idx])

        # Closed-loop evaluation on dev holdout (straight + turn, seed=211) & ood_all (straight, seed=91000)
        cl = {}
        for task_m, sp, sd in [("straight", "holdout", 211), ("turn", "holdout", 211), ("straight", "ood_all", 91000)]:
            mppi_gen = torch.Generator(device=device).manual_seed(sd + 777)
            def _pol(obs, e, step, vm=model, mg=mppi_gen):
                if step == 0:
                    hb.reset()
                hb.push(obs)
                rp = e.get_ref_preview(decoder.knot_indices)
                prop = actor(obs, rp)
                h_c, pm_c = hb.get()
                dpos = obs[:, :3]
                gate = (obs[:, 21:24].norm(dim=-1) / 0.5 + obs[:, 24:27].norm(dim=-1) / 0.5).clamp(0.0, 1.0)
                ns = 0.30 + 0.70 * gate
                def _sc(kc, Uc):
                    ft = build_future_tokens(kc, e.prev_action, rp, dpos, decoder.knot_indices, dt)
                    cu = compute_action_cost(Uc, e.prev_action[:, None, :].expand(-1, Uc.shape[1], 3), cfg)
                    return vm(h_c, pm_c, ft, cu, cfg)["J_hat"]
                a_out, _ = mppi.select(prop, e.prev_action, _sc, generator=mg, select_mode_override="mean_only", antithetic=True, temperature_override=0.50, noise_scale_per_env=ns)
                return a_out
            m_cl, _ = evaluate_controller(env_eval, _pol, cfg, sp, task_m, seed=sd)
            cl[f"{task_m}_{sp}"] = m_cl

        results["regimes"][r_name] = {
            "q": q_dist.tolist(),
            "kl": kl_val,
            "num_origins": int(len(merged["J"])),
            "offline_ext_test": off_m,
            "closed_loop": cl,
        }
        print(
            f"[G5 Result] {r_name:10s} | KL={kl_val:.3f} | off_r_sel={off_m['r_sel_mean']:.2f} | "
            f"str_dev={cl['straight_holdout']['success_rate']*100:5.1f}% (cost={cl['straight_holdout']['fixed_horizon_cost']:.1f}) | "
            f"trn_dev={cl['turn_holdout']['success_rate']*100:5.1f}% (cost={cl['turn_holdout']['fixed_horizon_cost']:.1f}) | "
            f"str_ood={cl['straight_ood_all']['success_rate']*100:5.1f}% (cost={cl['straight_ood_all']['fixed_horizon_cost']:.1f})"
        )

    (out_dir / "g5_tilt_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"[G5 TILT] Saved -> {out_dir}")


def main() -> None:
    p = argparse.ArgumentParser(description="Slung-load sequence-value predictive control pipeline")
    sub = p.add_subparsers(dest="cmd", required=True)

    p1 = sub.add_parser("g1")
    p1.add_argument("--config", default=None)
    p1.add_argument("--output", required=True)
    p1.add_argument("--num-envs", type=int, default=64)
    p1.add_argument("--actor-epochs", type=int, default=25)
    p1.add_argument("--seed", type=int, default=11)
    p1.add_argument("--allow-existing", action="store_true")

    pc = sub.add_parser("collect")
    pc.add_argument("--config", default=None)
    pc.add_argument("--actor", required=True)
    pc.add_argument("--output", required=True)
    pc.add_argument("--source-envs", type=int, default=16)
    pc.add_argument("--branch-origins-per-batch", type=int, default=4)
    pc.add_argument("--waves", type=int, default=6)
    pc.add_argument("--origin-stride", type=int, default=20)
    pc.add_argument("--seed", type=int, default=11)
    pc.add_argument("--allow-existing", action="store_true")

    p2 = sub.add_parser("g2")
    p2.add_argument("--dataset", required=True)
    p2.add_argument("--output", required=True)
    p2.add_argument("--epochs", type=int, default=35)
    p2.add_argument("--batch-size", type=int, default=32)
    p2.add_argument("--lr", type=float, default=1e-3)
    p2.add_argument("--lambda-diff", type=float, default=0.5)
    p2.add_argument("--safe-rms-weighted", action="store_true")
    p2.add_argument("--amp-bf16", action="store_true")
    p2.add_argument("--seed", type=int, default=11)
    p2.add_argument("--allow-existing", action="store_true")

    p3 = sub.add_parser("g3")
    p3.add_argument("--config", default=None)
    p3.add_argument("--actor", required=True)
    p3.add_argument("--g2-dir", required=True)
    p3.add_argument("--output", required=True)
    p3.add_argument("--num-envs", type=int, default=64)
    p3.add_argument("--tasks", default="straight,turn")
    p3.add_argument("--splits", default="train,holdout,ood_all")
    p3.add_argument("--methods", default=None)
    p3.add_argument("--select-mode", default=None)
    p3.add_argument("--antithetic", action="store_true")
    p3.add_argument("--temperature", type=float, default=None)
    p3.add_argument("--error-gated-min-scale", type=float, default=None)
    p3.add_argument("--lambda-terminal", type=float, default=None)
    p3.add_argument("--seed", type=int, default=11)
    p3.add_argument("--allow-existing", action="store_true")

    pa = sub.add_parser("audit")
    pa.add_argument("--config", default=None)
    pa.add_argument("--dataset", default=None)
    pa.add_argument("--raw-traj", default=None)
    pa.add_argument("--output", default=None)

    p5 = sub.add_parser("g5")
    p5.add_argument("--config", default=None)
    p5.add_argument("--actor", required=True)
    p5.add_argument("--ref-dataset", required=True)
    p5.add_argument("--output", required=True)
    p5.add_argument("--seed", type=int, default=11)
    p5.add_argument("--allow-existing", action="store_true")

    args = p.parse_args()
    if args.cmd == "g1":
        run_g1(args)
    elif args.cmd == "collect":
        run_collect(args)
    elif args.cmd == "g2":
        run_g2(args)
    elif args.cmd == "g3":
        run_g3(args)
    elif args.cmd == "audit":
        run_audit(args)
    elif args.cmd == "g5":
        run_g5_tilt(args)


if __name__ == "__main__":
    main()
