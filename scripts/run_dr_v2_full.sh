#!/usr/bin/env bash
set -euo pipefail
cd /home/ubuntu/SymVal_dr_v2
PY=/home/ubuntu/.conda/envs/quadrotor-clf-mppi/bin/python
export PYTHONPATH=.

echo "=== [STAGE 1/10] Full Paper Suite (5 seeds, 400Hz CTBR + Plan-A DR) started at $(date) ==="
$PY -u scripts/run_f330_full_paper_suite.py

echo "=== [STAGE 2/10] Train remaining 4 DR-PPO seeds (22,33,44,55) + 10-task eval at $(date) ==="
$PY -u -c '
import torch
from envs.slung_load import load_slung_config
from scripts.run_f330_full_paper_suite import train_residual_dr_ppo_f330, CKPT_DIR
cfg = load_slung_config("configs/airframes/dji_f330_06m.json")
dev = torch.device("cuda:0")
for sd in (22, 33, 44, 55):
    p = CKPT_DIR / f"residual_dr_ppo_seed{sd}.pt"
    if not p.exists():
        print(f"  Training Residual DR-PPO seed={sd}...", flush=True)
        net = train_residual_dr_ppo_f330(cfg, dev, seed=sd, num_iters=130)
        torch.save({"state_dict": net.state_dict()}, p)
'
$PY -u scripts/eval_ppo_5seed_10task.py

echo "=== [STAGE 3/10] P0 / B0 / S3 Verification at $(date) ==="
$PY -u scripts/exp_p0_b0_s_verify.py

echo "=== [STAGE 4/10] Exp A: Rollout-MPC vs Ours at $(date) ==="
$PY -u scripts/exp_a_rollout_mpc_vs_symval.py

echo "=== [STAGE 5/10] Exp B: 8-Objective Loss Ablation at $(date) ==="
$PY -u scripts/exp_b_diff_loss_ablation.py

echo "=== [STAGE 6/10] Exp C/D: Horizon & Knot Sweeps at $(date) ==="
$PY -u scripts/exp_cd_horizon_and_knots.py

echo "=== [STAGE 7/10] Exp E/F/G: 12 Continuous Metrics, D4, Froude, TILT at $(date) ==="
$PY -u scripts/exp_efg_metrics_sym_froude_tilt.py

echo "=== [STAGE 8/10] Weight Sensitivity, Tuned L1-LQR & KV Timing Audit at $(date) ==="
$PY -u scripts/exp_weight_and_l1_audit.py

echo "=== [STAGE 9/10] 5-Seed Bulky-Payload Drag & Combined-DR Stress Eval at $(date) ==="
$PY -u scripts/eval_bulky_drag_5seed.py

echo "=== [STAGE 10/10] Export Split-ONNX Models at $(date) ==="
$PY -u deploy/export_onnx.py --ckpt runs/f330_full/ckpts/rel_tilt_seed11.pt --cfg configs/airframes/indoor_quad_06m.json --out-dir deploy/onnx_models/indoor_quad

echo "=== ALL 10 STAGES COMPLETED AT $(date) ==="
