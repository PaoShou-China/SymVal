#!/usr/bin/env bash
set -e
cd /home/ubuntu/桌面/cdh/quadrotor-clf-mppi
PY=/home/ubuntu/.conda/envs/quadrotor-clf-mppi/bin/python
mkdir -p runs/revision_exp_a runs/revision_exp_b runs/revision_exp_cd runs/revision_exp_efg
echo "[MASTER] Resuming Revision Suite at $(date)!"
if [ ! -f runs/revision_exp_a/exp_a_results.json ]; then
  PYTHONPATH=. $PY -u scripts/exp_a_rollout_mpc_vs_symval.py > runs/revision_exp_a/exp_a.log 2>&1
  echo "[MASTER] Exp A finished at $(date)."
else
  echo "[MASTER] Exp A already done, skipping."
fi
if [ ! -f runs/revision_exp_efg/exp_efg_results.json ]; then
  PYTHONPATH=. $PY -u scripts/exp_efg_metrics_sym_froude_tilt.py > runs/revision_exp_efg/exp_efg.log 2>&1
  echo "[MASTER] Exp EFG + 12Metrics + Theory finished at $(date)."
else
  echo "[MASTER] Exp EFG already done, skipping."
fi
if [ ! -f runs/revision_exp_b/exp_b_results.json ]; then
  PYTHONPATH=. $PY -u scripts/exp_b_diff_loss_ablation.py > runs/revision_exp_b/exp_b.log 2>&1
  echo "[MASTER] Exp B (B0-B7) finished at $(date)."
else
  echo "[MASTER] Exp B already done, skipping."
fi
if [ ! -f runs/revision_exp_cd/exp_cd_results.json ]; then
  PYTHONPATH=. $PY -u scripts/exp_cd_horizon_and_knots.py > runs/revision_exp_cd/exp_cd.log 2>&1
  echo "[MASTER] Exp CD finished at $(date)."
else
  echo "[MASTER] Exp CD already done, skipping."
fi
echo "[MASTER] ALL REVISION EXPERIMENTS DONE at $(date)!"
