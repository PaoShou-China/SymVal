# SymVal: Learning Closed-Loop Cost Differences for Quadrotor Transport with Unknown Payload Mass

Code, verification suite, deployment tools, and complete 5-seed simulation results for **SymVal**, a rollout-free predictive controller for agile quadrotor slung-load transport under unknown payload mass, actuator lag, unilateral cable tension, and wind gusts.

---

## Core Idea (50 Hz Control Loop)

Instead of rolling out dynamics step-by-step online, SymVal scores candidate residual acceleration sequences directly atop a nominal **CARE LQR–Flatness** baseline controller:

1. **Encode history once**: Pass the recent yaw-aligned observation window ($L_H = 32$, 34D) through a 2-layer Transformer once per step to form a shared $(K, V)$ cache.
2. **Score candidates in parallel**: Evaluate $66$ spline residual sequences ($K = 6$ knots, $H = 64$ steps / $1.28\text{ s}$) via zero-copy cross-attention (`32` coarse + `32` refined + `2` re-scored means), reusing the same $(K, V)$ cache.
3. **Learn relative cost differences**: Train on shared-snapshot closed-loop Genesis branches (recomputing baseline feedback at every step) with component supervision plus signed relative-cost loss, removing shared history-dependent baseline bias while preserving cost scale.
4. **Zero-residual fallback**: Apply only the first residual of the selected sequence if it beats the zero-residual baseline; otherwise retain baseline feedback.

---

## Repository Layout

```text
SymVal/
├── configs/airframes/     # F330 benchmark config (dji_f330_06m.json) + 7 RflySim/FlyEval presets
├── envs/                  # Hardened Genesis slung-load env (lag, delay, hook torque, wind, downwash)
├── mbrl/                  # CrossAttnSequenceValueNet, LQR-Flatness baseline, MPPI/Hybrid/CEM, D4, Froude
├── scripts/               # 5-seed benchmark, ablation, rollout-MPC, and P0/B0/S3 verification scripts
├── deploy/                # Split-ONNX export/runtime, Gazebo Harmonic (DART), ROS 2 + PX4 Offboard node
├── runs/exp_133716/       # Complete 5-seed JSON logs (P0/B0/S3, Exp A/B/C/D/E/F/G, 5-seed DR-PPO)
├── tests/                 # Unit & deployment tooling tests
└── AUDIT.md               # Code, physics, and data provenance audit
```

---

## Key 5-Seed F330 Results (`0.85 kg`, `L0 = 0.60 m`, OOD masses `{0.06, 0.09, 0.50, 0.55} kg`)

| Benchmark (5 Seeds, 320 OOD eps/task/seed) | Baseline / Reference | **SymVal (Ours)** | Source Log |
|---|---|---|---|
| **10-Task OOD Success** (Table III) | LQR–Flat `58.6±1.4%` · DR-PPO `74.1±1.8%` | **`98.6 ± 0.7%`** | `ppo_5seed_10task.json` |
| **5-Task Shared Maneuvers** (Table IV) | $\mathcal{L}_1$-LQR `50.0%` · Hist-TF `80.3%` | **`98.2%`** MPPI · **`98.6%`** Hybrid · **`98.8%`** CEM | `f330_master_results.json` |
| **8-Objective Loss Ablation** (U-Turn, Table V) | Components `47.8%` · RankNet `65.6%` | **`93.4–95.9%`** (signed relative-cost) | `reused/exp_b_results.json` |
| **Rollout-MPC (3 Whip Tasks, 4-substep ODE)** | Nominal `52.0%` · Oracle `59.7%` · Learned-Dyn `87.8%` | **`94.1%`** ($\rho=0.696$, regret `1.97`) | `exp_a_fixed_rk4/exp_a_results.json` |
| **Continuous Metrics & $D_4$** (Table VI) | LQR RMSE `0.473 m`, $\mathrm{CVaR}_{95}$ `46.0`, $\mathcal{E}_{\mathrm{sym}}$ `185.7` | RMSE **`0.427 m`**, $\mathrm{CVaR}_{95}$ **`37.0`**, $\mathcal{E}_{\mathrm{sym}}$ **`18.8`** | `reused/exp_efg_results.json` |
| **Scoring Latency (66 Evals, $B=1$)** | RK2 Rollout `23.68 ms` p50 | **`2.47 ms`** RTX 3090 · **`2.38 ms`** 4t split-ONNX | `runtime_f330.json` |

---

## Quickstart

```bash
# 1. Install dependencies (PyTorch + CUDA, Genesis for GPU simulation)
pip install -r requirements.txt

# 2. Run P0 correctness tests, B0 gradient-equivalence proof, and S3 bound audit
PYTHONPATH=. python scripts/exp_p0_b0_s_verify.py

# 3. Reproduce 5-seed experiments (all scripts save incremental JSONs)
PYTHONPATH=. python scripts/exp_b_diff_loss_ablation.py        # 8-loss ablation (Table V)
PYTHONPATH=. python scripts/exp_a_rollout_mpc_vs_symval.py     # Rollout-MPC comparison
PYTHONPATH=. python scripts/exp_cd_horizon_and_knots.py        # Horizon & knot sweeps (Fig. 6)
PYTHONPATH=. python scripts/exp_efg_metrics_sym_froude_tilt.py # Continuous metrics, D4, Froude, TILT

# 4. Export split ONNX (1x Encoder + KV-Cached Critic) & deploy on ROS 2 / PX4 or Gazebo Harmonic
PYTHONPATH=. python deploy/export_onnx.py --ckpt runs/f330_full/ckpts/rel_tilt_seed11.pt \
    --cfg configs/airframes/dji_f330_06m.json --out-dir deploy/onnx_models/f330
bash deploy/gazebo/run_gazebo_demo.sh
```
