# Rollout-Free Predictive Control for Quadrotor Slung-Load Transport via Closed-Loop Cost-Difference Learning

[![Project Page](https://img.shields.io/badge/Project_Page-GitHub_Pages-1e3a8a?style=flat-square)](https://paoshou-china.github.io/SymVal/)
[![Code](https://img.shields.io/badge/Code-50Hz_ROS2_&_ONNX-334155?style=flat-square)](https://github.com/PaoShou-China/SymVal)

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
├── configs/airframes/     # Configurable quadrotor presets (indoor_quad_06m.json + 7 presets)
├── envs/                  # Hardened Genesis slung-load env (lag, delay, hook torque, wind, downwash)
├── mbrl/                  # CrossAttnSequenceValueNet, LQR-Flatness baseline, MPPI/Hybrid/CEM, D4, Froude
├── scripts/               # 5-seed benchmark, ablation, rollout-MPC, and P0/B0/S3 verification scripts
├── deploy/                # Split-ONNX export/runtime, Gazebo Harmonic (DART), ROS 2 + PX4 Offboard node
├── runs/exp_133716/       # Complete 5-seed JSON logs (P0/B0/S3, Exp A/B/C/D/E/F/G, 5-seed DR-PPO)
├── tests/                 # Unit & deployment tooling tests
└── AUDIT.md               # Code, physics, and data provenance audit
```

---

## Key 5-Seed Benchmark Results (50 Hz CTBR / 400 Hz Inner Rate Loop, OOD Payloads & Gusts)

| Benchmark (5 Seeds, 320 OOD eps/task/seed) | Baseline / Reference | **SymVal (Ours)** | Source Log |
|---|---|---|---|
| **10-Task OOD Success** (Table III) | LQR–Flat `69.2±1.5%` · DR-PPO `69.6±10.2%` | **`97.9 ± 0.8%`** | `ppo_5seed_10task.json` |
| **5-Task Shared Maneuvers** (Table IV) | $\mathcal{L}_1$-LQR (tuned) `56.0%` · Hist-TF `83.2%` | **`97.5%`** MPPI · **`98.1%`** Hybrid · **`98.4%`** CEM | `weight_and_l1_audit.json` |
| **8-Objective Loss Ablation** (U-Turn, Table V) | Components `44.7%` · RankNet `60.0%` | **`89.1–96.1%`** (signed relative-cost) | `reused/exp_b_results.json` |
| **Zero-Retraining Cost-Weight Sensitivity** | Unit `[1,1,1,1]`: `94.5%` | **`97.8–98.1%`** across `0.5×–2.0×` swing weight | `weight_and_l1_audit.json` |
| **Rollout-MPC (3 Whip Tasks, 4-substep ODE)** | Nominal `53.0%` · Oracle `61.0%` · Learned-Dyn `87.5%` | **`92.7%`** ($\rho=0.719$, regret `1.81`) | `exp_a_fixed_rk4/exp_a_results.json` |
| **Continuous Metrics & $D_4$** (Table VI) | LQR RMSE `0.466 m`, $\mathrm{CVaR}_{95}$ `45.0`, $\mathcal{E}_{\mathrm{sym}}$ `173.9` | RMSE **`0.420 m`**, $\mathrm{CVaR}_{95}$ **`36.4`**, $\mathcal{E}_{\mathrm{sym}}$ **`18.8`** | `reused/exp_efg_results.json` |
| **Scoring Latency (66 Evals, $B=1$)** | RK2 Rollout `23.68 ms` p50 | **`2.32 ms`** RTX 3090 · **`2.39 ms`** 4t split-ONNX | `runtime_f330.json` |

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
    --cfg configs/airframes/indoor_quad_06m.json --out-dir deploy/onnx_models/indoor_quad
bash deploy/gazebo/run_gazebo_demo.sh
```

---

## Real-to-Sim-to-Real Workflow & Minimal Flight Plan (Quadrotor + Mocap, ~Half-Day)

Our deployment pipeline closes the **Real → Sim → Real** loop in three minimal steps (~24 payload flights total, zero retuning, no heavy hardware ablations):

```text
[1. Real → Sim (3 min empty-quad flight)]  deploy/sysid_quad.py
       ↓ fits max_motor_thrust_N, drag_lin_q, drag_quad_q, motor_tau -> updates indoor_quad_06m.json
[2. Sim (Genesis 400 Hz CTBR inner loop)]  50 Hz (ω_des, T_d) + 400 Hz Pixhawk rate loop -> split-ONNX
       ↓ zero-shot export (2.38 ms CPU, <1e-4 parity)
[3. Sim → Real (50 Hz ROS 2 Offboard)]     deploy/ros2_px4_node.py -> Body-Rate + Thrust (FLU / FRD)
```

All 8-loss, $D_4$, horizon, and knot ablations remain in 5-seed simulation; hardware focuses strictly on comparing **3 controllers**—**`LQR–Flat`** (nominal baseline), **`L1–LQR`** (classical adaptive), and **`SymVal`** (ours)—switched via a single CLI flag.

### 1. Real → Sim Calibration & Pre-Flight Checklist (Bench + 3 min Empty Flight)
- **Hardware**: X-quadrotor with low-stretch cable (e.g., 1 mm Dyneema/Kevlar), Pixhawk (400 Hz inner rate loop), and 200 Hz OptiTrack/Vicon markers on both quadrotor and payload.
- **One-Command Empty-Quad System Identification (`deploy/sysid_quad.py`)**: Fly 30 s hover + 60 s figure-8 without payload to identify thrust scale, body-frame linear/quadratic rotor drag, and rate lag, feeding directly back into Genesis:
  ```bash
  python deploy/sysid_quad.py path/to/empty_flight.csv --quad-mass 0.85 \
      --base-config configs/airframes/indoor_quad_06m.json \
      --out-config configs/airframes/indoor_quad_sysid.json
  ```
- **3 Must-Measure Physical Parameters** (if calibrating manually in `configs/airframes/indoor_quad_06m.json`):
  1. `quad_mass`: actual weighed airframe mass **including battery** (default `0.85 kg`).
  2. `cable_length`: actual physical hook-to-payload cable length `L` (default `0.60 m`).
  3. `max_motor_thrust_N`: calibrate from real hover throttle `hover_throttle` under nominal load `m_q + m_{p0}` so Offboard engage has zero altitude drop/jump:
     ```text
     max_motor_thrust_N = (quad_mass + nominal_payload_mass) * 9.81 / (4 * 0.98 * hover_throttle)
     ```
- **Frame Convention for `quad_omega` & Body-Rate + Thrust Output** (critical — prevents inverted-axis flips!):
  - **Angular velocity input (`obs["quad_omega"]`)**: `deploy/ros2_px4_node.py` sets `"omega_in_world": False` (body-frame **FLU**).
    - **MAVROS** (`/mavros/local_position/odom`): already **FLU body frame** — use directly.
    - **PX4 uXRCE-DDS** (`VehicleAngularVelocity`, **FRD**): negate `wy, wz` (`[wx, -wy, -wz]`) before feeding into `obs["quad_omega"]`.
  - **Body-Rate + Thrust setpoint output**: `deploy/ros2_px4_node.py` publishes both frames:
    - `/symval/px4_rates_setpoint` (**FLU**, positive `thrust_norm_proj`) → for **MAVROS** `setpoint_raw/attitude`.
    - `/symval/px4_rates_frd_setpoint` (**FRD**, negated `wy, wz` and `-thrust_norm_proj`) → for **PX4** `px4_msgs/VehicleRatesSetpoint`.
- **Safety**: Takeoff & landing always in **Pixhawk native Position mode**; switch to ROS 2 Offboard (`deploy/ros2_px4_node.py`, 50 Hz) only after stable hover. Built-in `100 ms` watchdog (monitors **both** quadrotor and payload mocap) + geofence/tilt/swing guard auto-reverts to Pixhawk Hold.
- **Latency benchmark (no flying)**: Run `deploy/onnx_runtime.py` for 1,000 steps on the onboard computer to log p50/p95 CPU latency.

### 2. Core Comparative Flight Matrix (3 Tests Only, `N = 3` Trials / Controller)

| # | Flight Test | Payload / Setup | Compared Controllers | Flights | What It Proves (for Fig. 7) |
|---|---|---|---|---:|---|
| **1** | **180° Reversal (Hero)** | Heavy unseen (`~0.40–0.45 kg`), `L = 0.60 m` | `LQR–Flat` vs. `L1–LQR` vs. **`SymVal`** *(opt. `Hist-TF`)* | **9** *(+3)* | Fixed-camera strobe photo + mocap `\|e_p(t)\|`, `θ(t)` return-swing reduction |
| **2** | **Blind Payload Swap** | Light (`~0.15 kg`) & Heavy (`~0.45 kg`), straight `3 m` | `LQR–Flat` vs. `L1–LQR` vs. **`SymVal`** (frozen) | **9** | Zero-retuning unknown-mass generalization across light & heavy loads |
| **3** | **Hover + Fan Gust** | `~0.35–0.45 kg`, box fan (`~2.5–3.0 m/s` lateral) | `LQR–Flat` vs. `L1–LQR` vs. **`SymVal`** | **6–9** | Peak lateral excursion `\|e_y\|` & swing damping under wind |
| *(Opt.)* | *Cable Swap* | *Swap to `L = 0.90 m`, straight `3 m`* | *`LQR(L)` vs. **`SymVal`** (Raw, zero retrain)* | *4* | *Zero-retraining cable-length transfer (only if time permits)* |

> **What we skip on hardware**: No loss/D4/TILT/horizon/knot ablations and no online rollout-MPC flights (already covered by 5-seed simulation).

### 3. One-Command Log Parsing
```bash
# Start 50 Hz ROS 2 Offboard node (switches cleanly from Pixhawk Position hover)
source /opt/ros/humble/setup.bash && python3 deploy/ros2_px4_node.py

# Parse mocap/PX4 flight CSVs -> RMSE, overshoot, settling time, max swing & paper plots
PYTHONPATH=. python deploy/parse_flight_log.py path/to/flight_log.csv --out-dir runs/real_flight_parsed
```
