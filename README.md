# SymVal: Rollout-Free Symmetry-Grounded Predictive Control for Agile Aerial Transport Under Unknown Payloads

Official code, pretrained 5-seed critics, and complete experimental result logs for **SymVal**, a rollout-free predictive control framework for agile quadrotor slung-load transport under unknown payload mass, unilateral cable slack, hook-induced attitude torques, actuator lag, thrust-efficiency sag, and wind gusts.

---

## Overview

At each **50 Hz** control step (`20 ms` budget), SymVal:
1. Encodes the recent yaw-aligned proprioceptive history ($L_H = 32$) **once** into a shared key–value cache $(K_{\text{mem}}, V_{\text{mem}})$.
2. Evaluates $M = 66$ candidate spline residual sequences ($K = 6$ knots, $H = 64$ steps / $1.28\text{ s}$) via zero-copy cross-attention directly atop a lag-aware **CARE LQR–Flatness** feedback chassis.
3. Predicts physically decomposed stage, terminal, and failure heads trained with shift-invariant **all-pairs difference supervision ($\mathcal{L}_{\text{diff}}$)**, horizontal **$D_4$ augmentation**, **Froude cable-length scaling**, and survival-gated **Rel-KL-TILT**.
4. Drives planner-agnostic stateless two-stage search (**MPPI**, **CEM–MPPI Hybrid**, or **CEM**) with zero-residual fallback.

---

## Repository Structure

```text
SymVal/
├── configs/                        # Frozen protocol (slung_load.json) & airframe presets (configs/airframes/)
├── deploy/                         # Deployment runtime, Gazebo Harmonic (Sim 8) & ROS 2 + PX4 Offboard
│   ├── symval_runtime.py           # Standalone 50 Hz controller & localhost TCP inference server
│   ├── ros2_px4_node.py            # ROS 2 Humble + PX4 Offboard 50 Hz node with watchdog
│   └── gazebo/                     # Gazebo Sim 8 (DART 400 Hz) SDF world, closed-loop runner & demo script
├── docs/                           # Acceptance criteria, experiment logs, and audit notes
├── envs/                           # Genesis GPU realistic slung-load env & MuJoCo RK4 tendon env
├── mbrl/                           # Cross-Attn Sequence Critic, LQR-Flatness chassis, MPPI/CEM, D4 & Froude
├── scripts/
│   ├── run_full_5seed_sota.py      # Full 5-seed x 300-epoch SOTA & ablation benchmark suite
│   └── validate_airframe_config.py # Automated TWR, stretch & CARE LQR Hurwitz validator for custom airframes
├── runs/v2_full/
│   ├── *.json                      # All logged experimental JSON results (10-task, SOTA, ablations, Froude, timing)
│   ├── mujoco_sim2sim/*.json       # Zero-shot Genesis-to-MuJoCo inextensible tendon transfer logs
│   ├── realistic/rel_tilt_seed*.pt # 5-seed pretrained SymVal critics (seeds 11, 22, 33, 44, 55; 2.8 MB each)
│   └── run_*.py                    # Reproducible suite & rendering scripts
├── tests/                          # 77 unit & cross-engine physics audit tests
├── slung_pipeline.py               # Data collection, training, and evaluation pipeline
├── slung_v2_cli.py                 # CLI entry point
└── requirements.txt
```

---

## Key 5-Seed Experimental Results (Unified OOD Protocol: $\eta \in [0.90, 1.05]$, 1,600 eps/task)

### 1. Ten-Task Realistic Genesis Benchmark (Success Rate, %)
| Metric | LQR–Flat | Res. DR-PPO | Uniform (no TILT) | **SymVal (Ours)** |
|---|---:|---:|---:|---:|
| Nominal-5 Mean | 72.0 | 66.9 | **98.4** | **98.4** |
| Whip-5 Mean | 49.6 | 37.7 | 83.7 | **84.4** |
| **10-Task Mean** | 60.8 ± 4.9 | 52.3 | 91.0 ± 2.8 | **91.4 ± 2.7** |

### 2. Unified 5-Seed SOTA & Planner Comparison (Success Rate, %)
| Task | $\mathcal{L}_1$-LQR (5s) | Hist-TF (5s, 300ep) | SymVal MPPI | SymVal Hybrid | **SymVal CEM** |
|---|---:|---:|---:|---:|---:|
| Straight | 78.9 ± 1.6 | 85.1 ± 1.7 | 97.4 ± 0.7 | 98.6 ± 0.4 | **98.8 ± 0.3** |
| 90° Turn | 84.5 ± 1.1 | 88.0 ± 2.0 | 98.0 ± 0.7 | 98.9 ± 0.5 | **99.3 ± 0.5** |
| Whip Sprint | 56.6 ± 1.5 | 53.6 ± 3.0 | 70.8 ± 5.2 | 74.4 ± 5.7 | **75.2 ± 5.5** |
| 180° U-Turn | 20.6 ± 0.8 | 60.3 ± 4.6 | 84.5 ± 3.4 | 87.6 ± 2.7 | **88.0 ± 2.9** |
| 3D Climb | 77.8 ± 1.2 | 87.0 ± 0.8 | 96.7 ± 1.1 | 97.6 ± 0.9 | **97.9 ± 0.7** |
| **5-Task Mean** | **63.7** | **74.8** | **89.5** | **91.4** | **91.8** |

### 3. Controlled 5-Seed × 300-Epoch + $D_4$ Ranking & Closed-Loop Ablation
| Scorer (5 seeds) | $r_{\text{sel}}\downarrow$ | Spearman $\rho\uparrow$ | Top-3 (%)$\uparrow$ | 0-Anchor False Accept (%)$\downarrow$ | 180° U-Turn (%)$\uparrow$ |
|---|---:|---:|---:|---:|---:|
| Scalar | 13.6 ± 3.1 | 0.771 | 50.0 | 42.7 | 31.5 ± 5.2 |
| +Decomp. | 12.0 ± 2.5 | 0.783 | 51.6 | 42.3 | 37.4 ± 11.0 |
| +$\mathcal{L}_{\text{diff}}$ | **3.8 ± 0.5** | **0.920** | **82.2** | **13.7** | **85.0 ± 4.5** |
| +Rel-KL-TILT (Full) | 3.9 ± 0.7 | 0.919 | **82.2** | 14.3 | 84.5 ± 3.4 |

### 4. Runtime & Efficiency (0.72M Parameters, ~0.30 GFLOPs/step, 66 Evals)
- **RTX 3090 GPU**: `2.23 ms` (PyTorch FP32 Eager) / `0.81 ms` (FP32 CUDA Graph) / **`0.55 ms`** (FP16 CUDA Graph)
- **Desktop CPU (PyTorch FP32)**: `4.37 ms` (1 thread) / `2.55 ms` (4 threads) / `3.67–4.86 ms` end-to-end closed-loop step (vs. `23.68 ms` nominal RK2 rollout MPPI and `91.95 ms` $\mathcal{L}_1$-RK2 rollout MPPI).

### 5. 1:1 Paired Zero-Shot Genesis vs. Gazebo Harmonic (Sim 8.15.0, DART 400 Hz) Validation
Trained exclusively in Genesis, the frozen `rel_tilt_seed11.pt` critic is evaluated **zero-shot** in **Gazebo Sim 8.15.0 (DART 400 Hz)** under a strict 1:1 physical twin of `RealisticSlungEnv` (identical `slung_reference()` trajectories, `quadrotor.urdf` inertia `[0.02, 0.02, 0.035]`, 4-motor X-Mixer saturation & slew limits, $30\text{ ms}$ motor lag, thrust efficiency $\eta$, $20\text{ ms}$ delay, $5\text{ cm}$ hook torque, unilateral $k_c=1200\text{ N/m}$ cable, body-frame induced rotor drag, and proprioceptive noise) across **20 paired OOD episodes** ($5$ canonical tasks $\times$ $4$ OOD masses $\{0.08, 0.12, 0.60, 0.65\}\text{ kg}$) at **50 Hz (`5.5 ms` p50 end-to-end latency)**:

| Metric (20 Paired OOD Episodes) | **Genesis 1.4.7 (CUDA)** | **Gazebo Sim 8.15 (DART 400 Hz)** | Cross-Engine Δ |
|---|---:|---:|---:|
| LQR–Flat Overall Success | `75.0%` (15/20) | `80.0%` (16/20) | `+5.0 pp` |
| LQR–Flat Mean RMSE / Max $\theta$ | `0.4736 m` / `40.26°` | `0.4608 m` / `39.68°` | `-0.013 m` / `-0.58°` |
| **SymVal CEM Overall Success (Zero-Shot)** | **`100.0%` (20/20)** | **`100.0%` (20/20)** | **`0.0 pp`** |
| **SymVal CEM Mean RMSE / Max $\theta$** | **`0.4275 m` / `37.63°`** | **`0.4112 m` / `36.70°`** | **`-0.016 m` / `-0.93°`** |

Per-task success on the hardest whip maneuvers matches 1:1 across engines: **`Whip Sprint 4m`** (`25%` LQR → **`100%`** SymVal in both Genesis and Gazebo DART) and **`180° Whip U-Turn`** (`75%` LQR → **`100%`** SymVal in both Genesis and Gazebo DART).

---

## Quickstart

### 1. Environment Setup
```bash
pip install -r requirements.txt
```
*(Requires PyTorch with CUDA, Genesis simulator for GPU evaluation, and MuJoCo for cross-engine tendon tests.)*

### 2. Run Physics & Unit Audit Suite (77 Tests)
```bash
PYTHONPATH=. python -m unittest discover -s tests -v
```

### 3. Reproduce Full 5-Seed SOTA & Ablation Suite
```bash
PYTHONPATH=. python scripts/run_full_5seed_sota.py
```

### 4. Zero-Shot Gazebo Harmonic (Sim 8) & ROS 2 + PX4 Deployment
```bash
# 1) Run zero-shot Gazebo Harmonic (DART 400 Hz) closed-loop benchmark
bash deploy/gazebo/run_gazebo_demo.sh

# 2) Or run standalone 50 Hz SymVal server + ROS 2 Humble / PX4 Offboard node (Pixhawk native Position takeoff/failsafe + geofence/tilt/swing guard)
PYTHONPATH=. python deploy/symval_runtime.py --serve --port 5555 --planner cem
source /opt/ros/humble/setup.bash && python3 deploy/ros2_px4_node.py

# 3) Export split ONNX models (1x History Encoder + KV-Cached Critic) for zero-PyTorch onboard ORT/TensorRT deployment (2.38 ms 4-thread CPU)
PYTHONPATH=. python deploy/export_onnx.py --ckpt runs/f330_full/ckpts/rel_tilt_seed11.pt --cfg configs/airframes/dji_f330_06m.json --out-dir deploy/onnx_models/f330

# 4) Parse real-world mocap/PX4 flight CSV logs directly into paper Table V metrics & Fig. 8 vector plots
PYTHONPATH=. python deploy/parse_flight_log.py path/to/flight_log.csv --out-dir runs/real_flight_parsed
```

### 5. Training & Deploying on Custom Airframes (7 Validated Presets, RflySim / FlyEval Compatible)
We provide **7 validated airframe presets** under [`configs/airframes/`](configs/airframes/README.md)—including canonical **RflySim / FlyEval** models (**DJI F330**, **DJI F450**, **DJI M100**) with full `ModelParam_*` ($c_T, c_M, T_m, C_R, \omega_b, J_{\text{RP}}$) conversion formulas from [**FlyEval**](https://flyeval.com) and Prof. Quan Quan's *Introduction to Multicopter Design and Control* (see [`configs/airframes/README.md`](configs/airframes/README.md)):

| Preset | Platform | $m_q$ | Span | Max Thrust | Payload (Train / OOD) | TWR (Nom/Max) | $L_0$ / $h$ |
|---|---|---:|---:|---:|---|---:|---|
| `micro_5inch_fpv.json` | 5" FPV / QAV250 | `0.65 kg` | `250 mm` | `18.0 N` | `0.08–0.35` / `0.04–0.42 kg` | `2.16 / 1.71` | `0.8 m` / `3.5 cm` |
| `dji_f330_rfly.json` | **DJI F330 (RflySim)** | `0.85 kg` | `330 mm` | `20.8 N` | `0.12–0.46` / `0.06–0.55 kg` | `1.88 / 1.51` | `0.9 m` / `4.0 cm` |
| `research_x500_1kg.json` | 1 kg Research Quad | `1.00 kg` | `400 mm` | `20.0 N` | `0.15–0.55` / `0.08–0.65 kg` | `1.51 / 1.24` | `1.0 m` / `5.0 cm` |
| `dji_f450_rfly.json` | **DJI F450 (RflySim Std)** | `1.40 kg` | `450 mm` | `32.0 N` | `0.20–0.80` / `0.10–0.95 kg` | `1.76 / 1.39` | `1.0 m` / `6.0 cm` |
| `px4_x500_v2_2kg.json` | PX4 X500 v2 / F450 | `2.00 kg` | `500 mm` | `46.0 N` | `0.30–1.20` / `0.15–1.45 kg` | `1.74 / 1.36` | `1.2 m` / `7.0 cm` |
| `dji_m100_rfly.json` | **DJI M100 (FlyEval)** | `2.40 kg` | `650 mm` | `58.0 N` | `0.40–1.50` / `0.20–1.80 kg` | `1.79 / 1.41` | `1.3 m` / `8.0 cm` |
| `heavy_delivery_4kg.json` | 680 mm Delivery | `4.20 kg` | `680 mm` | `104.0 N` | `0.80–2.80` / `0.40–3.30 kg` | `1.77 / 1.41` | `1.8 m` / `10.0 cm` |

Validate any custom airframe JSON (checks schema, hover throttle, OOD TWR, cable stretch, and CARE LQR Hurwitz poles):
```bash
PYTHONPATH=. python scripts/validate_airframe_config.py configs/airframes/*.json
```

### 6. Inspect All Logged Results
All numbers reported in the paper are directly stored in JSON format under `runs/v2_full/`:
- `runs/v2_full/paper_final_results.json` — Clean & 10-task realistic 5-seed benchmarks, Froude scaling, linear probes, runtime.
- `runs/v2_full/full_5seed_sota_benchmark.json` — Unified 5-seed $\mathcal{L}_1$-LQR, $\mathcal{L}_1$-MPPI, Hist-TF Actor, MPPI/Hybrid/CEM, Table IV, $L_H$, $D_4$, and slack/snap statistics.
- `runs/v2_full/flight_envelope_grid.json` — $6 \times 6$ mass–wind flight envelope expansion grid.
- `runs/v2_full/mujoco_sim2sim/` — Zero-shot Genesis-to-MuJoCo inextensible tendon transfer results.
