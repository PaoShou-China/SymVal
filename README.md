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
├── configs/                        # Frozen physics & benchmark protocol (slung_load.json)
├── docs/                           # Acceptance criteria, experiment logs, and audit notes
├── envs/                           # Genesis GPU realistic slung-load env & MuJoCo RK4 tendon env
├── mbrl/                           # Cross-Attn Sequence Critic, LQR-Flatness chassis, MPPI/CEM, D4 & Froude
├── scripts/
│   └── run_full_5seed_sota.py      # Full 5-seed x 300-epoch SOTA & ablation benchmark suite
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

### 4. Inspect All Logged Results
All numbers reported in the paper are directly stored in JSON format under `runs/v2_full/`:
- `runs/v2_full/paper_final_results.json` — Clean & 10-task realistic 5-seed benchmarks, Froude scaling, linear probes, runtime.
- `runs/v2_full/full_5seed_sota_benchmark.json` — Unified 5-seed $\mathcal{L}_1$-LQR, $\mathcal{L}_1$-MPPI, Hist-TF Actor, MPPI/Hybrid/CEM, Table IV, $L_H$, $D_4$, and slack/snap statistics.
- `runs/v2_full/flight_envelope_grid.json` — $6 \times 6$ mass–wind flight envelope expansion grid.
- `runs/v2_full/mujoco_sim2sim/` — Zero-shot Genesis-to-MuJoCo inextensible tendon transfer results.
