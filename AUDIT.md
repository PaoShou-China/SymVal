# Independent Code & Data Audit Report (`SymVal`)

This document records the independent pre-revision audit of the `SymVal` codebase (`configs/`, `envs/`, `mbrl/`, `scripts/`, `deploy/`), logged JSON artifacts (`runs/f330_full/`, `iros_slung_paper/f330_data/`), plotting scripts, and `iros_slung_paper/main.tex`.

---

## 1. Summary of Findings & Corrective Actions

| # | Audit Item | Finding (Pre-Revision) | Source Location | Corrective Action in Revision |
|---|---|---|---|---|
| 1 | **10-Task vs. 5-Task Mixing** | Abstract mixed 10-task (`LQR-Flat 58.6%`, `DR-PPO 69.8%`) and 5-task (`L1-LQR 50.0%`, `Hist-TF 80.3%`) gains into one sentence. | `iros_slung_paper/main.tex:79` | Strictly separate 10-task and 5-task denominators in Abstract, Tables, and prose. |
| 2 | **Hardcoded / Synthetic Runtime Numbers** | `plot_all_f330_figures.py` hardcoded `Online RK2` (`23.68 / 24.18 ms`, from older 1.0 kg airframe) and synthesized `Concat-TF (no KV)` via fixed multipliers `[1.65x, 3.10x, 4.15x]`. | `iros_slung_paper/plot_all_f330_figures.py:386-412` | Replace with real synchronized GPU P50/P95/P99 & miss-rate measurements from Experiment A (`runs/revision_exp_a/exp_a_results.json`) and real measured KV-cache vs. Concat-TF latency. |
| 3 | **Airframe Mismatch in Fig. 1 & Gazebo** | Fig. 1 rendered `v2_full` (`1.0 kg, m_p=0.52 kg`), and Gazebo `20/20` check used `1.0 kg` OOD masses `{0.08,0.12,0.60,0.65} kg`, whereas Tables II–V used F330 (`0.85 kg, L_0=0.60 m`). | `fig1_genesis_renders/render_fig1_meta.json`, `runs/v2_full/gazebo_sim_results.json` | Re-render Fig. 1 in Genesis with real hardened F330 trajectory (`0.85 kg, L_0=0.60 m`) and explicitly label airframe for any cross-engine reference. |
| 4 | **Residual DR-PPO Seed & Regime Scope** | DR-PPO used 1 training/eval seed (`seed=11`, `std=0.0`), `L_H=4` history, no future preview `R_t`, and trained only on nominal straight/turn (`8.52M` steps). | `scripts/run_f330_full_paper_suite.py:467-542, 730-764` | Explicitly disclose 1-seed / 4-frame / nominal-regime scope in Table III footnote and Section V-A; never imply 5-seed parity for DR-PPO. |
| 5 | **Hist-TF Actor Parity** | Matches SymVal on `34D` obs, `L_H=32`, `6`-knot `R_t`, `13.43M` dataset, `300` epochs, `D_4`, `5` seeds, and `[-2.5, 2.5]` m/s² clamp; differs in uniform sampling, unnormalized `rp_yaw` MLP readout, and epoch-300 checkpoint (no val early-stop). | `scripts/run_f330_full_paper_suite.py:186-209, 423-464` | Document exact parity and supervision target (minimum-cost branch BC) in Section V-A. |
| 6 | **13.43M Step Budget Accounting** | `6,560 origins × 32 branches × 64 steps = 13,434,880` branch steps (omits ~0.15M source-rollout steps, ~1.1% overhead); 1.58× DR-PPO's `8.52M` steps and uses simulator state reset for counterfactual branching. | `scripts/run_f330_full_paper_suite.py:663-680` | State exact accounting (`13.43M` branch + `0.15M` source steps) and counterfactual simulator-reset requirement transparently. |
| 7 | **Froude Scaling Bug & Negative Result** | Raw SymVal beat Froude-scaled SymVal at **every** non-nominal length (`0.30, 0.45, 0.90, 1.20, 1.50 m`), with Froude collapsing to `44.7%` vs. Raw `84.5%` at `1.50 m`. Root cause: `ObsV2Tracker` divided `drone_vel` by `lam_V` while keeping unscaled `dt=0.02 s`, injecting `-0.37*dv/dt` spurious acceleration residual, plus unscaled motor lag/delay/history rate. | `scripts/run_f330_full_paper_suite.py:1175-1214`, `f330_data/froude_f330.json` | Fix `ObsV2Tracker` scaling bug in Experiment F, re-evaluate, and reframe Froude as a physical-similarity boundary analysis (demoted from core contribution). |
| 8 | **Table V Ablation Hyperparameter Drift** | Pre-revision `Scalar`/`+Decomp` used `lr=6e-4, bs=128`, epoch-300 weights, whereas `+L_diff`/`Full` used `lr=1e-3, bs=64`, cost-weighted losses, and best-val early stopping. | `scripts/run_f330_full_paper_suite.py:378-420` vs. `mbrl/minimal_v2.py:993-1117` | Replaced with **Experiment B (`B0`–`B7`)**: strictly identical `lr=3e-4, bs=128`, optimizer, scheduler, `D_4`, and 300-epoch budget across all 8 loss variants (3 seeds). |
| 9 | **Fig. 5 Sample Size (`N=32`) & Outlier** | Only 32 origins from `seed=11` with one large outlier `(86.27, 72.53)`. | `f330_data/mechanisms_f330.json:58-128` | Expanded to **656 episode-disjoint held-out origins** in Experiment E/F/G theoretical bound audit + **162 paired Genesis origins** in Experiment A. |
| 10 | **Mainstream Sim-to-Real Hardening** | `dji_f330_06m.json` enables asymmetric motor lag `[1.3, 1.8]`, delay jitter `1` step (`20-40 ms`), and velocity LPF `alpha=0.70`, which were not listed in pre-revision Table II. | `configs/airframes/dji_f330_06m.json:23-28`, `envs/slung_load_realistic.py` | List all active hardening parameters explicitly in Table II and align all experiments on the hardened F330 suite. |

---

## 2. Verified Fair-Protocol & Formula Consistency Checks

- **Paired hidden parameters & disturbances**: Verified in `slung_pipeline.py:64-78` and `envs/slung_load_realistic.py:117-159` — deterministic seeding guarantees identical `(m_p, eta, tau_m, tau_down, delay, wind, gust, obs_noise)` across all evaluated controllers on each seed.
- **No early-termination cost cheating**: Verified in `slung_pipeline.py:119, 150-151` and `mbrl/slung_control.py:105-115` — crashed/terminated episodes incur fixed upper-bound `fail_step_floor` for every remaining step up to horizon/episode end plus `w_fail = 80.0`.
- **Formula parity (`main.tex` vs. `mbrl/minimal_v2.py` & `mbrl/seq_value.py`)**:
  - $\widehat{J}_\theta$ decomposition, $c_u(\Delta U)$, $\mathcal{L}_{\text{diff}}$, $D_4$ group action, and 5-state CARE LQR all match code.
  - `Rel-KL-TILT` code additionally z-scores/clamps EMA regret to `[-3, 4]` and enforces `KL(q||u) <= 0.15` on the mixed distribution `q_mix = 0.5*q* + 0.5*u`.
- **Frozen protocol integrity**: `configs/slung_load.json` and `docs/ACCEPTANCE.md` remain untouched.

---

## 3. Final 400 Hz CTBR Retraining & Resolution Audit (2026-12-15)

All simulation environments (`envs/slung_load.py`, `envs/slung_load_realistic.py`) were aligned to a **50 Hz collective-thrust/body-rate (CTBR) setpoint + 400 Hz onboard body-rate inner loop** (`kp_att = [6.5, 6.5, 3.0]`, `±6 rad/s` clamp, verified `0.00e+00` snapshot determinism error), and the complete 8-stage 5-seed suite was re-run in an isolated directory (`~/SymVal_bodyrate`, preserving all legacy logs):

- **Table III (10-task OOD, 5 seeds × 320 eps)**: LQR–Flat `69.2 ± 1.5%`, DR-PPO (full 5 seeds) `69.6 ± 10.2%`, Uniform `97.8 ± 0.5%`, **Ours `97.9 ± 0.8%`**.
- **Table IV (5-task shared, 5 seeds)**: Bandwidth-tuned $\mathcal{L}_1$-LQR (`omega_c = 1.5 rad/s` selected via sweep over `[1.5, 12]`) `56.0%`, Hist-TF `83.2%`, **Ours `97.5%` (MPPI) / `98.1%` (Hybrid) / `98.4%` (CEM)**.
- **Table V (8-objective loss ablation, 5 seeds × 300 ep)**: Scalar `46.9%`, Components `44.7%`, RankNet `60.0%` (`RelMAE = 193.5`), signed relative-cost variants **`89.1–96.1%`**.
- **Zero-retraining cost-weight sensitivity (5 seeds, U-Turn)**: Swing `0.5× → 1× → 2×` maintains **`97.9% / 98.1% / 97.8%`** while monotonically trading RMSE (`0.263 → 0.272 → 0.285 m`) vs. peak swing (`43.0° → 41.6° → 40.8°`); unit `[1,1,1,1]` retains **`94.5%`**.
- **Proposition 1 bound audit (`3,280` held-out pools)**: **`0`** algebraic violations (`2.65%` worse-than-zero, `71.4%` non-zero acceptance, `3.72%` conditional deterioration).
- **Real-only figures & single-airframe consistency**: Replaced synthetic `No-KV` latency multipliers in `Fig. 9(b)` with real synchronized RTX 3090 timings (`B = 1, 16, 64`); removed the legacy `1.0 kg` Gazebo sentence from the `0.85 kg` paper body; removed all method-acronym (`SymVal`) and airframe-brand (`F330`) strings from `main.pdf` (`0` remaining).

