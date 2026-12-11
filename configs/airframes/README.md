# Airframe Configuration Presets & Custom Training Guide (RflySim / FlyEval Compatible)

This directory provides **7 validated quadrotor presets** covering standard academic and industrial platforms—including canonical **RflySim / FlyEval** models (**DJI F330**, **DJI F450**, **DJI M100**) from Prof. Quan Quan's textbook *Introduction to Multicopter Design and Control* (Springer, 2017) and the online propulsion evaluator [**FlyEval**](https://flyeval.com) (Shi, Dai, Zhang & Quan, *IEEE/ASME Trans. Mechatronics*, 2017).

> **Note:** `configs/slung_load.json` is the frozen benchmark protocol for paper reproducibility and should not be modified. For custom airframes, copy the closest preset below and validate it with `python scripts/validate_airframe_config.py`.

---

## 1. Ready-to-Use Airframe Presets (All 7 Validated)

| Preset File | Platform Class | $m_q$ | Span / Arm $d$ | Prop / Battery | Max Thrust (4×) | Train / OOD Payload $m_p$ | TWR (Nom/Max) | $L_0$ / $h$ | $T_m$ (`motorT`) |
|---|---|---:|---|---|---:|---|---:|---|---:|
| [`micro_5inch_fpv.json`](micro_5inch_fpv.json) | 5" FPV / QAV250 | `0.65 kg` | `250 mm` / `0.125 m` | 5" / 4S | `18.0 N` | `0.08–0.35` / `0.04–0.42 kg` | `2.16 / 1.71` | `0.8 m` / `3.5 cm` | `20 ms` |
| [`dji_f330_rfly.json`](dji_f330_rfly.json) | **DJI F330 (RflySim)** | `0.85 kg` | `330 mm` / `0.165 m` | 8045 / 3S | `20.8 N` | `0.12–0.46` / `0.06–0.55 kg` | `1.88 / 1.51` | `0.9 m` / `4.0 cm` | `18 ms` |
| [`research_x500_1kg.json`](research_x500_1kg.json) | 1 kg Research Quad *(Paper)* | `1.00 kg` | `400 mm` / `0.200 m` | 9" / 3S–4S | `20.0 N` | `0.15–0.55` / `0.08–0.65 kg` | `1.51 / 1.24` | `1.0 m` / `5.0 cm` | `30 ms` |
| [`dji_f450_rfly.json`](dji_f450_rfly.json) | **DJI F450 (RflySim Std)** | `1.40 kg` | `450 mm` / `0.225 m` | 9450 / 3S–4S | `32.0 N` | `0.20–0.80` / `0.10–0.95 kg` | `1.76 / 1.39` | `1.0 m` / `6.0 cm` | `20 ms` |
| [`px4_x500_v2_2kg.json`](px4_x500_v2_2kg.json) | PX4 Holybro X500 v2 | `2.00 kg` | `500 mm` / `0.250 m` | 1045 / 4S | `46.0 N` | `0.30–1.20` / `0.15–1.45 kg` | `1.74 / 1.36` | `1.2 m` / `7.0 cm` | `40 ms` |
| [`dji_m100_rfly.json`](dji_m100_rfly.json) | **DJI M100 (FlyEval)** | `2.40 kg` | `650 mm` / `0.325 m` | 1345s / 6S | `58.0 N` | `0.40–1.50` / `0.20–1.80 kg` | `1.79 / 1.41` | `1.3 m` / `8.0 cm` | `38 ms` |
| [`heavy_delivery_4kg.json`](heavy_delivery_4kg.json) | 680 mm Delivery Quad | `4.20 kg` | `680 mm` / `0.340 m` | 1555 / 6S | `104.0 N` | `0.80–2.80` / `0.40–3.30 kg` | `1.77 / 1.41` | `1.8 m` / `10.0 cm` | `55 ms` |

---

## 2. Direct Mapping from FlyEval / RflySim (`ModelParam_*`) to SymVal

If you already have a multicopter modeled in **RflySim** (`Init.m`) or evaluated on [**FlyEval**](https://flyeval.com) (using your exact motor KV, ESC, battery cell count, and propeller specs), map the parameters directly into your SymVal JSON:

| FlyEval / RflySim Symbol & Variable | Physical Meaning | SymVal JSON Key | Conversion Formula |
|---|---|---|---|
| $m$ (`ModelParam_uavMass`) | Airframe + battery mass (kg) | `quad_mass` | Direct copy |
| $d$ (`ModelParam_uavR`) | Arm length from CoM to motor (m) | `airframe.arm_length_m`, `arm_xy_m` | `arm_xy_m` $= d / \sqrt{2}$ (X-quad) |
| $J_b$ (`ModelParam_uavJxx/yy/zz`) | Principal moments of inertia ($\text{kg}\cdot\text{m}^2$) | `airframe.inertia_diag` | `[Jxx, Jyy, Jzz]` |
| $c_T$ (`ModelParam_rotorCT`) | Thrust coeff. ($T_i = c_T \Omega_i^2$, $\text{N}\cdot(\text{rad/s})^{-2}$) | `rfly_model_params.ModelParam_rotorCT` | Used to compute $F_{\max}$ below |
| $c_M$ (`ModelParam_rotorCM`) | Torque coeff. ($M_i = c_M \Omega_i^2$, $\text{N}\cdot\text{m}\cdot(\text{rad/s})^{-2}$) | `airframe.km_over_kf` | `km_over_kf` $= c_M / c_T$ |
| $C_R, \omega_b$ (`ModelParam_motorCr/Wb`) | Throttle-to-speed curve $\Omega_{\text{ss}} = C_R \sigma + \omega_b$ | `airframe.max_motor_thrust_N` | $F_{\max} = c_T (C_R + \omega_b)^2$ |
| $T_m$ (`ModelParam_motorT`) | First-order ESC + rotor lag constant (s) | `airframe.motor_tau_range_s` | `[0.85 * Tm, 1.25 * Tm]` (domain rand.) |
| $J_{\text{RP}}$ (`ModelParam_rotorJm`) | Rotor + motor polar inertia ($\text{kg}\cdot\text{m}^2$) | `rfly_model_params.ModelParam_rotorJm` | Logged for gyroscopic / Gazebo fidelity |
| *(Slung-load specific)* | Under-belly hook offset $h$ & cable $L_0$ | `airframe.hook_offset_m`, `cable_length` | Measure CoM-to-hook $h$ and tether $L_0$ |
| *(Slung-load specific)* | Unilateral cable stiffness & damping | `cable_stiffness`, `cable_damping` | $k_c \approx 1500\,m_{p,\max}$ (stretch $<8\text{ mm}$) |

---

## 3. Do You Need to Retrain? (Practical Decision Rule)

- **NO retraining needed (zero-shot transfer works out-of-the-box):**
  - Only changing **cable length $L$** (e.g., $0.5\text{ m} \to 2.5\text{ m}$): pass `--cable-length <L>` to `deploy/symval_runtime.py` to activate zero-retraining **Froude scaling**.
  - Changing **payload mass** within your trained mass ratio $m_p / m_q \in [0.08, 0.65]$ or wind speed up to `2.5 m/s`.
- **Retraining recommended (~15–20 min on a single RTX 3090):**
  - Switching to an airframe with a **substantially different TWR**, **motor lag $T_m$** (e.g., `55 ms` 15" props vs. `20 ms` 5" props), **tilt/acceleration limits**, or **hook offset ratio $h / L$**.

---

## 4. Quick Workflow for Any Custom Multicopter

```bash
# 1. Obtain (c_T, c_M, T_m, C_R, w_b, F_max) from https://flyeval.com or RflySim Init.m
# 2. Copy the closest preset (e.g., DJI F450 or PX4 X500 v2)
cp configs/airframes/dji_f450_rfly.json configs/airframes/my_custom_quad.json

# 3. Validate schema, hover throttle, OOD TWR, cable stretch, and CARE LQR Hurwitz stability
PYTHONPATH=. python scripts/validate_airframe_config.py configs/airframes/my_custom_quad.json
```

### References
- Quan Quan, *Introduction to Multicopter Design and Control*, Springer, 2017.
- Dongjie Shi, Xunhua Dai, Xiaowei Zhang, and Quan Quan, *"A Practical Performance Evaluation Method for Electric Multicopters,"* IEEE/ASME Transactions on Mechatronics, 22(3):1337–1348, 2017. Online tool: [https://flyeval.com](https://flyeval.com) / [https://rflysim.com](https://rflysim.com).
