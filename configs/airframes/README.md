# Airframe Configuration Presets & Custom Training Guide

This directory provides **4 ready-to-use quadrotor presets** covering the most common aerial slung-load platforms (from 5-inch FPV research quads to 4 kg industrial delivery drones), plus a practical parameter guide for training **SymVal** on your own airframe.

> **Note:** `configs/slung_load.json` is the frozen benchmark protocol for paper reproducibility and should not be modified. For custom platforms, copy the closest preset from `configs/airframes/` and validate it with `python scripts/validate_airframe_config.py`.

---

## 1. Ready-to-Use Airframe Presets

| Preset File | Platform Class | Airframe Mass $m_q$ | Wheelbase | Max Thrust (4×) | Nominal / Train / OOD Payload $m_p$ | TWR @ Max OOD | Hook $h$ / Cable $L_0$ | Motor Lag $\tau_m$ | Accel Box $[a_{xy}, a_z^+]$ |
|---|---|---:|---:|---:|---|---:|---|---:|---|
| [`micro_5inch_fpv.json`](micro_5inch_fpv.json) | 5" FPV / QAV250 | `0.65 kg` | `250 mm` | `18.0 N` (`4×4.5`) | `0.20` / `[0.08, 0.35]` / `[0.04, 0.42] kg` | `1.72` | `3.5 cm` / `0.80 m` | `15–25 ms` | `±6.0, +7.0 m/s²` |
| [`research_x500_1kg.json`](research_x500_1kg.json) | 1 kg Research X-Quad *(Paper)* | `1.00 kg` | `400 mm` | `20.0 N` (`4×5.0`) | `0.35` / `[0.15, 0.55]` / `[0.08, 0.65] kg` | `1.24` | `5.0 cm` / `1.00 m` | `25–35 ms` | `±5.0, +6.0 m/s²` |
| [`px4_x500_v2_2kg.json`](px4_x500_v2_2kg.json) | PX4 Holybro X500 v2 / F450 | `2.00 kg` | `500 mm` | `46.0 N` (`4×11.5`) | `0.70` / `[0.30, 1.20]` / `[0.15, 1.45] kg` | `1.36` | `7.0 cm` / `1.20 m` | `32–48 ms` | `±4.5, +5.5 m/s²` |
| [`heavy_delivery_4kg.json`](heavy_delivery_4kg.json) | 680 mm Industrial Delivery | `4.20 kg` | `680 mm` | `104.0 N` (`4×26.0`) | `1.80` / `[0.80, 2.80]` / `[0.40, 3.30] kg` | `1.41` | `10.0 cm` / `1.80 m` | `45–65 ms` | `±3.8, +4.5 m/s²` |

---

## 2. Do You Need to Retrain? (Practical Decision Rule)

- **NO retraining needed (zero-shot transfer works out-of-the-box):**
  - You only change **cable length $L$** (e.g., $0.5\text{ m} \to 2.5\text{ m}$): pass `--cable-length <L>` to `deploy/symval_runtime.py` to activate exact **Froude nondimensional scaling**.
  - You only change **payload mass** within your trained mass ratio $m_p / m_q \in [0.08, 0.65]$ or wind speed up to `2.5 m/s`.
- **Retraining recommended (~15–20 min on a single RTX 3090):**
  - Your airframe has a **substantially different thrust-to-weight ratio (TWR)**, **motor time constant $\tau_m$** (e.g., large slow propellers `50–70 ms` vs. small 5" props `20 ms`), **max tilt / acceleration limits**, or **hook offset ratio $h / L$**.

---

## 3. Custom-Airframe Parameter Reference Table

| JSON Key | Physical Meaning | How to Measure / Estimate on Real Hardware | Practical Rule of Thumb |
|---|---|---|---|
| `quad_mass` | Dry airframe + battery mass $m_q$ (kg) | Weigh complete drone with battery, without payload | Exact to `±10 g` |
| `nominal_payload_mass` | Center payload mass $m_{p0}$ used by LQR–Flat chassis | Midpoint of your expected operating payload range | $\approx 0.35\,m_q$ |
| `cable_length` | Training nominal cable length $L_0$ (m) | Measure hook-to-payload-CoM length under tension | `0.8–2.0 m` (other $L$ handled by Froude) |
| `cable_stiffness`, `cable_damping` | Unilateral Kelvin–Voigt cable model ($k_c, c_c$) | Set so static stretch $m_{p,\max} g / k_c \le 0.008\text{ m}$ | $k_c \approx 1500\,m_{p,\max}$, $c_c \approx 0.02\,k_c$ |
| `airframe.wheelbase_m`, `arm_xy_m` | Motor-to-motor diagonal $D$ and X-frame lever arm | Measure diagonal motor shaft distance $D$ | `arm_xy_m` $= D / (2\sqrt{2})$ |
| `airframe.inertia_diag` | Diagonal inertia $[I_{xx}, I_{yy}, I_{zz}]$ ($\text{kg}\cdot\text{m}^2$) | CAD / bifilar pendulum test | $I_{xx}\approx I_{yy}\approx 0.12\,m_q (D/2)^2$, $I_{zz}\approx 1.75\,I_{xx}$ |
| `airframe.hook_offset_m` | Vertical distance from quad CoM to tether hook $h$ (m) | Measure underside mounting bracket below CoM | `0.03–0.12 m` |
| `airframe.max_motor_thrust_N` | Max static thrust per single motor (N) | Thrust stand or motor datasheet at nominal battery V | Ensure $4 F_{\max} / ((m_q + m_{p,\max}) g) \ge 1.35$ |
| `airframe.motor_tau_range_s` | First-order ESC + rotor lag $\tau_m$ (s) | Step-throttle thrust stand response (63% rise time) | 5" prop `0.02 s`; 10" prop `0.04 s`; 15"+ `0.06 s` |
| `airframe.action_delay_steps` | End-to-end comms + FC pipeline delay ($\times 20\text{ ms}$) | Timestamp loopback from companion PC to PX4 | Usually `1` (`20 ms`) for UART/ROS 2 Offboard |
| `mass_splits.train_ranges` | Disjoint payload training intervals (kg) | Cover `15%–55%` of $m_q$ with small gaps for validation | Leave `ood_light` & `ood_heavy` outside train range |
| `action.low`, `action.high` | Residual + total acceleration box (m/s²) | Match safe max tilt $\theta_{\max}$: $a_{xy,\max} \approx g \tan\theta_{\max} \cdot 0.6$ | Smaller for heavy drones (`±3.8`), larger for 5" (`±6.0`) |
| `mppi.noise_std`, `noise_clip` | Stage-1 residual exploration scale (m/s²) | Scale proportionally with `action.high` | `noise_std` $\approx 0.22\text{–}0.25 \times a_{xy,\max}$ |
| `mppi.corr_tau_s` | Temporal correlation time of spline knots (s) | Scale with pendulum period $\sqrt{L_0 / g}$ | $\approx 0.25 \sqrt{L_0}$ |

---

## 4. Workflow: Adapting SymVal to Your Own Quadrotor

```bash
# 1. Copy the closest preset
cp configs/airframes/px4_x500_v2_2kg.json configs/airframes/my_custom_quad.json

# 2. Edit your physical measurements, then run the automated sanity & LQR Hurwitz check
PYTHONPATH=. python scripts/validate_airframe_config.py configs/airframes/my_custom_quad.json

# 3. Deploy directly (zero-shot Froude) or pass the config to your training/Gazebo pipeline
PYTHONPATH=. python deploy/symval_runtime.py --serve --port 5555 --planner cem \
    --ckpt runs/v2_full/realistic/rel_tilt_seed11.pt --cable-length 1.2
```
