# Hardware-First Supplementary Video Storyboard & Production Script

**Paper Title:** *Rollout-Free Predictive Control for Quadrotor Slung-Load Transport via Closed-Loop Cost-Difference Learning*  
**Target Venue:** IEEE/RSJ IROS (Supplementary Video)  
**Target Runtime:** **2:00** (1080p, 60 fps, MP4, ≤ 30 MB)  
**Visual Focus:** **~70% Real-World Indoor Mocap Flights** · **23% Method & Real-to-Sim SysID** · **11% Large-Scale Simulation Highlights**  
**Narration Pace:** ~145–155 words/min (calm, technical English voiceover)

---

## 1. Visual Timeline & Indoor Mocap Filming Layout

```text
VIDEO TIMELINE (2:00 Total  |  ~70% Real-World Hardware  ·  23% Method/SysID  ·  11% Sim)
========================================================================================
0:00      0:20            0:48       1:04      1:18      1:30      1:42      1:55   2:00
|=========|===============|==========|=========|=========|=========|=========|======|
| S1 (20s)|   S2 (28s)    | S3 (16s) | S4 (14s)| S5 (12s)| S6 (12s)| S7 (13s)| S8   |
|  180°   | Method +      | Paired   | Blind   | Fan     | Cable   | Large-  |Outro |
|  Hook   | 3-min SysID   | 180° Rev | Box Swap| Gust    | Transfer| Scale   |      |
|  [HW]   | [Method+HW]   | [HW]     | [HW]    | [HW]    | [HW]    | [Sim]   |      |
========================================================================================


INDOOR MOCAP FILMING FLOORPLAN (2 Cameras · Half-Day Shoot)
========================================================================================
+-------------------------------------------------------+   RECORDING CHECKLIST
|  Indoor Mocap Volume (400 Hz CTBR + 50 Hz ONNX)       |   ----------------------------
|                                                       |   [x] Bright orange/yellow tape
|                  +-------------------+                |       wrapped on payload
|                  |  Industrial Fan   |                |   [x] High-contrast floor tape
|                  |  (+ Red Ribbon)   |                |       along flight corridor
|                  +---------+---------+                |   [x] Synced ROS 2 bag (N=3)
|                            | airflow                  |       for live telemetry plot
|                            v                          |   [x] Uncut clip for blind
|    (Start) ==================================> (180°) |       heavy & bulky-box swap
|    Hover       Floor Reference Tape         Turnaround|   [x] 0.35x slow-mo at peak
|                                                       |       post-braking return swing
|   +-----------------------+  +--------------------+   |   [x] Double-blind cut: no
|   | Cam 1: Locked Tripod  |  | Cam 2: Handheld    |   |       names or repo IDs
|   | (4K 60fps, fixed)     |  | (4x 5s close-ups)  |   |
|   +-----------------------+  +--------------------+   |
+-------------------------------------------------------+
========================================================================================
```

| Time | Scene | Footage Type | Core Message |
|---|---|---|---|
| **0:00–0:20** | **Scene 1: Real-Flight Opening Hook** | Real Hardware (20s) | Side-by-side 180° braking reversal under unknown heavy payload (LQR–Flat vs. Ours, 0.35× slow-mo swing damping) |
| **0:20–0:48** | **Scene 2: Method & 3-Min SysID** | Animated Diagram + SysID Clip (28s) | Why cost-difference learning eliminates online rollouts; 1× KV-cache reuse (2.40 ms CPU ONNX); 3-min empty-quad SysID → Genesis |
| **0:48–1:04** | **Scene 3: Exp. 1 — Paired 180° Reversal** | Real Hardware (16s) | LQR–Flat vs. L1-LQR vs. Ours + live mocap overlay (`|e_p(t)|`, `θ(t)`) + stroboscopic composite freeze-frame |
| **1:04–1:18** | **Scene 4: Exp. 2 — Blind Heavy & Bulky-Box Swap** | Real Hardware (14s) | Uncut hand-swap from light → heavy → bulky high-drag box with zero retuning |
| **1:18–1:30** | **Scene 5: Exp. 3 — Lateral Fan-Gust Rejection** | Real Hardware (12s) | Industrial fan with red airflow ribbon; tight payload hold without residual swing oscillations |
| **1:30–1:42** | **Scene 6: Exp. 4 — Zero-Shot Cable Transfer** | Real Hardware (12s) | Cable-length swap (`L ≠ L_0`) with zero retraining |
| **1:42–1:55** | **Scene 7: Large-Scale Simulation Validation** | Genesis Sim + Key Metrics (13s) | 5-seed 10-task OOD (98.9% vs. 69.3%), 6×6 mass–wind grid, 20× bulky drag, and difference-loss ablation (42% → 97%) |
| **1:55–2:00** | **Scene 8: Clean Academic Outro** | Title Card (5s) | Paper title + core takeaway badges (double-blind safe) |

---

## 2. Scene-by-Scene Storyboard & Spoken Script

### Scene 1 — Real-Flight Opening Hook (`0:00–0:20`)

```text
+-----------------------------------+-----------------------------------+
|  LQR-Flat (Baseline)              |  Ours (Rollout-Free, 50 Hz ONNX)  |
|                                   |                                   |
|        [Quadrotor]                |            [Quadrotor]            |
|           /                       |                |                  |
|          /   180° braking         |                |  anticipatory    |
|         /    return swing         |                |  damping         |
|        O  <-- large overshoot     |                O  <-- settles fast|
|                                   |                                   |
|  [0.35x Slow-Mo @ Peak Swing]     |  [0.35x Slow-Mo @ Peak Swing]     |
|  Large pendulum excursion         |  Tight swing suppression          |
+-----------------------------------+-----------------------------------+
```

- **Camera & Visual Direction:**
  - `0:00–0:03`: Clean white title card fades in (paper title only; no author names for double-blind submission).
  - `0:03–0:20`: Immediate **left/right split-screen** from **Cam 1 (locked tripod)** showing the same X-quadrotor carrying an unknown heavy payload through an aggressive 180° reversal:
    - **Left (Slate Gray label):** `LQR–Flat (Baseline)` — payload whips past the turnaround marker and oscillates.
    - **Right (Deep Navy label):** `Ours (Rollout-Free, 50 Hz ONNX)` — vehicle pitches preemptively to cancel the return swing and settles cleanly.
  - At peak post-braking swing, trigger a **0.35× slow-motion freeze/callout** displaying the measured cable angles side by side.
- **On-Screen Lower-Third:** `Zero-Shot Rollout-Free Predictive Control under Unknown Payloads`
- **Voiceover (46 words · ~18s):**
  > *"When a quadrotor brakes abruptly to reverse direction, its suspended payload continues forward under its own inertia. Without knowing the payload mass or aerodynamic drag—and without simulating dynamics online—our controller anticipates and damps the return swing in real time."*

---

### Scene 2 — Core Idea, Architecture & Real-to-Sim-to-Real Pipeline (`0:20–0:48`)

```text
[ONLINE 50 Hz LOOP — 2.40 ms CPU Split-ONNX | ZERO ONLINE ROLLOUTS]
========================================================================================
  32-Step History H_t ---> +---------------------+
                           | 1x History Encoder  |--- shared (K, V) cache ---+
                           +---------------------+                           |
                                                                             v
  Baseline LQR-Flat -----> a_fb(x_t)                      +---------------------------+
                                  |                       |  Sequence Value Critic    |
  66 Residual Splines ------------+---------------------> |  Scores 32 + 32 + 2 cands |
  (2-Stage MPPI/CEM)                                      |  + Zero-Residual Fallback |
                                                          +-------------+-------------+
                                                                        |
                                                                        v
                                            a_des,t = a_fb(x_t) + R_psi * Delta_a_sel
                                                    ---> 400 Hz Pixhawk CTBR Loop

[OFFLINE SUPERVISION & REAL-TO-SIM-TO-REAL CALIBRATION]
========================================================================================
  3-min Empty-Quad    Identify thrust,    Genesis Matched Branches     Decomposed Cost
  Mocap Flight    --> drag & rate lag --> (1 Snapshot -> 32 Rollouts)  + All-Pairs L_diff
                                                                            |
                                          Export Frozen Split-ONNX <--------+
```

- **Camera & Visual Direction:**
  - `0:20–0:30`: Highlight the bottleneck of rollout-based MPC (`>134 ms` per step at 50 Hz; mis-ranked candidates under mass/drag mismatch) and reveal the core insight: **sampling-based selection depends only on cost differences among candidates sharing the same history**.
  - `0:30–0:40`: Animate **Fig. 2(b) → Fig. 2(a)**:
    1. Offline: 1 Genesis snapshot fans out into `M = 32` matched closed-loop branches supervised by decomposed physical costs and signed all-pairs difference loss (`L_diff`).
    2. Online: `1×` history encoding into a shared `(K, V)` cache scores `66` residual acceleration sequences in two stages plus a zero-residual fallback (`2.40 ms` on 4-thread CPU split-ONNX).
  - `0:40–0:48`: **4× sped-up real-world clip** of the 3-minute empty-quadrotor calibration flight feeding identified thrust scale, rotor drag, and rate lag into Genesis, then exporting the frozen ONNX model directly to the 50 Hz ROS 2 CTBR node.
- **On-Screen Lower-Third:** `3-Min Empty-Quad SysID → Genesis Branch Supervision → 2.40 ms CPU ONNX (50 Hz)`
- **Voiceover (68 words · ~27s):**
  > *"Because sampling-based selection depends only on cost differences among candidates sharing the same history, we train a sequence critic on matched closed-loop simulator branches using signed cost-difference supervision. Online, it encodes motion history once into a shared key–value cache to score sixty-six residual sequences in 2.4 milliseconds on CPU. A three-minute empty-quadrotor flight calibrates thrust, drag, and rate lag for Genesis, enabling zero-shot deployment."*

---

### Scene 3 — Real-World Exp. 1: Paired 180° Aggressive Reversal (`0:48–1:04`)

```text
+-----------------------+-----------------------+-----------------------+
|  LQR-Flat (Baseline)  |   L1-LQR (Adaptive)   |  Ours (Rollout-Free)  |
|   [Cam 1 Fixed Shot]  |   [Cam 1 Fixed Shot]  |   [Cam 1 Fixed Shot]  |
|   Large overshoot     |   Residual swing      |   Fastest settling    |
+-----------------------+-----------------------+-----------------------+
| Live Mocap Telemetry Overlay: |e_p(t)| (m) & Cable Angle theta(t) (°) |
|   --- LQR-Flat   -.- L1-LQR   ___ Ours   ... 5° settling threshold    |
+-----------------------------------------------------------------------+
```

- **Camera & Visual Direction:**
  - `0:48–1:02`: **Three-way horizontal split-screen** from **Cam 1 (locked tripod)**: `LQR–Flat` vs. `L1-LQR` vs. `Ours` executing the exact same 180° reversal trajectory along the floor reference tape.
  - Overlay a synchronized **live mocap telemetry strip** at the bottom showing payload error `|e_p(t)|` and cable angle `θ(t)` with the `5°` settling band.
  - `1:02–1:04`: Freeze-frame transition into the **stroboscopic composite overlay** (same asset as Paper Fig. 8b) highlighting reduced post-braking overshoot and faster settling.
- **On-Screen Lower-Third:** `Experiment 1: Paired 180° Aggressive Reversal (50 Hz CTBR, Zero Retuning)`
- **Voiceover (34 words · ~14s):**
  > *"On paired 180-degree reversals, LQR–Flat suffers large post-braking overshoot and slow settling, while L1-LQR exhibits residual swing oscillations. Our controller damps the return swing immediately and settles fastest."*

---

### Scene 4 — Real-World Exp. 2: Blind Heavy & Bulky-Box Payload Swap (`1:04–1:18`)

- **Camera & Visual Direction:**
  - `1:04–1:08`: **Uncut handheld close-up (Cam 2)** of an operator detaching a light payload and clipping on a heavy mass and then a **bulky high-drag cardboard box**, while briefly panning to the ground-station terminal showing `Same frozen ONNX model · Zero parameter changes`.
  - `1:08–1:18`: Cut smoothly to **Cam 1 (wide tripod)** showing immediate takeoff and a clean 180° reversal under both the unknown heavy load and the bulky box.
- **On-Screen Lower-Third:** `Experiment 2: Blind Heavy & Bulky High-Drag Payload Swap (Zero Retuning)`
- **Voiceover (32 words · ~13s):**
  > *"Without changing any gains or informing the controller, we swap between light, heavy, and bulky high-drag payloads. Using recent motion history alone, the critic adapts implicitly and maintains tight tracking."*

---

### Scene 5 — Real-World Exp. 3: Lateral Industrial Fan-Gust Rejection (`1:18–1:30`)

```text
[1:18-1:21 Cam 2 Close-Up]                 [1:21-1:30 Cam 1 Split-Screen]
+------------------------+     +---------------------------+---------------------------+
|  Industrial Fan (HIGH) |     |  LQR-Flat (Baseline)      |  Ours (Rollout-Free)      |
|  [===] ~~~~~> (ribbon) | --> |  Fan --->  [Quad]         |  Fan ---> [Quad] (leans)  |
|  Visible airflow proof |     |               \  drifts   |             |    holds    |
|                        |     |                O downwind |             O    target   |
+------------------------+     +---------------------------+---------------------------+
                               | Overlay: Peak lateral excursion |y_p| (-53% in sim)   |
                               +-------------------------------------------------------+
```

- **Camera & Visual Direction:**
  - `1:18–1:21`: **Cam 2 close-up** of the industrial floor fan switching to high speed with a **bright red ribbon** streaming horizontally from the grille (instant visual proof of airflow).
  - `1:21–1:30`: **Side-by-side split-screen (Cam 1)** comparing `LQR–Flat` (drifts downwind with sustained pendulum sway) vs. `Ours` (leans preemptively into the gust, holds tight payload position). Overlay peak lateral excursion `|y_p|` callout.
- **On-Screen Lower-Third:** `Experiment 3: Sudden Lateral Fan-Gust Rejection`
- **Voiceover (26 words · ~11s):**
  > *"Under sudden lateral fan gusts, our controller leans preemptively into the disturbance, sharply reducing peak payload excursion without inducing swing oscillations."*

---

### Scene 6 — Real-World Exp. 4: Zero-Shot Cable-Length Transfer (`1:30–1:42`)

```text
[1:30-1:33 Cam 2 Close-Up]                 [1:33-1:42 Cam 1 Wide Shot]
+------------------------+     +-------------------------------------------------------+
|  Swap Cable Length     |     |  Ours (Zero Retraining, L != L_0)                     |
|  L_0 (0.60m) -> L_new  | --> |  [Quad]  =========>  180° Turnaround  =========> Stop |
|  No model retraining   |     |    |  (shorter/longer pendulum period T_p)            |
|                        |     |    O  clean swing damping & terminal settle           |
+------------------------+     +-------------------------------------------------------+
```

- **Camera & Visual Direction:**
  - `1:30–1:33`: **Cam 2 close-up** swapping the nominal cable `L_0` for a shorter/longer low-stretch cable (`Zero Retraining`).
  - `1:33–1:42`: **Cam 1 wide shot** showing crisp 180° reversal and terminal settling at the unseen cable length.
- **On-Screen Lower-Third:** `Experiment 4: Zero-Shot Cable-Length Transfer (L ≠ L_0, Zero Retraining)`
- **Voiceover (19 words · ~9s):**
  > *"Finally, changing the cable length without retraining preserves stable agile reversals across different pendulum frequencies."*

---

### Scene 7 — Large-Scale Simulation Validation & Key Ablations (`1:42–1:55`)

```text
+-----------------------------------+-----------------------------------+
|  Genesis 2x2 Extreme Flight Grid  |  Key Quantitative Highlights      |
|  +---------------+---------------+ |                                   |
|  | 3D Climb Whip |  135° Hairpin | |  [1] 98.9%  10-Task OOD Success   |
|  |               |               | |             (vs. 69.3% LQR-Flat)  |
|  +---------------+---------------+ |                                   |
|  | 3.0 m/s Gust  | 20x OOD Drag  | |  [2] 42% -> 97%  L_diff Ablation  |
|  |               |               | |                                   |
|  +---------------+---------------+ |  [3] 2.40 ms  4-Thread CPU ONNX   |
+-----------------------------------+-----------------------------------+
```

- **Camera & Visual Direction:**
  - `1:42–1:55`: Fast 2×2 grid of Genesis extreme-regime flights (`3D Climb Whip`, `135° Hairpin`, `3.0 m/s Gust`, `20× OOD Bulky Drag`) on the left, while three crisp academic metric cards animate cleanly on the right:
    1. **`98.9%`** — 10-task 5-seed OOD success (vs. `69.3%` LQR–Flat, `70.6%` DR-PPO)
    2. **`42% → 97%`** — Signed relative-cost supervision gain on 180° U-Turn
    3. **`2.40 ms`** — 4-thread CPU split-ONNX latency (`50 Hz` budget: `20 ms`)
- **On-Screen Lower-Third:** `Large-Scale Genesis Evaluation (5 Seeds · 10 OOD Maneuvers · 20× OOD Drag)`
- **Voiceover (27 words · ~12s):**
  > *"Large-scale multi-seed evaluations in Genesis further confirm 98.9 percent out-of-distribution success across ten maneuvers, with ablations isolating signed relative-cost supervision as the primary driver."*

---

### Scene 8 — Clean Academic Outro (`1:55–2:00`)

- **Camera & Visual Direction:**
  - Pure white academic closing card with deep-navy typography:
    - Paper Title: *Rollout-Free Predictive Control for Quadrotor Slung-Load Transport via Closed-Loop Cost-Difference Learning*
    - Summary Strip: `Rollout-Free · 50 Hz · 2.40 ms CPU ONNX · Zero-Shot Sim-to-Real`
    - **Double-Blind Version (PaperPlaza):** `Thank you for watching.` *(omit author names, lab logos, and personal GitHub URLs)*
    - **Camera-Ready / Public Version:** Add author list, project webpage QR code, and open-source repository link.

---

## 3. Minimal Half-Day Indoor Mocap Filming Shot List

Only **two cameras** are needed to capture both the supplementary video and Paper **Fig. 8** in one afternoon:

1. **Cam 1 — Locked Tripod (4K 60 fps, fixed side elevation):**
   - Never move the tripod between controllers (`LQR–Flat`, `L1-LQR`, `Ours`).
   - Enables pixel-aligned split-screen comparisons and direct frame-stacking for Paper **Fig. 8(b)** stroboscopic composites.
2. **Cam 2 — Handheld Smartphone (4K 60 fps):**
   - Capture just **four 5-second close-ups**:
     1. Quadrotor + cable hook + payload on the arena floor (Paper **Fig. 8a**).
     2. Uncut hand-swap from light → heavy → bulky cardboard box (Scene 4).
     3. Industrial fan grille with red airflow ribbon streaming (Scene 5).
     4. Cable swap showing length difference (Scene 6).
3. **High-Impact Visual Details (5-minute prep):**
   - Wrap the payload in **fluorescent orange or yellow tape** so cable swing is unmistakable even in wide shots.
   - Lay **high-contrast yellow/white floor tape** marking the reference path and 180° turnaround point.
   - Record one synchronized **ROS 2 bag** per trial (`N = 3` trials per protocol) to render transparent-background live mocap telemetry curves (`|e_p(t)|`, `θ(t)`) at 60 fps.

---

## 4. Audio, Styling & Submission Specs

- **Voiceover:** Clean neural TTS (e.g., Edge-TTS `en-US-AndrewNeural` or ElevenLabs at `1.0×` speed) or human read-through; total word count is **252 words** (~1:45 spoken, leaving natural 1–2 s visual breathing pauses between scenes).
- **Sound Design:** Subtle ambient propeller audio at `-18 dB` during real flights (adds authenticity); optional soft minimalist background track at `-26 dB` (or voiceover-only, which robotics reviewers often prefer).
- **Color Palette (matches paper figures):**
  - **Ours:** Deep Navy (`#1d3557`)
  - **LQR–Flat:** Cool Slate Gray (`#64748b`)
  - **L1-LQR:** Terracotta (`#c85a32`)
- **Double-Blind Check (before PaperPlaza upload):**
  - [ ] No author names, university logos, or identifiable lab banners in any frame.
  - [ ] No personal GitHub usernames or URLs on title/outro slides.
  - [ ] File size ≤ 30 MB (`H.264 / MP4`, `1920×1080`, `60 fps`, AAC audio `128 kbps`).
