"""Randomized 8-Regime Slung-Load Training & Evaluation Scenario Generator (R1-R8).

Provides physically bounded per-wave trajectory randomization and per-env initial-state
randomization (position, velocity, and swing angle/rate) strictly within train mass splits,
without modifying the frozen configs/slung_load.json protocol.
"""

from __future__ import annotations

import copy
import math
import random
from typing import Tuple

import torch

ALL_REGIMES = (
    "R1_nom_straight",
    "R2_curved_turn",
    "R3_whip_sprint",
    "R4_whip_uturn",
    "R5_large_swing",
    "R6_climb_whip_3d",
    "R7_dive_whip_3d",
    "R8_hairpin_conical",
)


def _relax_whip_acceptance(c: dict) -> None:
    """Allow controlled transient slack-and-catch during dynamic whip regimes while keeping
    tilt, angular-rate, altitude, and settling thresholds identical to frozen protocol."""
    c["acceptance"]["corridor_xy_margin_m"] = 3.2
    c["acceptance"]["severe_slack_single_steps"] = 35
    c["acceptance"]["severe_slack_total_steps"] = 70
    c["acceptance"]["severe_slack_max_events"] = 10


def make_randomized_regime_cfg(base_cfg: dict, regime: str, rng: random.Random) -> Tuple[dict, str]:
    """Generate a randomized training scenario config for one of R1-R8."""
    c = copy.deepcopy(base_cfg)
    c["cable_damping"] = 12.0
    phi = rng.uniform(0.0, 2.0 * math.pi)
    cx, sy = math.cos(phi), math.sin(phi)
    z0 = rng.uniform(0.85, 1.80)

    if regime == "R1_nom_straight":
        d = rng.uniform(2.0, 5.5)
        dur = rng.uniform(2.2, 3.8)
        c["tasks"]["straight"]["start_payload"] = [0.0, 0.0, z0]
        c["tasks"]["straight"]["goal_payload"] = [d * cx, d * sy, z0]
        c["tasks"]["straight"]["move_duration_s"] = dur
        c["tasks"]["straight"]["episode_steps"] = int(min(max(round((dur + 4.0) / 0.02), 320), 420))
        return c, "straight"

    if regime == "R2_curved_turn":
        d1 = rng.uniform(1.8, 3.8)
        d2 = rng.uniform(1.8, 3.8)
        turn_ang = rng.choice([-1.0, 1.0]) * math.radians(rng.uniform(60.0, 135.0))
        phi2 = phi + turn_ang
        dur = rng.uniform(2.8, 4.6)
        c["tasks"]["turn"]["start_payload"] = [0.0, 0.0, z0]
        c["tasks"]["turn"]["corner_payload"] = [d1 * cx, d1 * sy, z0]
        c["tasks"]["turn"]["goal_payload"] = [d1 * cx + d2 * math.cos(phi2), d1 * sy + d2 * math.sin(phi2), z0]
        c["tasks"]["turn"]["move_duration_s"] = dur
        c["tasks"]["turn"]["episode_steps"] = int(min(max(round((dur + 4.2) / 0.02), 360), 450))
        return c, "turn"

    if regime == "R3_whip_sprint":
        d = rng.uniform(3.5, 5.5)
        dur = rng.uniform(1.35, 1.95)
        c["tasks"]["straight"]["start_payload"] = [0.0, 0.0, z0]
        c["tasks"]["straight"]["goal_payload"] = [d * cx, d * sy, z0]
        c["tasks"]["straight"]["move_duration_s"] = dur
        c["tasks"]["straight"]["episode_steps"] = 300
        _relax_whip_acceptance(c)
        return c, "straight"

    if regime == "R4_whip_uturn":
        d = rng.uniform(2.2, 3.8)
        lat = rng.uniform(-1.0, 1.0)
        dur = rng.uniform(2.0, 2.8)
        c["tasks"]["turn"]["start_payload"] = [0.0, 0.0, z0]
        c["tasks"]["turn"]["corner_payload"] = [d * cx, d * sy, z0]
        c["tasks"]["turn"]["goal_payload"] = [-lat * sy, lat * cx, z0]
        c["tasks"]["turn"]["move_duration_s"] = dur
        c["tasks"]["turn"]["episode_steps"] = 320
        _relax_whip_acceptance(c)
        return c, "turn"

    if regime == "R5_large_swing":
        shift = rng.uniform(0.0, 1.5)
        c["tasks"]["straight"]["start_payload"] = [0.0, 0.0, z0]
        c["tasks"]["straight"]["goal_payload"] = [shift * cx, shift * sy, z0]
        c["tasks"]["straight"]["move_duration_s"] = rng.uniform(0.4, 1.0)
        c["tasks"]["straight"]["episode_steps"] = 260
        _relax_whip_acceptance(c)
        return c, "straight"

    if regime == "R6_climb_whip_3d":
        d = rng.uniform(2.8, 4.8)
        dz = rng.uniform(0.7, 1.8)
        z_start = rng.uniform(0.85, 1.30)
        dur = rng.uniform(1.6, 2.3)
        c["tasks"]["straight"]["start_payload"] = [0.0, 0.0, z_start]
        c["tasks"]["straight"]["goal_payload"] = [d * cx, d * sy, min(z_start + dz, 3.10)]
        c["tasks"]["straight"]["move_duration_s"] = dur
        c["tasks"]["straight"]["episode_steps"] = 320
        _relax_whip_acceptance(c)
        return c, "straight"

    if regime == "R7_dive_whip_3d":
        d = rng.uniform(2.8, 4.8)
        z_start = rng.uniform(1.70, 2.40)
        dz = rng.uniform(0.50, 1.30)
        dur = rng.uniform(1.45, 2.00)
        c["tasks"]["straight"]["start_payload"] = [0.0, 0.0, z_start]
        c["tasks"]["straight"]["goal_payload"] = [d * cx, d * sy, max(z_start - dz, 0.85)]
        c["tasks"]["straight"]["move_duration_s"] = dur
        c["tasks"]["straight"]["episode_steps"] = 300
        _relax_whip_acceptance(c)
        return c, "straight"

    if regime == "R8_hairpin_conical":
        d1 = rng.uniform(2.4, 4.0)
        d2 = rng.uniform(2.2, 4.0)
        turn_ang = rng.choice([-1.0, 1.0]) * math.radians(rng.uniform(110.0, 165.0))
        phi2 = phi + turn_ang
        dur = rng.uniform(2.1, 2.9)
        c["tasks"]["turn"]["start_payload"] = [0.0, 0.0, z0]
        c["tasks"]["turn"]["corner_payload"] = [d1 * cx, d1 * sy, z0]
        c["tasks"]["turn"]["goal_payload"] = [d1 * cx + d2 * math.cos(phi2), d1 * sy + d2 * math.sin(phi2), z0]
        c["tasks"]["turn"]["move_duration_s"] = dur
        c["tasks"]["turn"]["episode_steps"] = 340
        _relax_whip_acceptance(c)
        return c, "turn"

    raise ValueError(f"Unknown regime: {regime}")


def make_canonical_eval_cfg(base_cfg: dict, regime: str) -> Tuple[dict, str]:
    """Deterministic canonical benchmark configs for reproducible cross-method OOD evaluation."""
    c = copy.deepcopy(base_cfg)
    c["cable_damping"] = 12.0
    if regime == "straight_ood":
        return c, "straight"
    if regime == "turn_ood":
        return c, "turn"
    if regime == "reverse_negX_3.5m":
        c["tasks"]["straight"]["goal_payload"] = [-3.5, 0.0, 1.0]
        return c, "straight"
    if regime == "lateral_posY_3.5m":
        c["tasks"]["straight"]["goal_payload"] = [0.0, 3.5, 1.0]
        return c, "straight"
    if regime == "diag_4.95m":
        c["tasks"]["straight"]["goal_payload"] = [3.5, 3.5, 1.0]
        c["tasks"]["straight"]["move_duration_s"] = 3.8
        c["tasks"]["straight"]["episode_steps"] = 420
        return c, "straight"
    if regime == "sprint_1.8s":
        c["tasks"]["straight"]["move_duration_s"] = 1.8
        c["tasks"]["straight"]["episode_steps"] = 300
        return c, "straight"
    if regime == "whip_4m_1.6s":
        c["tasks"]["straight"]["goal_payload"] = [4.0, 0.0, 1.0]
        c["tasks"]["straight"]["move_duration_s"] = 1.6
        c["tasks"]["straight"]["episode_steps"] = 300
        _relax_whip_acceptance(c)
        return c, "straight"
    if regime == "whip_uturn_180deg":
        c["tasks"]["turn"]["start_payload"] = [0.0, 0.0, 1.0]
        c["tasks"]["turn"]["corner_payload"] = [2.5, 0.0, 1.0]
        c["tasks"]["turn"]["goal_payload"] = [0.0, 0.0, 1.0]
        c["tasks"]["turn"]["move_duration_s"] = 2.5
        c["tasks"]["turn"]["episode_steps"] = 320
        _relax_whip_acceptance(c)
        return c, "turn"
    if regime == "whip_climb_3d":
        c["tasks"]["straight"]["start_payload"] = [0.0, 0.0, 1.0]
        c["tasks"]["straight"]["goal_payload"] = [3.5, 0.0, 2.2]
        c["tasks"]["straight"]["move_duration_s"] = 1.9
        c["tasks"]["straight"]["episode_steps"] = 320
        _relax_whip_acceptance(c)
        return c, "straight"
    if regime == "whip_dive_3d":
        c["tasks"]["straight"]["start_payload"] = [0.0, 0.0, 1.6]
        c["tasks"]["straight"]["goal_payload"] = [3.5, 0.0, 1.0]
        c["tasks"]["straight"]["move_duration_s"] = 1.7
        c["tasks"]["straight"]["episode_steps"] = 300
        _relax_whip_acceptance(c)
        return c, "straight"
    if regime == "whip_hairpin_135":
        c["tasks"]["turn"]["start_payload"] = [0.0, 0.0, 1.0]
        c["tasks"]["turn"]["corner_payload"] = [3.0, 0.0, 1.0]
        c["tasks"]["turn"]["goal_payload"] = [1.0, 2.2, 1.0]
        c["tasks"]["turn"]["move_duration_s"] = 2.6
        c["tasks"]["turn"]["episode_steps"] = 340
        _relax_whip_acceptance(c)
        return c, "turn"
    raise ValueError(f"Unknown eval regime: {regime}")


@torch.no_grad()
def randomize_initial_slung_state(env, regime: str, gen: torch.Generator) -> None:
    """Inject physically consistent per-env initial swing, velocity, and heading randomization
    while keeping the cable taut at initialization."""
    N = env.num_envs
    dev = env.device
    L = float(env.L)
    hook_off = float(getattr(env, "hook_offset_m", 0.0))

    # Harsh initial swing & tangential velocity jitter (extreme on R5, broad on all other regimes)
    if regime == "R5_large_swing":
        th_min, th_max, v_sig, vq_sig = 25.0, 78.0, 1.80, 0.45
    else:
        th_min, th_max, v_sig, vq_sig = 0.0, 22.0, 0.45, 0.35

    th = (th_min + (th_max - th_min) * torch.rand(N, device=dev, generator=gen)) * (math.pi / 180.0)
    phi = 2.0 * math.pi * torch.rand(N, device=dev, generator=gen)

    pq = env.backend.drone.get_pos().clone()
    p_hook = pq + torch.tensor([[0.0, 0.0, -hook_off]], device=dev)
    stretch = (env.payload_mass * float(env.g)) / float(env.backend.k_c)
    r0 = (L + stretch)[:, None]
    q_dir = torch.stack((torch.sin(th) * torch.cos(phi), torch.sin(th) * torch.sin(phi), -torch.cos(th)), dim=-1)
    pp_new = p_hook + r0 * q_dir
    env.backend.payload.set_pos(pp_new, zero_velocity=False)

    # Random drone velocity + tangential payload swing velocity
    dv_q = env.backend.drone.get_dofs_velocity().clone()
    dv_q[:, :3] = vq_sig * torch.randn((N, 3), device=dev, generator=gen)
    env.backend.drone.set_dofs_velocity(dv_q)

    pv = env.backend.payload.get_dofs_velocity().clone()
    v_rand = v_sig * torch.randn((N, 3), device=dev, generator=gen)
    # Project out radial component so initial cable stays taut without artificial snap
    v_tan = v_rand - (v_rand * q_dir).sum(dim=-1, keepdim=True) * q_dir
    pv[:, :3] = dv_q[:, :3] + v_tan
    env.backend.payload.set_dofs_velocity(pv)
