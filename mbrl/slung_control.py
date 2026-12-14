"""Shared knot decoder, slung-load cost functions, geometric baseline, nominal rollout, actor, and MPPI.

Strict rules:
- Training and deployment share the exact same KnotDecoder and cost functions.
- No cross-timestep MPPI warm-starting, shifting, caching, or blending.
- Final weighted mean sequence in MPPI is always re-decoded and re-evaluated.
- No privileged payload mass enters any controller or actor observation.
"""

from __future__ import annotations

import math
from typing import Callable, Dict, Optional, Tuple

import torch
from torch import nn

from envs.slung_load import slung_reference, swing_metrics_from_cable


class KnotDecoder(nn.Module):
    """Piecewise-linear knot-to-step decoder with sequential per-step magnitude & rate projection."""

    def __init__(self, cfg: dict, device: torch.device | str = "cuda:0"):
        super().__init__()
        self.horizon = int(cfg["knots"]["horizon"])
        indices = list(cfg["knots"]["indices"])
        self.num_knots = len(indices)
        assert indices[0] == 0 and indices[-1] == self.horizon - 1

        dev = torch.device(device)
        W = torch.zeros((self.horizon, self.num_knots), device=dev, dtype=torch.float32)
        for seg in range(self.num_knots - 1):
            t0, t1 = indices[seg], indices[seg + 1]
            span = float(t1 - t0)
            for h in range(t0, t1 + 1):
                alpha = (h - t0) / span
                W[h, seg] = 1.0 - alpha
                W[h, seg + 1] = alpha
        self.register_buffer("W_interp", W)
        self.register_buffer("knot_indices", torch.tensor(indices, device=dev, dtype=torch.long))
        self.register_buffer("act_low", torch.tensor(cfg["action"]["low"], device=dev, dtype=torch.float32))
        self.register_buffer("act_high", torch.tensor(cfg["action"]["high"], device=dev, dtype=torch.float32))
        self.max_delta = float(cfg["action"]["max_delta_per_step"])

    def decode(self, knots: torch.Tensor, prev_action: torch.Tensor) -> torch.Tensor:
        """Decode knots [..., K, 3] with prev_action [..., 3] -> feasible U [..., H, 3]."""
        knots_c = knots.clamp(self.act_low, self.act_high)
        u_interp = torch.einsum("hk,...kc->...hc", self.W_interp, knots_c)
        out = []
        u_prev = prev_action
        for h in range(self.horizon):
            lo = torch.maximum(self.act_low, u_prev - self.max_delta)
            hi = torch.minimum(self.act_high, u_prev + self.max_delta)
            u_h = u_interp[..., h, :].clamp(lo, hi)
            out.append(u_h)
            u_prev = u_h
        return torch.stack(out, dim=-2)


def compute_step_components(
    payload_pos: torch.Tensor,
    payload_vel: torch.Tensor,
    swing_angle: torch.Tensor,
    swing_vel: torch.Tensor,
    p_ref: torch.Tensor,
    v_ref: torch.Tensor,
    cfg: dict,
) -> torch.Tensor:
    """Return normalized squared error components [..., 4]: (pos, vel, swing, swing_vel)."""
    sc = cfg["cost"]["scales"]
    e_pos = ((payload_pos - p_ref) / float(sc["pos"])).square().sum(dim=-1)
    e_vel = ((payload_vel - v_ref) / float(sc["vel"])).square().sum(dim=-1)
    e_sw = (swing_angle / float(sc["swing"])).square()
    e_swv = (swing_vel / float(sc["swing_vel"])).square()
    return torch.stack((e_pos, e_vel, e_sw, e_swv), dim=-1)


def compute_step_cost(
    state: Dict[str, torch.Tensor],
    p_ref: torch.Tensor,
    v_ref: torch.Tensor,
    cfg: dict,
) -> torch.Tensor:
    """Convenience wrapper returning per-step [..., 4] error components from a state dict."""
    return compute_step_components(
        state["payload_pos"],
        state["payload_vel"],
        state["swing_angle"],
        state["swing_vel"],
        p_ref,
        v_ref,
        cfg,
    )


def compute_terminal_cost(
    state: Dict[str, torch.Tensor],
    p_ref: torch.Tensor,
    v_ref: torch.Tensor,
    cfg: dict,
) -> torch.Tensor:
    """Convenience wrapper returning terminal [..., 4] error components from a state dict."""
    return compute_step_cost(state, p_ref, v_ref, cfg)


def compute_action_cost(U: torch.Tensor, prev_action: torch.Tensor, cfg: dict) -> torch.Tensor:
    """Exact analytical action magnitude + rate cost C_u(U), shape [...]."""
    w_a = float(cfg["cost"]["w_action"])
    w_da = float(cfg["cost"]["w_action_rate"])
    mag = U.square().sum(dim=(-1, -2))
    u_prev_seq = torch.cat((prev_action.unsqueeze(-2), U[..., :-1, :]), dim=-2)
    rate = (U - u_prev_seq).square().sum(dim=(-1, -2))
    return w_a * mag + w_da * rate


def compute_branch_labels(
    step_comp: torch.Tensor,
    step_failed: torch.Tensor,
    U: torch.Tensor,
    prev_action: torch.Tensor,
    cfg: dict,
) -> Dict[str, torch.Tensor]:
    """Compute decomposed (s [...,4], t [...,4], fail [...], c_u [...], J [...]) with absorbing failure."""
    H = step_comp.shape[-2]
    device = step_comp.device
    gamma = float(cfg["cost"]["gamma"])
    discounts = (gamma ** torch.arange(H, device=device, dtype=torch.float32))
    fail_floor = torch.tensor(cfg["cost"]["fail_step_floor"], device=device, dtype=torch.float32)
    term_floor = torch.tensor(cfg["cost"]["fail_terminal_floor"], device=device, dtype=torch.float32)

    # Once failed at any step tau, all remaining steps h >= tau are absorbed at >= fail_floor
    cum_fail = (step_failed.long().cumsum(dim=-1) > 0)  # [..., H]
    comp_abs = torch.where(
        cum_fail.unsqueeze(-1),
        torch.maximum(step_comp, fail_floor),
        step_comp,
    )
    s = (comp_abs * discounts.unsqueeze(-1)).sum(dim=-2)  # [..., 4]
    any_fail = cum_fail[..., -1].float()  # [...]
    t_last = comp_abs[..., -1, :]
    t = torch.where(any_fail.unsqueeze(-1) > 0.5, torch.maximum(t_last, term_floor), t_last)

    c_u = compute_action_cost(U, prev_action, cfg)
    J = combine_total_cost(s, t, any_fail, c_u, cfg)
    return {"s": s, "t": t, "fail": any_fail, "c_u": c_u, "J": J}


def combine_total_cost(
    s: torch.Tensor,
    t: torch.Tensor,
    fail: torch.Tensor,
    c_u: torch.Tensor,
    cfg: dict,
    lambda_terminal_override: Optional[float] = None,
) -> torch.Tensor:
    device = s.device
    q = torch.tensor(cfg["cost"]["q_stage"], device=device, dtype=s.dtype)
    p = torch.tensor(cfg["cost"]["p_terminal"], device=device, dtype=t.dtype)
    lam_T = float(cfg["cost"]["lambda_terminal"]) if lambda_terminal_override is None else float(lambda_terminal_override)
    w_fail = float(cfg["cost"]["w_fail"])
    return c_u + (s * q).sum(dim=-1) + lam_T * (t * p).sum(dim=-1) + w_fail * fail


class GeometricSlungController:
    """Classical cascaded PD + swing damping + anti-windup z-integral baseline (observable state only)."""

    def __init__(self, num_envs: int, cfg: dict, device: torch.device | str = "cuda:0"):
        self.num_envs = num_envs
        self.cfg = cfg
        self.device = torch.device(device)
        self.dt = float(cfg["dt"])
        self.L = float(cfg["cable_length"])
        self.e_iz = torch.zeros(num_envs, device=self.device, dtype=torch.float32)

    def reset(self, mask: Optional[torch.Tensor] = None) -> None:
        if mask is None:
            self.e_iz.zero_()
        else:
            self.e_iz = torch.where(mask.to(self.device), torch.zeros_like(self.e_iz), self.e_iz)

    @torch.no_grad()
    def act(self, state: Dict[str, torch.Tensor]) -> torch.Tensor:
        pq = state["drone_pos"]
        vq = state["drone_vel"]
        q_hat = state["cable_dir"]
        q_hat_dot = state["cable_dir_rate"]
        p_ref = state["p_ref"]
        v_ref = state["v_ref"]
        a_ref = state["a_ref"]

        pq_ref = p_ref.clone()
        pq_ref[:, 2] = p_ref[:, 2] + self.L
        ep = pq - pq_ref
        ev = vq - v_ref

        # Anti-windup z-integral for unknown payload mass compensation
        self.e_iz = (self.e_iz + self.dt * ep[:, 2]).clamp(-1.5, 1.5)

        kp_xy, kv_xy = 2.5, 3.2
        kp_z, kv_z, ki_z = 7.0, 5.0, 3.2
        k_pq, k_dq = 6.0, 2.0

        a_xy = (
            a_ref[:, :2]
            - kp_xy * ep[:, :2]
            - kv_xy * ev[:, :2]
            + k_pq * q_hat[:, :2]
            + k_dq * q_hat_dot[:, :2]
        )
        a_z = a_ref[:, 2] - kp_z * ep[:, 2] - kv_z * ev[:, 2] - ki_z * self.e_iz
        return torch.cat((a_xy, a_z[:, None]), dim=-1)


class SlungActor(nn.Module):
    """Task-matched MLP Actor proposing K control knots from current observation + ref preview."""

    def __init__(self, obs_dim: int, num_knots: int, action_dim: int = 3, hidden: int = 256):
        super().__init__()
        self.num_knots = num_knots
        self.action_dim = action_dim
        in_dim = obs_dim + num_knots * 9
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, num_knots * action_dim),
        )

    def forward(self, obs: torch.Tensor, ref_preview: torch.Tensor) -> torch.Tensor:
        # obs: [B, obs_dim], ref_preview: [B, K, 9]
        p_drone = obs[:, :3]
        rp = ref_preview.clone()
        rp[..., :3] = rp[..., :3] - p_drone[:, None, :]
        x = torch.cat((obs, rp.reshape(obs.shape[0], -1)), dim=-1)
        return self.net(x).reshape(obs.shape[0], self.num_knots, self.action_dim)


class NominalSlungRollout:
    """Batch GPU analytical rollout with FIXED nominal payload mass m_p0 (fair model-based MPPI baseline)."""

    def __init__(self, cfg: dict, device: torch.device | str = "cuda:0", substeps: int = 4):
        self.cfg = cfg
        self.device = torch.device(device)
        self.dt = float(cfg["dt"])
        self.substeps = substeps
        self.dt_sub = self.dt / substeps
        self.L = float(cfg["cable_length"])
        self.g = float(cfg["gravity"])
        self.m_q = float(cfg["quad_mass"])
        self.m_p0 = float(cfg["nominal_payload_mass"])
        self.m_nom = self.m_q + self.m_p0
        self.k_c = float(cfg["cable_stiffness"])
        self.c_c = float(cfg["cable_damping"])
        self.tau_att = 0.04

    @torch.no_grad()
    def evaluate(
        self,
        state: Dict[str, torch.Tensor],
        U: torch.Tensor,
        prev_action: torch.Tensor,
        step_buf: torch.Tensor,
        task_id: torch.Tensor,
        lambda_terminal_override: Optional[float] = None,
    ) -> Dict[str, torch.Tensor]:
        """Evaluate candidate sequences U [B, N, H, 3] under fixed nominal mass m_p0."""
        B, N, H, _ = U.shape
        device = U.device

        # Initialize from observable state (pq, vq, pp_obs, vp_obs) — NO privileged true mass
        pq = state["drone_pos"][:, None, :].expand(B, N, 3).clone()
        vq = state["drone_vel"][:, None, :].expand(B, N, 3).clone()
        pp = state["payload_pos_obs"][:, None, :].expand(B, N, 3).clone()
        vp = state["payload_vel_obs"][:, None, :].expand(B, N, 3).clone()
        a_filt = prev_action[:, None, :].expand(B, N, 3).clone()

        # Precompute reference over H future steps
        steps = step_buf[:, None] + torch.arange(1, H + 1, device=device, dtype=torch.long)[None, :]
        t_fut = steps.float() * self.dt  # [B, H]
        tid = task_id[:, None].expand(B, H)
        p_ref_all, v_ref_all, _ = slung_reference(t_fut, tid, self.cfg)  # [B, H, 3]

        acc_cfg = self.cfg["acceptance"]
        step_comps = []
        step_fails = []
        alpha = 1.0 - math.exp(-self.dt_sub / self.tau_att)
        e_g = torch.tensor([0.0, 0.0, self.g], device=device)

        for h in range(H):
            a_cmd = U[:, :, h, :]
            for _ in range(self.substeps):
                a_filt = a_filt + alpha * (a_cmd - a_filt)
                F_d = self.m_nom * (a_filt + e_g)
                F_dz = F_d[..., 2].clamp_min(0.25 * self.m_nom * self.g)
                F_xy = F_d[..., :2]
                xy_norm = F_xy.norm(dim=-1, keepdim=True).clamp_min(1e-6)
                scale = torch.minimum(torch.ones_like(xy_norm), F_dz[..., None] / xy_norm)
                F_thrust = torch.cat((F_xy * scale, F_dz[..., None]), dim=-1)
                F_norm = F_thrust.norm(dim=-1, keepdim=True).clamp_min(1e-6)
                F_thrust = F_thrust * (F_norm.clamp_max(19.6) / F_norm)

                d = pp - pq
                r = d.norm(dim=-1, keepdim=True).clamp_min(1e-6)
                q_hat = d / r
                r_dot = ((vp - vq) * q_hat).sum(dim=-1, keepdim=True)
                stretch = (r - self.L).clamp_min(0.0)
                T = (r > self.L).float() * (self.k_c * stretch + self.c_c * r_dot).clamp_min(0.0)
                F_cable_p = -T * q_hat
                F_cable_q = T * q_hat

                aq = (F_thrust + F_cable_q) / self.m_q - e_g
                ap = F_cable_p / self.m_p0 - e_g
                vq = vq + self.dt_sub * aq
                pq = pq + self.dt_sub * vq
                vp = vp + self.dt_sub * ap
                pp = pp + self.dt_sub * vp

            d = pp - pq
            r = d.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            q_hat = d / r
            dv = vp - vq
            q_hat_dot = (dv - (dv * q_hat).sum(dim=-1, keepdim=True) * q_hat) / self.L
            theta, omega_sw = swing_metrics_from_cable(q_hat, q_hat_dot)

            pr = p_ref_all[:, h, :][:, None, :]
            vr = v_ref_all[:, h, :][:, None, :]
            comp = compute_step_components(pp, vp, theta, omega_sw, pr, vr, self.cfg)
            z_fail = (
                (pq[..., 2] < float(acc_cfg["z_drone_min_m"]))
                | (pq[..., 2] > float(acc_cfg["z_drone_max_m"]))
                | (pp[..., 2] < float(acc_cfg["z_payload_min_m"]))
            )
            corr_fail = (pp[..., :2] - pr[..., :2]).norm(dim=-1) > float(acc_cfg["corridor_xy_margin_m"])
            step_comps.append(comp)
            step_fails.append(z_fail | corr_fail)

        step_comp_t = torch.stack(step_comps, dim=-2)  # [B, N, H, 4]
        step_fail_t = torch.stack(step_fails, dim=-1)  # [B, N, H]
        prev_exp = prev_action[:, None, :].expand(B, N, 3)
        labels = compute_branch_labels(step_comp_t, step_fail_t, U, prev_exp, self.cfg)
        if lambda_terminal_override is not None:
            labels["J"] = combine_total_cost(
                labels["s"], labels["t"], labels["fail"], labels["c_u"], self.cfg, lambda_terminal_override
            )
        return labels


class SlungMPPI:
    """Stateless per-step MPPI-style sampling optimizer (NO cross-timestep warm-start)."""

    def __init__(self, cfg: dict, decoder: KnotDecoder, device: torch.device | str = "cuda:0"):
        self.cfg = cfg
        self.decoder = decoder
        self.device = torch.device(device)
        mc = cfg["mppi"]
        self.num_samples = int(mc["num_samples"])
        self.temperature = float(mc["temperature"])
        self.noise_std = torch.tensor(mc["noise_std"], device=self.device, dtype=torch.float32)
        self.noise_clip = float(mc["noise_clip"])
        self.select_mode = str(mc["select_mode"])

        # Precompute time-correlation Cholesky factor across K knots
        idx = decoder.knot_indices.float() * float(cfg["dt"])
        diff = (idx[:, None] - idx[None, :]).abs()
        tau = float(mc["corr_tau_s"])
        cov = torch.exp(-diff / tau) + 1e-4 * torch.eye(len(idx), device=self.device)
        self.L_time = torch.linalg.cholesky(cov)

    @torch.no_grad()
    def select(
        self,
        proposal_knots: torch.Tensor,
        prev_action: torch.Tensor,
        score_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
        generator: Optional[torch.Generator] = None,
        select_mode_override: Optional[str] = None,
        antithetic: bool = False,
        temperature_override: Optional[float] = None,
        noise_scale_per_env: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Sample N bounded time-correlated knot perturbations, score, re-evaluate weighted mean.

        proposal_knots: [B, K, 3] freshly generated from current observation (NO warm-start).
        score_fn(knots_cand [B, M, K, 3], U_cand [B, M, H, 3]) -> costs [B, M].
        """
        B, K, D = proposal_knots.shape
        N = self.num_samples
        if antithetic:
            half = (N - 1) // 2
            eps_half = torch.randn((B, half, K, D), device=self.device, generator=generator)
            zeros = torch.zeros((B, 1, K, D), device=self.device)
            rem = N - 1 - 2 * half
            if rem > 0:
                extra = torch.randn((B, rem, K, D), device=self.device, generator=generator)
                eps = torch.cat((zeros, eps_half, -eps_half, extra), dim=1)
            else:
                eps = torch.cat((zeros, eps_half, -eps_half), dim=1)
        else:
            eps = torch.randn((B, N, K, D), device=self.device, generator=generator)
            eps[:, 0, :, :] = 0.0

        corr = torch.einsum("kl,bnld->bnkd", self.L_time, eps)
        if noise_scale_per_env is not None:
            std = self.noise_std[None, None, None, :] * noise_scale_per_env[:, None, None, None]
        else:
            std = self.noise_std
        delta = (corr * std).clamp(-self.noise_clip, self.noise_clip)
        delta[:, 0, :, :] = 0.0  # Keep candidate 0 as unperturbed Actor proposal

        knots_cand = (proposal_knots[:, None, :, :] + delta).clamp(self.decoder.act_low, self.decoder.act_high)
        prev_exp = prev_action[:, None, :].expand(B, N, D)
        U_cand = self.decoder.decode(knots_cand, prev_exp)  # [B, N, H, 3]

        costs = score_fn(knots_cand, U_cand)  # [B, N]
        best_idx = costs.argmin(dim=-1)  # [B]
        j_min = costs.gather(1, best_idx[:, None]).squeeze(1)
        std_c = costs.std(dim=-1).clamp_min(1e-6)
        temp = self.temperature if temperature_override is None else float(temperature_override)
        logits = -(costs - j_min[:, None]) / (std_c[:, None] * temp)
        weights = torch.softmax(logits, dim=-1)  # [B, N]
        ess = 1.0 / weights.square().sum(dim=-1).clamp_min(1e-9)

        # Re-decode and re-evaluate weighted mean sequence
        knots_mean = torch.einsum("bn,bnkd->bkd", weights, knots_cand).clamp(self.decoder.act_low, self.decoder.act_high)
        U_mean = self.decoder.decode(knots_mean.unsqueeze(1), prev_action.unsqueeze(1))  # [B, 1, H, 3]
        j_mean = score_fn(knots_mean.unsqueeze(1), U_mean).squeeze(1)  # [B]

        best_U = U_cand[torch.arange(B, device=self.device), best_idx]  # [B, H, 3]
        mean_U = U_mean.squeeze(1)  # [B, H, 3]
        mode = select_mode_override if select_mode_override is not None else self.select_mode

        mean_better = j_mean <= j_min
        if mode == "mean_only":
            chosen_U = mean_U
        elif mode == "best_only":
            chosen_U = best_U
        elif mode == "best_of_mean_and_elite":
            chosen_U = torch.where(mean_better[:, None, None], mean_U, best_U)
        else:
            raise ValueError(f"Unknown select_mode: {mode}")

        action_out = chosen_U[:, 0, :]
        diag = {
            "j_min": j_min,
            "j_mean": j_mean,
            "j_proposal": costs[:, 0],
            "mean_better": mean_better.float(),
            "ess": ess,
        }
        return action_out, diag
