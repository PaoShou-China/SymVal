"""History-conditioned structured sequence value models (encoder-only Transformer, no GRU).

Models supported for G2/G3/G4 comparison:
- state_scalar:       (A) current state + future action/ref tokens -> scalar dynamics cost
- hist_mlp_scalar:    (B) masked history MLP + future tokens -> scalar dynamics cost
- hist_tf_scalar:     (C) encoder-only Transformer (2L, d=128, 4H) -> scalar dynamics cost
- hist_tf_decomp:     (D/E) encoder-only Transformer -> decomposed nonnegative (s_hat[4], t_hat[4], p_fail[1])
Known action cost C_u(U) is always computed analytically and added outside the network.
Nonnegative outputs are an inductive bias for squared costs, NOT a closed-loop stability proof.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
from torch import nn
import torch.nn.functional as F

from mbrl.slung_control import combine_total_cost


class HistoryBuffer:
    """Left-padded per-env observable history ring buffer; cleared immediately on reset."""

    def __init__(self, num_envs: int, history_len: int, obs_dim: int, device: torch.device | str = "cuda:0"):
        self.num_envs = num_envs
        self.L = history_len
        self.obs_dim = obs_dim
        self.device = torch.device(device)
        self.buf = torch.zeros((num_envs, history_len, obs_dim), device=self.device, dtype=torch.float32)
        self.valid_len = torch.zeros(num_envs, device=self.device, dtype=torch.long)

    def reset(self, mask: Optional[torch.Tensor] = None) -> None:
        if mask is None:
            self.buf.zero_()
            self.valid_len.zero_()
            return
        m = mask.to(self.device, dtype=torch.bool)
        self.buf = torch.where(m[:, None, None], torch.zeros_like(self.buf), self.buf)
        self.valid_len = torch.where(m, torch.zeros_like(self.valid_len), self.valid_len)

    def push(self, obs: torch.Tensor) -> None:
        """Append current observation at index L-1, shifting left."""
        self.buf = torch.roll(self.buf, shifts=-1, dims=1)
        self.buf[:, -1, :] = obs
        self.valid_len = (self.valid_len + 1).clamp_max(self.L)

    def get(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return (hist [N, L, obs_dim], pad_mask [N, L] where True = padded/invalid)."""
        idx = torch.arange(self.L, device=self.device)[None, :]
        start = (self.L - self.valid_len.clamp_min(1))[:, None]
        pad_mask = idx < start
        hist = torch.where(pad_mask[:, :, None], torch.zeros_like(self.buf), self.buf)
        return hist, pad_mask


def build_future_tokens(
    knots: torch.Tensor,
    prev_action: torch.Tensor,
    ref_preview: torch.Tensor,
    drone_pos: torch.Tensor,
    knot_indices: torch.Tensor,
    dt: float,
) -> torch.Tensor:
    """Build strictly causal future tokens [B, M, K, 16] from known candidates & reference preview.

    knots:       [B, M, K, 3]
    prev_action: [B, 3]
    ref_preview: [B, K, 9] = (p_ref, v_ref, a_ref)
    drone_pos:   [B, 3]
    """
    B, M, K, _ = knots.shape
    prev_k = torch.cat((prev_action[:, None, None, :].expand(B, M, 1, 3), knots[:, :, :-1, :]), dim=2)
    dk = knots - prev_k
    rp = ref_preview[:, None, :, :].expand(B, M, K, 9).clone()
    rp[..., :3] = rp[..., :3] - drone_pos[:, None, None, :]
    t_rel = ((knot_indices.float() + 1.0) * dt)[None, None, :, None].expand(B, M, K, 1)
    return torch.cat((knots, dk, rp, t_rel), dim=-1)


class FeatureAndTargetScaler(nn.Module):
    """Train-only fitted scaler preserving zero-origin for nonnegative decomposed targets."""

    def __init__(self, hist_dim: int, fut_dim: int):
        super().__init__()
        self.register_buffer("hist_mean", torch.zeros(hist_dim))
        self.register_buffer("hist_std", torch.ones(hist_dim))
        self.register_buffer("fut_mean", torch.zeros(fut_dim))
        self.register_buffer("fut_std", torch.ones(fut_dim))
        self.register_buffer("s_scale", torch.ones(4))
        self.register_buffer("t_scale", torch.ones(4))
        self.register_buffer("j_dyn_scale", torch.tensor(1.0))
        self.register_buffer("dj_scale", torch.tensor(1.0))

    @torch.no_grad()
    def fit(
        self,
        hist: torch.Tensor,
        pad_mask: torch.Tensor,
        fut: torch.Tensor,
        s: torch.Tensor,
        t: torch.Tensor,
        j_dyn: torch.Tensor,
        J_grouped: torch.Tensor,
        fail: Optional[torch.Tensor] = None,
        safe_only: bool = False,
    ) -> None:
        # hist: [G, L, D_h], pad_mask: [G, L] (True = padded)
        valid = ~pad_mask
        h_valid = hist[valid]
        self.hist_mean.copy_(h_valid.mean(dim=0))
        self.hist_std.copy_(h_valid.std(dim=0).clamp_min(1e-3))

        f_flat = fut.reshape(-1, fut.shape[-1])
        self.fut_mean.copy_(f_flat.mean(dim=0))
        self.fut_std.copy_(f_flat.std(dim=0).clamp_min(1e-3))

        if safe_only and fail is not None and (fail < 0.5).any():
            safe = fail < 0.5
            s_ref = s[safe]
            t_ref = t[safe]
            jd_ref = j_dyn[safe]
        else:
            s_ref = s.reshape(-1, 4)
            t_ref = t.reshape(-1, 4)
            jd_ref = j_dyn.reshape(-1)

        self.s_scale.copy_(s_ref.square().mean(dim=0).sqrt().clamp_min(1e-3))
        self.t_scale.copy_(t_ref.square().mean(dim=0).sqrt().clamp_min(1e-3))
        self.j_dyn_scale.copy_(jd_ref.square().mean().sqrt().clamp_min(1e-3))

        # RMS of within-origin pairwise cost differences |J_i - J_j|
        diff = J_grouped[:, :, None] - J_grouped[:, None, :]
        if safe_only and fail is not None:
            pair_safe = (fail[:, :, None] < 0.5) & (fail[:, None, :] < 0.5)
            if pair_safe.any():
                self.dj_scale.copy_(diff[pair_safe].square().mean().sqrt().clamp_min(1e-3))
                return
        self.dj_scale.copy_(diff.square().mean().sqrt().clamp_min(1e-3))

    def norm_hist(self, hist: torch.Tensor, pad_mask: torch.Tensor) -> torch.Tensor:
        out = (hist - self.hist_mean) / self.hist_std
        return torch.where(pad_mask.unsqueeze(-1), torch.zeros_like(out), out)

    def norm_fut(self, fut: torch.Tensor) -> torch.Tensor:
        return (fut - self.fut_mean) / self.fut_std


class SequenceValueNet(nn.Module):
    """Unified wrapper supporting architectures A (state_scalar), B (hist_mlp_scalar),
    C (hist_tf_scalar), and D/E (hist_tf_decomp).
    """

    def __init__(
        self,
        arch: str,
        hist_dim: int,
        fut_dim: int,
        history_len: int,
        num_knots: int,
        d_model: int = 128,
        nhead: int = 4,
        num_layers: int = 2,
        dropout: float = 0.05,
    ):
        super().__init__()
        self.arch = arch
        self.hist_dim = hist_dim
        self.fut_dim = fut_dim
        self.L = history_len
        self.K = num_knots
        self.d_model = d_model
        self.scaler = FeatureAndTargetScaler(hist_dim, fut_dim)

        if arch == "state_scalar":
            in_dim = hist_dim + num_knots * fut_dim
            self.mlp = nn.Sequential(
                nn.Linear(in_dim, 256),
                nn.LayerNorm(256),
                nn.GELU(),
                nn.Linear(256, 256),
                nn.LayerNorm(256),
                nn.GELU(),
                nn.Linear(256, 128),
                nn.GELU(),
                nn.Linear(128, 1),
            )
        elif arch == "hist_mlp_scalar":
            # Masked mean + last + (last - mean) summary of history -> 3 * hist_dim
            in_dim = 3 * hist_dim + num_knots * fut_dim
            self.mlp = nn.Sequential(
                nn.Linear(in_dim, 256),
                nn.LayerNorm(256),
                nn.GELU(),
                nn.Linear(256, 256),
                nn.LayerNorm(256),
                nn.GELU(),
                nn.Linear(256, 128),
                nn.GELU(),
                nn.Linear(128, 1),
            )
        elif arch in ("hist_tf_scalar", "hist_tf_decomp"):
            self.hist_proj = nn.Sequential(
                nn.Linear(hist_dim, d_model),
                nn.LayerNorm(d_model),
                nn.GELU(),
            )
            self.fut_proj = nn.Sequential(
                nn.Linear(fut_dim, d_model),
                nn.LayerNorm(d_model),
                nn.GELU(),
            )
            self.type_emb = nn.Parameter(torch.randn(2, d_model) * 0.02)
            self.pos_hist = nn.Parameter(torch.randn(1, history_len, d_model) * 0.02)
            self.pos_fut = nn.Parameter(torch.randn(1, num_knots, d_model) * 0.02)
            enc_layer = nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=nhead,
                dim_feedforward=2 * d_model,
                dropout=dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers, enable_nested_tensor=False)
            self.out_norm = nn.LayerNorm(d_model)
            if arch == "hist_tf_scalar":
                self.head_scalar = nn.Sequential(nn.Linear(2 * d_model, d_model), nn.GELU(), nn.Linear(d_model, 1))
            else:
                self.head_s = nn.Sequential(nn.Linear(d_model, d_model), nn.GELU(), nn.Linear(d_model, 4))
                self.head_t = nn.Sequential(nn.Linear(d_model, d_model), nn.GELU(), nn.Linear(d_model, 4))
                self.head_fail = nn.Sequential(nn.Linear(d_model, d_model // 2), nn.GELU(), nn.Linear(d_model // 2, 1))
        else:
            raise ValueError(f"Unknown architecture: {arch}")

    def forward(
        self,
        hist: torch.Tensor,
        pad_mask: torch.Tensor,
        fut: torch.Tensor,
        c_u: torch.Tensor,
        cfg: dict,
        lambda_terminal_override: Optional[float] = None,
    ) -> Dict[str, torch.Tensor]:
        """Forward pass.

        hist:     [B, L, hist_dim]
        pad_mask: [B, L] (True = padded)
        fut:      [B, M, K, fut_dim]
        c_u:      [B, M] exact analytical action cost
        """
        B, M, K, _ = fut.shape
        h_n = self.scaler.norm_hist(hist, pad_mask)  # [B, L, D_h]
        f_n = self.scaler.norm_fut(fut)  # [B, M, K, D_f]

        if self.arch == "state_scalar":
            cur = h_n[:, -1, :][:, None, :].expand(B, M, self.hist_dim)
            x = torch.cat((cur, f_n.reshape(B, M, K * self.fut_dim)), dim=-1)
            j_dyn_norm = F.softplus(self.mlp(x).squeeze(-1))
            j_dyn = j_dyn_norm * self.scaler.j_dyn_scale
            return {"j_dyn_norm": j_dyn_norm, "j_dyn": j_dyn, "J_hat": c_u + j_dyn}

        if self.arch == "hist_mlp_scalar":
            valid_f = (~pad_mask).float().unsqueeze(-1)  # [B, L, 1]
            h_mean = (h_n * valid_f).sum(dim=1) / valid_f.sum(dim=1).clamp_min(1.0)
            h_last = h_n[:, -1, :]
            h_diff = h_last - h_mean
            h_feat = torch.cat((h_last, h_mean, h_diff), dim=-1)[:, None, :].expand(B, M, 3 * self.hist_dim)
            x = torch.cat((h_feat, f_n.reshape(B, M, K * self.fut_dim)), dim=-1)
            j_dyn_norm = F.softplus(self.mlp(x).squeeze(-1))
            j_dyn = j_dyn_norm * self.scaler.j_dyn_scale
            return {"j_dyn_norm": j_dyn_norm, "j_dyn": j_dyn, "J_hat": c_u + j_dyn}

        # Encoder-only Transformer path (C, D, E)
        e_h = self.hist_proj(h_n) + self.type_emb[0] + self.pos_hist  # [B, L, d]
        e_h = torch.where(pad_mask.unsqueeze(-1), torch.zeros_like(e_h), e_h)
        e_h_exp = e_h[:, None, :, :].expand(B, M, self.L, self.d_model).reshape(B * M, self.L, self.d_model)
        e_f = (self.fut_proj(f_n) + self.type_emb[1] + self.pos_fut[:, None, :, :]).reshape(B * M, K, self.d_model)

        tokens = torch.cat((e_h_exp, e_f), dim=1)  # [B*M, L+K, d]
        pm_h = pad_mask[:, None, :].expand(B, M, self.L).reshape(B * M, self.L)
        pm_f = torch.zeros((B * M, K), device=hist.device, dtype=torch.bool)
        full_pad_mask = torch.cat((pm_h, pm_f), dim=1)

        z = self.out_norm(self.encoder(tokens, src_key_padding_mask=full_pad_mask))
        z_fut = z[:, self.L :, :].reshape(B, M, K, self.d_model)
        h_stage = z_fut.mean(dim=2)  # [B, M, d]
        h_term = z_fut[:, :, -1, :]  # [B, M, d]

        if self.arch == "hist_tf_scalar":
            raw = self.head_scalar(torch.cat((h_stage, h_term), dim=-1)).squeeze(-1)
            j_dyn_norm = F.softplus(raw)
            j_dyn = j_dyn_norm * self.scaler.j_dyn_scale
            return {"j_dyn_norm": j_dyn_norm, "j_dyn": j_dyn, "J_hat": c_u + j_dyn}

        s_norm = F.softplus(self.head_s(h_stage))  # [B, M, 4]
        t_norm = F.softplus(self.head_t(h_term))  # [B, M, 4]
        fail_logit = self.head_fail(h_stage).squeeze(-1)  # [B, M]
        p_fail = torch.sigmoid(fail_logit)

        s_hat = s_norm * self.scaler.s_scale
        t_hat = t_norm * self.scaler.t_scale
        J_hat = combine_total_cost(s_hat, t_hat, p_fail, c_u, cfg, lambda_terminal_override)
        return {
            "s_norm": s_norm,
            "t_norm": t_norm,
            "s_hat": s_hat,
            "t_hat": t_hat,
            "fail_logit": fail_logit,
            "p_fail": p_fail,
            "J_hat": J_hat,
        }


def compute_value_loss(
    pred: Dict[str, torch.Tensor],
    target_s: torch.Tensor,
    target_t: torch.Tensor,
    target_fail: torch.Tensor,
    target_J: torch.Tensor,
    c_u: torch.Tensor,
    scaler: FeatureAndTargetScaler,
    arch: str,
    lambda_diff: float = 0.0,
    lambda_fail: float = 0.5,
    use_terminal_loss: bool = True,
    cost_weighted_cfg: Optional[dict] = None,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Compute Huber prediction loss + optional within-origin pairwise difference loss."""
    if arch in ("state_scalar", "hist_mlp_scalar", "hist_tf_scalar"):
        j_dyn_true = (target_J - c_u) / scaler.j_dyn_scale
        l_pred = F.huber_loss(pred["j_dyn_norm"], j_dyn_true, delta=1.0)
        l_fail = torch.zeros((), device=target_J.device)
    else:
        s_true_n = target_s / scaler.s_scale
        t_true_n = target_t / scaler.t_scale
        if cost_weighted_cfg is not None:
            q = torch.tensor(cost_weighted_cfg["cost"]["q_stage"], device=target_J.device, dtype=target_s.dtype)
            p = torch.tensor(cost_weighted_cfg["cost"]["p_terminal"], device=target_J.device, dtype=target_t.dtype)
            lam_t = float(cost_weighted_cfg["cost"]["lambda_terminal"])
            ws = q * scaler.s_scale
            wt = lam_t * p * scaler.t_scale
            w_tot = (ws.sum() + (wt.sum() if use_terminal_loss else 0.0)).clamp_min(1e-6)
            ws = ws / w_tot * 4.0
            wt = wt / w_tot * 4.0
            l_s = (F.huber_loss(pred["s_norm"], s_true_n, delta=1.0, reduction="none") * ws).mean()
            l_t = (
                (F.huber_loss(pred["t_norm"], t_true_n, delta=1.0, reduction="none") * wt).mean()
                if use_terminal_loss
                else torch.zeros((), device=target_J.device)
            )
        else:
            l_s = F.huber_loss(pred["s_norm"], s_true_n, delta=1.0)
            l_t = F.huber_loss(pred["t_norm"], t_true_n, delta=1.0) if use_terminal_loss else torch.zeros((), device=target_J.device)
        l_pred = l_s + (l_t if use_terminal_loss else 0.0)
        l_fail = F.binary_cross_entropy_with_logits(pred["fail_logit"], target_fail)

    if lambda_diff > 0.0:
        J_hat = pred["J_hat"]  # [B, M]
        d_hat = J_hat[:, :, None] - J_hat[:, None, :]
        d_true = target_J[:, :, None] - target_J[:, None, :]
        l_diff = F.huber_loss((d_hat - d_true) / scaler.dj_scale, torch.zeros_like(d_hat), delta=1.0)
    else:
        l_diff = torch.zeros((), device=target_J.device)

    total = l_pred + lambda_fail * l_fail + lambda_diff * l_diff
    stats = {
        "loss": float(total.detach().item()),
        "l_pred": float(l_pred.detach().item()),
        "l_fail": float(l_fail.detach().item()),
        "l_diff": float(l_diff.detach().item()),
    }
    return total, stats
