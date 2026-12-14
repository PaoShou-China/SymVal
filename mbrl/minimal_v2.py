"""Minimal v2 History-Conditioned Residual Sequence-Value Predictive Control.

Core design principles (minimalism + physical first principles):
  1. Closed-loop residual parameterization: a_h = pi_fb(s_h) + delta_a_h (no open-loop gap,
     no separate distilled Actor, no error-gating heuristics).
  2. Strictly observable 34D SE(2)-invariant + yaw-aligned (SO(2)) state with causal 3D
     acceleration residual (exposes unknown mass, wind, and thrust efficiency linearly).
  3. Exact D4 horizontal symmetry augmentation (8x X-quad symmetry) with symmetric scaler.
  4. History-encoded-once Cross-Attention Transformer (encodes L=32 history ONCE per env,
     never duplicates history KV across M=64 candidates -> ~5x faster inference).
  5. Stateless residual MPPI with zero-residual hard anchor (optional relative gain margin).
"""

from __future__ import annotations

import copy
from typing import Callable, Dict, Optional, Tuple

import torch
from torch import nn
import torch.nn.functional as F

from mbrl.seq_value import FeatureAndTargetScaler, compute_value_loss
from mbrl.slung_control import KnotDecoder, combine_total_cost, compute_action_cost

_D4_Q2_CPU = torch.tensor(
    [
        [[1.0, 0.0], [0.0, 1.0]],    # 0: I
        [[0.0, -1.0], [1.0, 0.0]],   # 1: R90
        [[-1.0, 0.0], [0.0, -1.0]],  # 2: R180
        [[0.0, 1.0], [-1.0, 0.0]],   # 3: R270
        [[1.0, 0.0], [0.0, -1.0]],   # 4: Mx (y -> -y)
        [[0.0, -1.0], [-1.0, 0.0]],  # 5: M_xy_neg
        [[-1.0, 0.0], [0.0, 1.0]],   # 6: My (x -> -x)
        [[0.0, 1.0], [1.0, 0.0]],    # 7: M_xy_pos
    ],
    dtype=torch.float32,
)
_D4_DET_CPU = torch.tensor([1.0, 1.0, 1.0, 1.0, -1.0, -1.0, -1.0, -1.0], dtype=torch.float32)


def extract_yaw_rot(drone_R: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return (R_world_to_yaw [N, 3, 3], R_yaw_to_world [N, 3, 3]) from drone rotation matrix."""
    psi = torch.atan2(drone_R[:, 1, 0], drone_R[:, 0, 0])
    c = torch.cos(psi)
    s = torch.sin(psi)
    z = torch.zeros_like(c)
    o = torch.ones_like(c)
    r_w2y = torch.stack(
        (
            torch.stack((c, s, z), dim=-1),
            torch.stack((-s, c, z), dim=-1),
            torch.stack((z, z, o), dim=-1),
        ),
        dim=-2,
    )
    return r_w2y, r_w2y.transpose(-1, -2)


class ObsV2Tracker:
    """Strictly causal 34D SE(2) & yaw-aligned (SO(2)) observable state with causal EMA acc_residual.

    Layout (34D, all horizontal vectors expressed in current yaw-aligned frame when yaw_aligned=True):
      [0:1]   drone_z
      [1:4]   drone_vel (yaw-aligned)
      [4:10]  rot6d = (R_w2y @ drone_R)[:, :, :2].reshape(N, 6)
      [10:13] drone_omega_body (already body-frame invariant to yaw)
      [13:16] cable_dir (yaw-aligned)
      [16:19] cable_dir_rate (yaw-aligned)
      [19:22] payload_pos_obs - p_ref (yaw-aligned)
      [22:25] payload_vel_obs - v_ref (yaw-aligned)
      [25:28] a_ref (yaw-aligned)
      [28:31] prev_action = a_exec(t-1) (yaw-aligned)
      [31:34] acc_residual = EMA((v_q(t) - v_q(t-1))/dt - a_exec(t-1)) (yaw-aligned, 0 at reset)
    """

    obs_dim = 34

    def __init__(
        self,
        num_envs: int,
        dt: float,
        device: torch.device | str,
        ema_beta: float = 1.0,
        yaw_aligned: bool = True,
    ):
        self.num_envs = int(num_envs)
        self.dt = float(dt)
        self.device = torch.device(device)
        self.ema_beta = float(ema_beta)
        self.yaw_aligned = bool(yaw_aligned)
        self.v_prev = torch.zeros((self.num_envs, 3), device=self.device, dtype=torch.float32)
        self.acc_filt = torch.zeros((self.num_envs, 3), device=self.device, dtype=torch.float32)
        self._need_init = True

    def _pack(self, s: Dict[str, torch.Tensor], acc_res_world: torch.Tensor) -> torch.Tensor:
        N = s["drone_pos"].shape[0]
        if self.yaw_aligned:
            r_w2y, _ = extract_yaw_rot(s["drone_R"])

            def _rot(v: torch.Tensor) -> torch.Tensor:
                return torch.einsum("bij,bj->bi", r_w2y, v)

            rot6d = torch.einsum("bij,bjk->bik", r_w2y, s["drone_R"][:, :, :2]).reshape(N, 6)
            return torch.cat(
                (
                    s["drone_pos"][:, 2:3],
                    _rot(s["drone_vel"]),
                    rot6d,
                    s["drone_omega_body"],
                    _rot(s["cable_dir"]),
                    _rot(s["cable_dir_rate"]),
                    _rot(s["payload_pos_obs"] - s["p_ref"]),
                    _rot(s["payload_vel_obs"] - s["v_ref"]),
                    _rot(s["a_ref"]),
                    _rot(s["prev_action"]),
                    _rot(acc_res_world),
                ),
                dim=-1,
            )

        rot6d = s["drone_R"][:, :, :2].reshape(N, 6)
        return torch.cat(
            (
                s["drone_pos"][:, 2:3],
                s["drone_vel"],
                rot6d,
                s["drone_omega_body"],
                s["cable_dir"],
                s["cable_dir_rate"],
                s["payload_pos_obs"] - s["p_ref"],
                s["payload_vel_obs"] - s["v_ref"],
                s["a_ref"],
                s["prev_action"],
                acc_res_world,
            ),
            dim=-1,
        )

    def reset(self, s: Optional[Dict[str, torch.Tensor]] = None, mask: Optional[torch.Tensor] = None) -> Optional[torch.Tensor]:
        if s is None:
            self.v_prev.zero_()
            self.acc_filt.zero_()
            self._need_init = True
            return None
        vq = s["drone_vel"]
        if mask is None:
            self.v_prev = vq.clone()
            self.acc_filt.zero_()
        else:
            m = mask.to(self.device)
            self.v_prev = torch.where(m[:, None], vq, self.v_prev)
            self.acc_filt = torch.where(m[:, None], torch.zeros_like(self.acc_filt), self.acc_filt)
        self._need_init = False
        return self._pack(s, torch.zeros_like(vq))

    def compute(
        self,
        s: Dict[str, torch.Tensor],
        p_ref: torch.Tensor,
        v_ref: torch.Tensor,
        a_ref: torch.Tensor,
        prev_action: torch.Tensor,
    ) -> torch.Tensor:
        sd = dict(s)
        sd["p_ref"] = p_ref
        sd["v_ref"] = v_ref
        sd["a_ref"] = a_ref
        sd["prev_action"] = prev_action
        if "payload_pos_obs" not in sd:
            sd["payload_pos_obs"] = sd["payload_pos"]
        if "payload_vel_obs" not in sd:
            sd["payload_vel_obs"] = sd["payload_vel"]
        if self._need_init:
            return self.reset(sd)
        return self.step_obs(sd)

    def step_obs(self, s: Dict[str, torch.Tensor], executed: Optional[torch.Tensor] = None) -> torch.Tensor:
        vq = s["drone_vel"]
        acc_raw = (vq - self.v_prev) / self.dt - s["prev_action"]
        acc_new = (1.0 - self.ema_beta) * self.acc_filt + self.ema_beta * acc_raw
        if executed is not None:
            acc_new = torch.where(executed[:, None], acc_new, torch.zeros_like(acc_new))
            self.v_prev = torch.where(executed[:, None], vq, self.v_prev)
            self.acc_filt = torch.where(executed[:, None], acc_new, self.acc_filt)
        else:
            self.v_prev = vq.clone()
            self.acc_filt = acc_new
        return self._pack(s, acc_new)


def build_residual_future_tokens(
    delta_knots: torch.Tensor,
    ref_preview: torch.Tensor,
    drone_pos: torch.Tensor,
    knot_indices: torch.Tensor,
    dt: float,
    drone_R: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Build strictly causal 16D future tokens for closed-loop residual knots.

    If drone_R is provided, rotates ref_preview into the yaw-aligned frame (delta_knots are
    already parameterized in the yaw-aligned frame).
    """
    B, M, K, _ = delta_knots.shape
    z0 = torch.zeros((B, M, 1, 3), device=delta_knots.device, dtype=delta_knots.dtype)
    ddk = delta_knots - torch.cat((z0, delta_knots[:, :, :-1, :]), dim=2)
    rp_rel = ref_preview.clone()
    rp_rel[..., :3] = rp_rel[..., :3] - drone_pos[:, None, :]
    if drone_R is not None:
        r_w2y, _ = extract_yaw_rot(drone_R)
        rp_rel = torch.cat(
            (
                torch.einsum("bij,bkj->bki", r_w2y, rp_rel[..., 0:3]),
                torch.einsum("bij,bkj->bki", r_w2y, rp_rel[..., 3:6]),
                torch.einsum("bij,bkj->bki", r_w2y, rp_rel[..., 6:9]),
            ),
            dim=-1,
        )
    rp_exp = rp_rel[:, None, :, :].expand(B, M, K, 9)
    t_rel = ((knot_indices.float() + 1.0) * dt)[None, None, :, None].expand(B, M, K, 1)
    return torch.cat((delta_knots, ddk, rp_exp, t_rel), dim=-1)


def d4_matrices(g: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    device = g.device
    Q2 = _D4_Q2_CPU.to(device)[g]
    det = _D4_DET_CPU.to(device)[g]
    Q3 = torch.zeros((g.shape[0], 3, 3), device=device, dtype=torch.float32)
    Q3[:, :2, :2] = Q2
    Q3[:, 2, 2] = 1.0
    return Q2, Q3, det


def apply_d4(hist: torch.Tensor, fut: torch.Tensor, g: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Apply exact D4 horizontal symmetry g in {0..7} to hist [B, L, 34] and fut [B, M, K, 16]."""
    B, L, _ = hist.shape
    Q2, Q3, det = d4_matrices(g)

    def _rh(x: torch.Tensor) -> torch.Tensor:
        return torch.einsum("bij,blj->bli", Q3, x)

    def _rf(x: torch.Tensor) -> torch.Tensor:
        return torch.einsum("bij,bmkj->bmki", Q3, x)

    r2 = hist[:, :, 4:10].reshape(B, L, 3, 2)
    r2_new = torch.einsum("bij,bljk,bmk->blim", Q3, r2, Q2).reshape(B, L, 6)
    omega_new = _rh(hist[:, :, 10:13]) * det[:, None, None]

    h_new = torch.cat(
        (
            hist[:, :, 0:1],
            _rh(hist[:, :, 1:4]),
            r2_new,
            omega_new,
            _rh(hist[:, :, 13:16]),
            _rh(hist[:, :, 16:19]),
            _rh(hist[:, :, 19:22]),
            _rh(hist[:, :, 22:25]),
            _rh(hist[:, :, 25:28]),
            _rh(hist[:, :, 28:31]),
            _rh(hist[:, :, 31:34]),
        ),
        dim=-1,
    )
    f_new = torch.cat(
        (
            _rf(fut[:, :, :, 0:3]),
            _rf(fut[:, :, :, 3:6]),
            _rf(fut[:, :, :, 6:9]),
            _rf(fut[:, :, :, 9:12]),
            _rf(fut[:, :, :, 12:15]),
            fut[:, :, :, 15:16],
        ),
        dim=-1,
    )
    return h_new, f_new


@torch.no_grad()
def fit_scaler_d4(
    scaler: FeatureAndTargetScaler,
    hist: torch.Tensor,
    pad_mask: torch.Tensor,
    fut: torch.Tensor,
    s: torch.Tensor,
    t: torch.Tensor,
    j_dyn: torch.Tensor,
    J_grouped: torch.Tensor,
    fail: torch.Tensor,
    use_d4: bool = True,
) -> None:
    scaler.fit(hist, pad_mask, fut, s, t, j_dyn, J_grouped, fail=fail, safe_only=True)
    if not use_d4:
        return
    B = hist.shape[0]
    device = hist.device
    valid = ~pad_mask
    h_sum = torch.zeros(hist.shape[-1], device=device)
    h_sq = torch.zeros(hist.shape[-1], device=device)
    f_sum = torch.zeros(fut.shape[-1], device=device)
    f_sq = torch.zeros(fut.shape[-1], device=device)
    h_cnt = 0.0
    f_cnt = 0.0
    for gi in range(8):
        g = torch.full((B,), gi, dtype=torch.long, device=device)
        hg, fg = apply_d4(hist, fut, g)
        hv = hg[valid]
        ff = fg.reshape(-1, fg.shape[-1])
        h_sum += hv.sum(dim=0)
        h_sq += hv.square().sum(dim=0)
        h_cnt += float(hv.shape[0])
        f_sum += ff.sum(dim=0)
        f_sq += ff.square().sum(dim=0)
        f_cnt += float(ff.shape[0])
    hm = h_sum / max(h_cnt, 1.0)
    hs = (h_sq / max(h_cnt, 1.0) - hm.square()).clamp_min(1e-6).sqrt().clamp_min(1e-3)
    fm = f_sum / max(f_cnt, 1.0)
    fs = (f_sq / max(f_cnt, 1.0) - fm.square()).clamp_min(1e-6).sqrt().clamp_min(1e-3)
    scaler.hist_mean.copy_(hm)
    scaler.hist_std.copy_(hs)
    scaler.fut_mean.copy_(fm)
    scaler.fut_std.copy_(fs)


class _FutureCrossAttnBlock(nn.Module):
    """Bidirectional self-attention over K future knots + zero-copy cross-attention to cached history."""

    def __init__(self, d_model: int, nhead: int, dropout: float = 0.05):
        super().__init__()
        self.d_model = d_model
        self.nhead = nhead
        self.d_head = d_model // nhead
        self.dropout = dropout

        self.norm1 = nn.LayerNorm(d_model)
        self.sa_qkv = nn.Linear(d_model, 3 * d_model)
        self.sa_out = nn.Linear(d_model, d_model)

        self.norm2 = nn.LayerNorm(d_model)
        self.ca_q = nn.Linear(d_model, d_model)
        self.ca_kv = nn.Linear(d_model, 2 * d_model)
        self.ca_out = nn.Linear(d_model, d_model)

        self.norm3 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, 2 * d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(2 * d_model, d_model),
        )

    def project_mem_kv(self, mem: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        B, L, _ = mem.shape
        kv = self.ca_kv(mem).reshape(B, L, 2, self.nhead, self.d_head).permute(2, 0, 3, 1, 4)
        return kv[0], kv[1]  # Each [B, nhead, L, d_head]

    def forward(
        self,
        x: torch.Tensor,
        k_mem: torch.Tensor,
        v_mem: torch.Tensor,
        valid_mask_4d: torch.Tensor,
    ) -> torch.Tensor:
        """x: [B, M, K, d], k_mem/v_mem: [B, nhead, L, d_head], valid_mask_4d: [B, 1, 1, L] bool (True=attend)."""
        B, M, K, D = x.shape
        dp = self.dropout if self.training else 0.0

        # 1. Bidirectional self-attention across the K future knots (independent per candidate M)
        xn = self.norm1(x).reshape(B * M, K, D)
        qkv = self.sa_qkv(xn).reshape(B * M, K, 3, self.nhead, self.d_head).permute(2, 0, 3, 1, 4)
        sa = F.scaled_dot_product_attention(qkv[0], qkv[1], qkv[2], dropout_p=dp)
        sa = sa.transpose(1, 2).reshape(B, M, K, D)
        x = x + self.sa_out(sa)

        # 2. Zero-copy cross-attention: all M*K queries attend to shared [B, nhead, L, d_head] history KV!
        q = self.ca_q(self.norm2(x)).reshape(B, M * K, self.nhead, self.d_head).transpose(1, 2)
        ca = F.scaled_dot_product_attention(q, k_mem, v_mem, attn_mask=valid_mask_4d, dropout_p=dp)
        ca = ca.transpose(1, 2).reshape(B, M, K, D)
        x = x + self.ca_out(ca)

        # 3. Feed-forward
        return x + self.ffn(self.norm3(x))


class CrossAttnSequenceValueNet(nn.Module):
    """History-encoded-once Cross-Attention sequence value network (encoder-only, no GRU).

    Encodes L-step history ONCE per environment and scores arbitrary M candidate sequences
    (plus weighted-mean re-evaluation) via zero-copy cross-attention against cached history KV.
    """

    def __init__(
        self,
        hist_dim: int = 34,
        fut_dim: int = 16,
        history_len: int = 32,
        num_knots: int = 6,
        d_model: int = 128,
        nhead: int = 4,
        num_hist_layers: int = 2,
        num_fut_layers: int = 2,
        dropout: float = 0.05,
    ):
        super().__init__()
        self.arch = "hist_tf_decomp"
        self.hist_dim = hist_dim
        self.fut_dim = fut_dim
        self.L = history_len
        self.K = num_knots
        self.d_model = d_model
        self.scaler = FeatureAndTargetScaler(hist_dim, fut_dim)

        self.hist_proj = nn.Sequential(nn.Linear(hist_dim, d_model), nn.LayerNorm(d_model), nn.GELU())
        self.fut_proj = nn.Sequential(nn.Linear(fut_dim, d_model), nn.LayerNorm(d_model), nn.GELU())
        self.pos_hist = nn.Parameter(torch.randn(1, history_len, d_model) * 0.02)
        self.pos_fut = nn.Parameter(torch.randn(1, num_knots, d_model) * 0.02)

        h_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=2 * d_model,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.hist_encoder = nn.TransformerEncoder(h_layer, num_layers=num_hist_layers, enable_nested_tensor=False)
        self.hist_norm = nn.LayerNorm(d_model)

        self.fut_blocks = nn.ModuleList([_FutureCrossAttnBlock(d_model, nhead, dropout) for _ in range(num_fut_layers)])
        self.out_norm = nn.LayerNorm(d_model)
        self.head_s = nn.Sequential(nn.Linear(d_model, d_model), nn.GELU(), nn.Linear(d_model, 4))
        self.head_t = nn.Sequential(nn.Linear(d_model, d_model), nn.GELU(), nn.Linear(d_model, 4))
        self.head_fail = nn.Sequential(nn.Linear(d_model, d_model // 2), nn.GELU(), nn.Linear(d_model // 2, 1))
        # Cached cost-weight buffers (zero CPU->GPU copies during CUDA Graph / TensorRT capture)
        self.register_buffer("_cost_q_buf", torch.tensor([2.0, 0.5, 1.2, 0.3], dtype=torch.float32), persistent=False)
        self.register_buffer("_cost_p_buf", torch.tensor([4.0, 1.5, 2.5, 0.8], dtype=torch.float32), persistent=False)
        self._cost_buf_synced = False

    def encode_history(self, hist: torch.Tensor, pad_mask: torch.Tensor) -> Tuple[list, torch.Tensor]:
        """Encode history ONCE per env and pre-project all cross-attention K/V tensors."""
        h_n = self.scaler.norm_hist(hist, pad_mask)
        e_h = self.hist_proj(h_n) + self.pos_hist
        e_h = torch.where(pad_mask.unsqueeze(-1), torch.zeros_like(e_h), e_h)
        mem = self.hist_norm(self.hist_encoder(e_h, src_key_padding_mask=pad_mask))
        kv_cache = [blk.project_mem_kv(mem) for blk in self.fut_blocks]
        valid_mask_4d = (~pad_mask)[:, None, None, :]  # [B, 1, 1, L] True = valid
        return kv_cache, valid_mask_4d

    def score_from_cache(
        self,
        kv_cache: list,
        valid_mask_4d: torch.Tensor,
        fut: torch.Tensor,
        c_u: torch.Tensor,
        cfg: dict,
        lambda_terminal_override: Optional[float] = None,
    ) -> Dict[str, torch.Tensor]:
        f_n = self.scaler.norm_fut(fut)
        x = self.fut_proj(f_n) + self.pos_fut[:, None, :, :]  # [B, M, K, d]
        for blk, (k_mem, v_mem) in zip(self.fut_blocks, kv_cache):
            x = blk(x, k_mem, v_mem, valid_mask_4d)
        x = self.out_norm(x)
        h_stage = x.mean(dim=2)
        h_term = x[:, :, -1, :]

        s_norm = F.softplus(self.head_s(h_stage))
        t_norm = F.softplus(self.head_t(h_term))
        fail_logit = self.head_fail(h_stage).squeeze(-1)
        p_fail = torch.sigmoid(fail_logit)

        s_hat = s_norm * self.scaler.s_scale
        t_hat = t_norm * self.scaler.t_scale
        if not self._cost_buf_synced and not (s_hat.is_cuda and torch.cuda.is_current_stream_capturing()):
            self._cost_q_buf.copy_(torch.tensor(cfg["cost"]["q_stage"], device=s_hat.device, dtype=self._cost_q_buf.dtype))
            self._cost_p_buf.copy_(torch.tensor(cfg["cost"]["p_terminal"], device=s_hat.device, dtype=self._cost_p_buf.dtype))
            self._cost_buf_synced = True
        lam_t = float(cfg["cost"]["lambda_terminal"]) if lambda_terminal_override is None else float(lambda_terminal_override)
        w_fail = float(cfg["cost"]["w_fail"])
        J_hat = (
            (s_hat * self._cost_q_buf.to(s_hat.dtype)).sum(dim=-1)
            + lam_t * (t_hat * self._cost_p_buf.to(t_hat.dtype)).sum(dim=-1)
            + w_fail * p_fail
            + c_u
        )
        return {
            "s_norm": s_norm,
            "t_norm": t_norm,
            "s_hat": s_hat,
            "t_hat": t_hat,
            "fail_logit": fail_logit,
            "p_fail": p_fail,
            "J_hat": J_hat,
        }

    def forward(
        self,
        hist: torch.Tensor,
        pad_mask: torch.Tensor,
        fut: torch.Tensor,
        c_u: torch.Tensor,
        cfg: dict,
        lambda_terminal_override: Optional[float] = None,
    ) -> Dict[str, torch.Tensor]:
        kv_cache, valid_mask_4d = self.encode_history(hist, pad_mask)
        return self.score_from_cache(kv_cache, valid_mask_4d, fut, c_u, cfg, lambda_terminal_override)


class MinimalResidualMPPI:
    """Stateless residual MPPI centered at delta=0 with optional relative/absolute zero-anchor."""

    def __init__(
        self,
        cfg: dict,
        decoder: KnotDecoder,
        device: torch.device | str = "cuda:0",
        noise_std: Tuple[float, float, float] = (1.0, 1.0, 0.7),
        noise_clip: float = 2.5,
        temperature: float = 0.50,
        num_samples: int = 64,
        ess_target: Optional[float] = 8.0,
        two_stage: bool = True,
        refine_scale: float = 0.40,
        top3_guard: bool = True,
        stage1_mode: str = "mppi",
        stage2_mode: str = "mppi_pooled",
        elite_k: int = 6,
    ):
        self.cfg = cfg
        self.decoder = decoder
        self.device = torch.device(device)
        self.num_samples = int(num_samples)
        self.temperature = float(temperature)
        self.noise_std = torch.tensor(noise_std, device=self.device, dtype=torch.float32)
        self.noise_clip = float(noise_clip)
        self.ess_target = None if ess_target is None else float(ess_target)
        self.two_stage = bool(two_stage)
        self.refine_scale = float(refine_scale)
        self.top3_guard = bool(top3_guard)
        self.stage1_mode = str(stage1_mode)
        self.stage2_mode = str(stage2_mode)
        self.elite_k = int(elite_k)
        idx = decoder.knot_indices.float() * float(cfg["dt"])
        diff = (idx[:, None] - idx[None, :]).abs()
        cov = torch.exp(-diff / float(cfg["mppi"]["corr_tau_s"])) + 1e-4 * torch.eye(len(idx), device=self.device)
        self.L_time = torch.linalg.cholesky(cov)

    def _compute_weights(self, costs: torch.Tensor) -> torch.Tensor:
        """Compute MPPI softmax weights with ESS-targeted KL trust-region temperature."""
        j_min = costs.min(dim=-1, keepdim=True).values
        std_c = costs.std(dim=-1, keepdim=True).clamp_min(1e-6)
        delta = (costs - j_min) / std_c
        if self.ess_target is None:
            return torch.softmax(-delta / self.temperature, dim=-1)
        B = costs.shape[0]
        lo = torch.full((B, 1), 0.05, device=costs.device, dtype=costs.dtype)
        hi = torch.full((B, 1), 4.0, device=costs.device, dtype=costs.dtype)
        for _ in range(8):
            mid = 0.5 * (lo + hi)
            w = torch.softmax(-delta / mid, dim=-1)
            ess = 1.0 / w.square().sum(dim=-1, keepdim=True).clamp_min(1e-12)
            too_low = ess < self.ess_target
            lo = torch.where(too_low, mid, lo)
            hi = torch.where(too_low, hi, mid)
        tau = 0.5 * (lo + hi)
        return torch.softmax(-delta / tau, dim=-1)

    def _sample_antithetic(
        self, B: int, N: int, center: Optional[torch.Tensor], scale_mult: float, clip_max: float, generator: Optional[torch.Generator]
    ) -> torch.Tensor:
        K = self.decoder.num_knots
        half = (N - 1) // 2
        eps_half = torch.randn((B, half, K, 3), device=self.device, generator=generator)
        zeros = torch.zeros((B, 1, K, 3), device=self.device)
        rem = N - 1 - 2 * half
        if rem > 0:
            extra = torch.randn((B, rem, K, 3), device=self.device, generator=generator)
            eps = torch.cat((zeros, eps_half, -eps_half, extra), dim=1)
        else:
            eps = torch.cat((zeros, eps_half, -eps_half), dim=1)
        corr = torch.einsum("kl,bnld->bnkd", self.L_time, eps)
        dk = corr * (self.noise_std * scale_mult)
        if center is not None:
            dk = center[:, None, :, :] + dk
        dk = dk.clamp(-clip_max, clip_max)
        if center is None:
            dk[:, 0].zero_()
        return dk

    @torch.no_grad()
    def select(
        self,
        B: int,
        score_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
        generator: Optional[torch.Generator] = None,
        use_zero_anchor: bool = True,
        rel_anchor_margin: float = 0.0,
        abs_anchor_margin: float = 0.0,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        N = self.num_samples
        clip_max = self.noise_clip

        if self.two_stage and N >= 16:
            # Strictly stateless within-step 2-stage coarse-to-fine (N/2 coarse + N/2 local refine, same total N)
            n1 = N // 2
            n2 = N - n1
            dk1 = self._sample_antithetic(B, n1, None, 1.0, clip_max, generator)
            dU1 = torch.einsum("hk,bnkc->bnhc", self.decoder.W_interp, dk1)
            c1 = score_fn(dk1, dU1)
            j_zero = c1[:, 0]
            if self.stage1_mode == "cem_elite":
                ek1 = min(self.elite_k, c1.shape[1])
                e_idx1 = c1.topk(ek1, dim=-1, largest=False).indices
                b_idx1 = torch.arange(B, device=self.device)[:, None]
                center = dk1[b_idx1, e_idx1].mean(dim=1).clamp(-clip_max, clip_max)
            else:
                w1 = self._compute_weights(c1)
                center = torch.einsum("bn,bnkd->bkd", w1, dk1).clamp(-clip_max, clip_max)

            dk2 = self._sample_antithetic(B, n2, center, self.refine_scale, clip_max, generator)
            dU2 = torch.einsum("hk,bnkc->bnhc", self.decoder.W_interp, dk2)
            c2 = score_fn(dk2, dU2)

            dk = torch.cat((dk1, dk2), dim=1)
            costs = torch.cat((c1, c2), dim=1)
        else:
            dk = self._sample_antithetic(B, N, None, 1.0, clip_max, generator)
            dU = torch.einsum("hk,bnkc->bnhc", self.decoder.W_interp, dk)
            costs = score_fn(dk, dU)
            j_zero = costs[:, 0]

        j_min = costs.min(dim=-1).values
        if self.two_stage and N >= 16 and self.stage2_mode == "mppi_stage2":
            weights = self._compute_weights(c2)
            dk_mean = torch.einsum("bn,bnkd->bkd", weights, dk2).clamp(-clip_max, clip_max)
        elif self.two_stage and N >= 16 and self.stage2_mode == "cem_elite":
            ek2 = min(self.elite_k, c2.shape[1])
            e_idx2 = c2.topk(ek2, dim=-1, largest=False).indices
            b_idx2 = torch.arange(B, device=self.device)[:, None]
            dk_mean = dk2[b_idx2, e_idx2].mean(dim=1).clamp(-clip_max, clip_max)
        else:
            weights = self._compute_weights(costs)
            dk_mean = torch.einsum("bn,bnkd->bkd", weights, dk).clamp(-clip_max, clip_max)
        dU_mean = torch.einsum("hk,bkc->bhc", self.decoder.W_interp, dk_mean)

        if self.top3_guard:
            top3_idx = costs.topk(min(3, costs.shape[1]), dim=-1, largest=False).indices  # [B, 3]
            b_idx = torch.arange(B, device=self.device)[:, None]
            dk_top3 = dk[b_idx, top3_idx].mean(dim=1).clamp(-clip_max, clip_max)
            dU_top3 = torch.einsum("hk,bkc->bhc", self.decoder.W_interp, dk_top3)
            dk_eval = torch.stack((dk_mean, dk_top3), dim=1)
            dU_eval = torch.stack((dU_mean, dU_top3), dim=1)
            j_both = score_fn(dk_eval, dU_eval)
            j_m, j_t3 = j_both[:, 0], j_both[:, 1]
            use_t3 = j_t3 < j_m
            j_mean = torch.where(use_t3, j_t3, j_m)
            dU_best = torch.where(use_t3[:, None, None], dU_top3, dU_mean)
        else:
            j_mean = score_fn(dk_mean.unsqueeze(1), dU_mean.unsqueeze(1)).squeeze(1)
            dU_best = dU_mean

        if use_zero_anchor:
            thresh = j_zero * (1.0 - float(rel_anchor_margin)) - float(abs_anchor_margin)
            use_res = j_mean < thresh
            delta_a0 = torch.where(use_res[:, None], dU_best[:, 0, :], torch.zeros((B, 3), device=self.device))
        else:
            use_res = torch.ones(B, dtype=torch.bool, device=self.device)
            delta_a0 = dU_best[:, 0, :]

        return delta_a0, {
            "j_zero": j_zero,
            "j_mean": j_mean,
            "j_min": j_min,
            "use_res": use_res.float(),
            "delta_norm": delta_a0.norm(dim=-1),
        }


class Geometric3DIController:
    """Classical PD + swing damping + 3D anti-windup integral on observable payload error.

    Smoothly gates horizontal integral by exp(-2 ||v_ref_xy||) to prevent sprint windup while
    zeroing constant horizontal wind drift, static mass mismatch, and fixed under-belly hook offset.
    Strictly SE(2), D4, and continuous SO(2) symmetric.
    """

    def __init__(self, num_envs: int, cfg: dict, device: torch.device | str = "cuda:0"):
        self.num_envs = int(num_envs)
        self.cfg = cfg
        self.device = torch.device(device)
        self.dt = float(cfg["dt"])
        self.L = float(cfg["cable_length"])
        self.e_i = torch.zeros((self.num_envs, 3), device=self.device, dtype=torch.float32)
        self.i_lim = torch.tensor([1.5, 1.5, 1.5], device=self.device, dtype=torch.float32)
        self.ki = torch.tensor([0.85, 0.85, 3.2], device=self.device, dtype=torch.float32)

    def reset(self, mask: Optional[torch.Tensor] = None) -> None:
        if mask is None:
            self.e_i.zero_()
        else:
            self.e_i = torch.where(mask.to(self.device)[:, None], torch.zeros_like(self.e_i), self.e_i)

    @torch.no_grad()
    def compute(
        self,
        state: Dict[str, torch.Tensor],
        p_ref: torch.Tensor,
        v_ref: torch.Tensor,
        a_ref: torch.Tensor,
    ) -> torch.Tensor:
        sd = dict(state)
        sd["p_ref"] = p_ref
        sd["v_ref"] = v_ref
        sd["a_ref"] = a_ref
        if "payload_pos_obs" not in sd:
            sd["payload_pos_obs"] = sd["payload_pos"]
        if "prev_action" not in sd:
            sd["prev_action"] = torch.zeros_like(sd["drone_pos"])
        return self.act(sd)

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

        ep_load = state["payload_pos_obs"] - p_ref
        xy_gate = torch.exp(-2.0 * v_ref[:, :2].norm(dim=-1, keepdim=True))
        inc = torch.cat((xy_gate * ep_load[:, :2], ep_load[:, 2:3]), dim=-1)
        self.e_i = (self.e_i + self.dt * inc).clamp(-self.i_lim, self.i_lim)

        kp_xy, kv_xy = 2.5, 3.2
        kp_z, kv_z = 7.0, 5.0
        k_pq, k_dq = 6.0, 2.0

        a_xy = (
            a_ref[:, :2]
            - kp_xy * ep[:, :2]
            - kv_xy * ev[:, :2]
            - self.ki[:2] * self.e_i[:, :2]
            + k_pq * q_hat[:, :2]
            + k_dq * q_hat_dot[:, :2]
        )
        a_z = a_ref[:, 2] - kp_z * ep[:, 2] - kv_z * ev[:, 2] - self.ki[2] * self.e_i[:, 2]
        return torch.cat((a_xy, a_z[:, None]), dim=-1)


class FlatnessGeometric3DIController(Geometric3DIController):
    """Differential-flatness 3D anti-windup integral slung-load chassis (6 lines of exact physics).

    Uses mass-independent equilibrium cable direction q_ref = -(a_ref + g e3) / ||a_ref + g e3||
    and exact time derivative q_ref_dot to compute flat quadrotor reference (p_ref - L q_ref,
    v_ref - L q_ref_dot) and damp ONLY swing error (q_hat - q_ref, q_hat_dot - q_ref_dot).
    Reduces identically to Geometric3DIController at hover/settling; strictly SE(2), SO(2), D4 symmetric.
    """

    def __init__(self, num_envs: int, cfg: dict, device: torch.device | str = "cuda:0"):
        super().__init__(num_envs, cfg, device)
        self.g = float(cfg["gravity"])
        self.prev_a_ref = torch.zeros((self.num_envs, 3), device=self.device, dtype=torch.float32)
        self.has_prev = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)

    def reset(self, mask: Optional[torch.Tensor] = None) -> None:
        super().reset(mask)
        if mask is None:
            self.prev_a_ref.zero_()
            self.has_prev.zero_()
        else:
            m = mask.to(self.device)
            self.prev_a_ref = torch.where(m[:, None], torch.zeros_like(self.prev_a_ref), self.prev_a_ref)
            self.has_prev = torch.where(m, torch.zeros_like(self.has_prev), self.has_prev)

    @torch.no_grad()
    def compute(
        self,
        state: Dict[str, torch.Tensor],
        p_ref: torch.Tensor,
        v_ref: torch.Tensor,
        a_ref: torch.Tensor,
    ) -> torch.Tensor:
        sd = dict(state)
        sd["p_ref"] = p_ref
        sd["v_ref"] = v_ref
        sd["a_ref"] = a_ref
        if "payload_pos_obs" not in sd:
            sd["payload_pos_obs"] = sd["payload_pos"]
        if "prev_action" not in sd:
            sd["prev_action"] = torch.zeros_like(sd["drone_pos"])
        return self.act(sd)

    @torch.no_grad()
    def act(self, state: Dict[str, torch.Tensor]) -> torch.Tensor:
        pq = state["drone_pos"]
        vq = state["drone_vel"]
        q_hat = state["cable_dir"]
        q_hat_dot = state["cable_dir_rate"]
        p_ref = state["p_ref"]
        v_ref = state["v_ref"]
        a_ref = state["a_ref"]

        j_ref = torch.where(self.has_prev[:, None], (a_ref - self.prev_a_ref) / self.dt, torch.zeros_like(a_ref))
        self.prev_a_ref = a_ref.clone()
        self.has_prev.fill_(True)

        # Mass-independent differential-flatness equilibrium cable direction & rate
        f_ref = torch.stack((a_ref[:, 0], a_ref[:, 1], a_ref[:, 2] + self.g), dim=-1)
        f_norm = f_ref.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        q_ref = -f_ref / f_norm
        q_ref_dot = -(j_ref - (j_ref * q_ref).sum(dim=-1, keepdim=True) * q_ref) / f_norm

        pq_ref = p_ref - self.L * q_ref
        vq_ref = v_ref - self.L * q_ref_dot
        ep = pq - pq_ref
        ev = vq - vq_ref
        eq = q_hat - q_ref
        eq_dot = q_hat_dot - q_ref_dot

        ep_load = state["payload_pos_obs"] - p_ref
        xy_gate = torch.exp(-2.0 * v_ref[:, :2].norm(dim=-1, keepdim=True))
        inc = torch.cat((xy_gate * ep_load[:, :2], ep_load[:, 2:3]), dim=-1)
        self.e_i = (self.e_i + self.dt * inc).clamp(-self.i_lim, self.i_lim)

        kp_xy, kv_xy = 2.5, 3.2
        kp_z, kv_z = 7.0, 5.0
        k_pq, k_dq = 6.0, 2.0

        a_xy = (
            a_ref[:, :2]
            - kp_xy * ep[:, :2]
            - kv_xy * ev[:, :2]
            - self.ki[:2] * self.e_i[:, :2]
            + k_pq * eq[:, :2]
            + k_dq * eq_dot[:, :2]
        )
        a_z = a_ref[:, 2] - kp_z * ep[:, 2] - kv_z * ev[:, 2] - self.ki[2] * self.e_i[:, 2]
        return torch.cat((a_xy, a_z[:, None]), dim=-1)


def solve_nominal_slung_lqr(
    cfg: dict, R_xy: float = 0.60, R_z: float = 0.15, tau_eff: float = 0.065, ham_scale: float = 3.0
) -> Dict[str, float]:
    """Synthesize exact 5-state horizontal + 3-state vertical CARE gains directly from nominal physics
    (m_q, m_p0, L, g, tau_eff) and frozen physical cost weights in configs/slung_load.json,
    using the Hamiltonian pendulum-energy swing-rate metric (w_sw * L / g) for critical swing damping.
    """
    import numpy as np
    import scipy.linalg

    m_q = float(cfg["quad_mass"])
    m_p0 = float(cfg["nominal_payload_mass"])
    L = float(cfg["cable_length"])
    g = float(cfg["gravity"])
    mu_r = (m_q + m_p0) / m_q
    rat = m_p0 / m_q

    A = np.array(
        [
            [0.0, 1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, rat * g, 0.0, mu_r],
            [0.0, 0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, -mu_r * g / L, 0.0, -mu_r / L],
            [0.0, 0.0, 0.0, 0.0, -1.0 / tau_eff],
        ],
        dtype=np.float64,
    )
    B = np.array([[0.0], [0.0], [0.0], [0.0], [1.0 / tau_eff]], dtype=np.float64)

    sc = cfg["cost"]["scales"]
    qs = cfg["cost"]["q_stage"]
    w_pos = float(qs[0]) / (float(sc["pos"]) ** 2)
    w_vel = float(qs[1]) / (float(sc["vel"]) ** 2)
    w_sw = float(qs[2]) / (float(sc["swing"]) ** 2)
    w_swv = max(float(qs[3]) / (float(sc["swing_vel"]) ** 2), float(ham_scale) * w_sw * L / g)

    C_p = np.array([[1.0, 0.0, L, 0.0, 0.0]])
    C_v = np.array([[0.0, 1.0, 0.0, L, 0.0]])
    Q = w_pos * (C_p.T @ C_p) + w_vel * (C_v.T @ C_v) + np.diag([0.0, 0.0, w_sw, w_swv, 0.0])

    P = scipy.linalg.solve_continuous_are(A, B, Q, np.array([[R_xy]]))
    K = (B.T @ P / R_xy).reshape(-1)

    Az = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, -1.0 / tau_eff]])
    Bz = np.array([[0.0], [0.0], [1.0 / tau_eff]])
    Pz = scipy.linalg.solve_continuous_are(Az, Bz, np.diag([w_pos, w_vel, 0.0]), np.array([[R_z]]))
    Kz = (Bz.T @ Pz / R_z).reshape(-1)

    return {
        "R_xy": float(R_xy),
        "tau_eff": float(tau_eff),
        "kx": float(K[0]),
        "kv": float(K[1]),
        "kq": float(-K[2]),
        "kqd": float(-K[3]),
        "ka": float(K[4]),
        "kzp": float(Kz[0]),
        "kzv": float(Kz[1]),
        "kza": float(Kz[2]),
    }


class NominalLQRFlatnessController:
    """Exact 5-state Nominal-Model Lag-Aware LQR + Differential Flatness + Drone-Error 3D Integral.

    All feedback gains solved analytically via CARE from nominal dynamics & frozen cost weights.
    Clamps flatness reference acceleration within safe linear cone (<= 3.5 m/s^2) to prevent
    saturation on extreme out-of-envelope sprints; strictly SE(2), SO(2), and D4 symmetric.
    """

    def __init__(
        self,
        num_envs: int,
        cfg: dict,
        device: torch.device | str = "cuda:0",
        R_xy: float = 0.60,
        tau_eff: float = 0.065,
        ki_xy: float = 0.55,
        flat_accel_max: float = 3.5,
    ):
        import math

        self.num_envs = int(num_envs)
        self.cfg = cfg
        self.device = torch.device(device)
        self.dt = float(cfg["dt"])
        self.L = float(cfg["cable_length"])
        self.g = float(cfg["gravity"])
        self.flat_accel_max = float(flat_accel_max)
        self.gains = solve_nominal_slung_lqr(cfg, R_xy=R_xy, R_z=0.15, tau_eff=tau_eff)
        self.alpha_lag = 1.0 - math.exp(-self.dt / max(tau_eff, 1e-3))
        self.ki = torch.tensor([ki_xy, ki_xy, 3.2], device=self.device, dtype=torch.float32)
        self.i_lim = torch.tensor([1.5, 1.5, 1.5], device=self.device, dtype=torch.float32)

        self.e_i = torch.zeros((self.num_envs, 3), device=self.device, dtype=torch.float32)
        self.a_hat = torch.zeros((self.num_envs, 3), device=self.device, dtype=torch.float32)
        self.prev_a_ref = torch.zeros((self.num_envs, 3), device=self.device, dtype=torch.float32)
        self.has_prev = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)

    def reset(self, mask: Optional[torch.Tensor] = None) -> None:
        if mask is None:
            self.e_i.zero_()
            self.a_hat.zero_()
            self.prev_a_ref.zero_()
            self.has_prev.zero_()
        else:
            m = mask.to(self.device)
            self.e_i = torch.where(m[:, None], torch.zeros_like(self.e_i), self.e_i)
            self.a_hat = torch.where(m[:, None], torch.zeros_like(self.a_hat), self.a_hat)
            self.prev_a_ref = torch.where(m[:, None], torch.zeros_like(self.prev_a_ref), self.prev_a_ref)
            self.has_prev = torch.where(m, torch.zeros_like(self.has_prev), self.has_prev)

    @torch.no_grad()
    def compute(
        self,
        state: Dict[str, torch.Tensor],
        p_ref: torch.Tensor,
        v_ref: torch.Tensor,
        a_ref: torch.Tensor,
    ) -> torch.Tensor:
        sd = dict(state)
        sd["p_ref"] = p_ref
        sd["v_ref"] = v_ref
        sd["a_ref"] = a_ref
        if "payload_pos_obs" not in sd:
            sd["payload_pos_obs"] = sd["payload_pos"]
        if "prev_action" not in sd:
            sd["prev_action"] = torch.zeros_like(sd["drone_pos"])
        return self.act(sd)

    @torch.no_grad()
    def act(self, state: Dict[str, torch.Tensor]) -> torch.Tensor:
        pq = state["drone_pos"]
        vq = state["drone_vel"]
        q_hat = state["cable_dir"]
        q_hat_dot = state["cable_dir_rate"]
        p_ref = state["p_ref"]
        v_ref = state["v_ref"]
        a_ref = state["a_ref"]

        self.a_hat = self.a_hat + self.alpha_lag * (state["prev_action"] - self.a_hat)

        # Bound reference acceleration used for flatness tilt within safe actuator cone
        a_xy_n = a_ref[:, :2].norm(dim=-1, keepdim=True).clamp_min(1e-6)
        a_flat_xy = a_ref[:, :2] * torch.minimum(torch.ones_like(a_xy_n), self.flat_accel_max / a_xy_n)
        a_flat = torch.cat((a_flat_xy, a_ref[:, 2:3]), dim=-1)

        j_ref = torch.where(self.has_prev[:, None], (a_flat - self.prev_a_ref) / self.dt, torch.zeros_like(a_flat))
        self.prev_a_ref = a_flat.clone()
        self.has_prev.fill_(True)

        f_ref = torch.stack((a_flat[:, 0], a_flat[:, 1], a_flat[:, 2] + self.g), dim=-1)
        f_norm = f_ref.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        q_ref = -f_ref / f_norm
        q_ref_dot = -(j_ref - (j_ref * q_ref).sum(dim=-1, keepdim=True) * q_ref) / f_norm

        pq_ref = p_ref - self.L * q_ref
        vq_ref = v_ref - self.L * q_ref_dot
        ep = pq - pq_ref
        ev = vq - vq_ref
        eq = q_hat - q_ref
        eq_dot = q_hat_dot - q_ref_dot
        ea = self.a_hat - a_flat

        xy_gate = torch.exp(-2.0 * v_ref[:, :2].norm(dim=-1, keepdim=True))
        ez_load = state["payload_pos_obs"][:, 2:3] - p_ref[:, 2:3]
        inc = torch.cat((xy_gate * ep[:, :2], ez_load), dim=-1)
        self.e_i = (self.e_i + self.dt * inc).clamp(-self.i_lim, self.i_lim)

        g_ = self.gains
        a_xy = (
            a_flat[:, :2]
            - g_["kx"] * ep[:, :2]
            - g_["kv"] * ev[:, :2]
            + g_["kq"] * eq[:, :2]
            + g_["kqd"] * eq_dot[:, :2]
            - g_["ka"] * ea[:, :2]
            - self.ki[:2] * self.e_i[:, :2]
        )
        a_z = (
            a_flat[:, 2]
            - g_["kzp"] * ep[:, 2]
            - g_["kzv"] * ev[:, 2]
            - g_["kza"] * ea[:, 2]
            - self.ki[2] * self.e_i[:, 2]
        )
        return torch.cat((a_xy, a_z[:, None]), dim=-1)


def _solve_kl_tilt_weights(
    scores: torch.Tensor, kl_cap: float = 0.15, alpha_floor: float = 0.50
) -> Tuple[torch.Tensor, float]:
    """Solve exact KL-bounded tilted distribution q over training origins:
      q_i >= alpha_floor / N  and  KL(q || uniform) <= kl_cap.
    """
    n = int(scores.shape[0])
    p0 = torch.full((n,), 1.0 / max(n, 1), device=scores.device, dtype=torch.float64)
    z = scores.to(torch.float64)
    std = z.std()
    if float(std.item()) < 1e-8:
        return p0.float(), 0.0
    z = (z - z.mean()) / std
    z = z.clamp(-3.0, 4.0)

    def _q_and_kl(beta: float) -> Tuple[torch.Tensor, float]:
        q_raw = torch.softmax(beta * z, dim=0)
        q = (1.0 - alpha_floor) * q_raw + alpha_floor * p0
        q = q / q.sum()
        kl = float((q * (q.clamp_min(1e-12).log() - p0.log())).sum().item())
        return q, kl

    lo, hi = 0.0, 10.0
    q_hi, kl_hi = _q_and_kl(hi)
    if kl_hi <= kl_cap:
        return q_hi.float(), kl_hi
    for _ in range(32):
        mid = 0.5 * (lo + hi)
        _, kl_m = _q_and_kl(mid)
        if kl_m <= kl_cap:
            lo = mid
        else:
            hi = mid
    q_opt, kl_opt = _q_and_kl(lo)
    return q_opt.float(), kl_opt


def train_cross_attn_bf16(
    hist_g: torch.Tensor,
    pm_g: torch.Tensor,
    fut_g: torch.Tensor,
    s_g: torch.Tensor,
    t_g: torch.Tensor,
    fail_g: torch.Tensor,
    cu_g: torch.Tensor,
    J_g: torch.Tensor,
    ep_g: torch.Tensor,
    cfg: dict,
    device: torch.device,
    epochs: int = 300,
    seed: int = 11,
    use_d4: bool = True,
    lam_diff: float = 0.5,
    use_tilt: bool = False,
    kl_cap: float = 0.15,
    alpha_floor: float = 0.50,
    tilt_every: int = 25,
    tilt_warmup_epochs: int = 30,
) -> Tuple[CrossAttnSequenceValueNet, Dict[str, float]]:
    """Train CrossAttnSequenceValueNet in bfloat16 with D4-symmetric scaler, episode-level split,
    and optional Rel-KL-TILT (dimensionless relative regret + solvability gate + EMA + KL trust region).
    """
    L, K = hist_g.shape[1], fut_g.shape[2]
    ue = torch.unique(ep_g)
    pe = ue[torch.randperm(len(ue), generator=torch.Generator().manual_seed(seed + 77)).to(device)]
    tr_e = set(pe[: int(0.85 * len(pe))].cpu().tolist())
    m_tr = torch.tensor([int(e) in tr_e for e in ep_g.cpu().tolist()], device=device, dtype=torch.bool)
    tr_idx = m_tr.nonzero(as_tuple=False).squeeze(-1)
    va_idx = (~m_tr).nonzero(as_tuple=False).squeeze(-1)

    torch.manual_seed(seed)
    model = CrossAttnSequenceValueNet(hist_g.shape[-1], fut_g.shape[-1], L, K).to(device)
    fit_scaler_d4(
        model.scaler, hist_g[tr_idx], pm_g[tr_idx], fut_g[tr_idx], s_g[tr_idx], t_g[tr_idx],
        J_g[tr_idx] - cu_g[tr_idx], J_g[tr_idx], fail_g[tr_idx], use_d4=use_d4,
    )
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    aug_gen = torch.Generator(device=device).manual_seed(seed + 999)
    samp_gen = torch.Generator(device=device).manual_seed(seed + 2025)
    q_tilt = torch.full((len(tr_idx),), 1.0 / len(tr_idx), device=device, dtype=torch.float32)
    rho_ema = torch.zeros(len(tr_idx), device=device, dtype=torch.float32)
    has_ema = False
    # Precompute per-origin candidate scale (median - min) and solvability gate (safe_frac >= 0.25)
    jt_all = J_g[tr_idx]
    jt_min = jt_all.min(dim=-1).values
    jt_span = (jt_all.median(dim=-1).values - jt_min).clamp_min(1.0)
    solvable_gate = ((1.0 - fail_g[tr_idx].float().mean(dim=-1)) >= 0.25).float()
    last_kl = 0.0
    best_v, best_m, best_st = 1e18, {}, None

    for ep in range(epochs):
        if use_tilt and ep >= tilt_warmup_epochs and (ep - tilt_warmup_epochs) % tilt_every == 0:
            model.eval()
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                jh_tr = torch.cat(
                    [
                        model(hist_g[tr_idx[i : i + 64]], pm_g[tr_idx[i : i + 64]], fut_g[tr_idx[i : i + 64]], cu_g[tr_idx[i : i + 64]], cfg)["J_hat"].float()
                        for i in range(0, len(tr_idx), 64)
                    ],
                    dim=0,
                )
                sel_tr = jh_tr.argmin(dim=-1)
                r_tr = jt_all[torch.arange(len(sel_tr), device=device), sel_tr] - jt_min
                rho_cur = (r_tr / jt_span).clamp(0.0, 3.0) * solvable_gate
                rho_ema = (0.5 * rho_ema + 0.5 * rho_cur) if has_ema else rho_cur
                has_ema = True
                q_tilt, last_kl = _solve_kl_tilt_weights(rho_ema, kl_cap=kl_cap, alpha_floor=alpha_floor)

        model.train()
        if use_tilt and ep >= tilt_warmup_epochs:
            perm = tr_idx[torch.multinomial(q_tilt, len(tr_idx), replacement=True, generator=samp_gen)]
        else:
            perm = tr_idx[torch.randperm(len(tr_idx), device=device, generator=samp_gen)]
        for i in range(0, len(perm), 64):
            b = perm[i : i + 64]
            hb, fb = hist_g[b], fut_g[b]
            if use_d4:
                g = torch.randint(0, 8, (len(b),), device=device, generator=aug_gen)
                hb, fb = apply_d4(hb, fb, g)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                pred = model(hb, pm_g[b], fb, cu_g[b], cfg)
                loss, _ = compute_value_loss(
                    pred, s_g[b], t_g[b], fail_g[b], J_g[b], cu_g[b], model.scaler,
                    "hist_tf_decomp", lambda_diff=lam_diff, cost_weighted_cfg=cfg,
                )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

        model.eval()
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            jh = torch.cat(
                [
                    model(hist_g[va_idx[i : i + 64]], pm_g[va_idx[i : i + 64]], fut_g[va_idx[i : i + 64]], cu_g[va_idx[i : i + 64]], cfg)["J_hat"].float().cpu()
                    for i in range(0, len(va_idx), 64)
                ],
                dim=0,
            )
            jv = J_g[va_idx].cpu()
            j_best = jv.min(dim=-1).values
            sel = jh.argmin(dim=-1)
            j_sel = jv[torch.arange(len(sel)), sel]
            r_vec = j_sel - j_best
            r_sel = r_vec.mean().item()
            r_p95 = torch.quantile(r_vec, 0.95).item()
            near_opt = (r_vec <= 0.05 * j_best.clamp_min(1.0)).float().mean().item()
            if r_sel < best_v:
                best_v = r_sel
                best_m = {
                    "r_sel_mean": float(r_sel),
                    "r_sel_p95": float(r_p95),
                    "near_opt_rate": float(near_opt),
                    "last_tilt_kl": float(last_kl),
                }
                best_st = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict({k: v.to(device) for k, v in best_st.items()})
    model.eval()
    return model, best_m

