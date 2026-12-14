#!/usr/bin/env python3
"""Zero-PyTorch 50 Hz ONNX Runtime deployment planner for SymVal (Jetson / NUC / RK3588 / Pi5).

Requires ONLY `numpy` and `onnxruntime` (no PyTorch dependency on the onboard flight computer).
Executes the exact 1x History Encoder + KV-cached 2-stage search (CEM / MPPI / Hybrid) with
zero-residual anchor fallback in 66 candidate evaluations per 20 ms control cycle.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np

try:
    import onnxruntime as ort
except ImportError as exc:
    raise ImportError("onnxruntime is required for SymValONNXPlanner (`pip install onnxruntime`).") from exc


class SymValONNXPlanner:
    """PyTorch-free 2-stage rollout-free planner powered by split SymVal ONNX graphs."""

    def __init__(
        self,
        onnx_dir: str | Path,
        cfg: dict,
        planner: str = "cem",
        num_threads: int = 4,
        providers: Optional[list] = None,
        seed: int = 0,
    ):
        onnx_dir = Path(onnx_dir)
        self.cfg = cfg
        self.planner = planner.lower()
        self.rng = np.random.default_rng(seed)

        self.dt = float(cfg["dt"])
        self.H = int(cfg["knots"]["horizon"])
        self.knot_idx = np.asarray(cfg["knots"]["indices"], dtype=np.int64)
        self.K = len(self.knot_idx)
        self.t_rel = ((self.knot_idx.astype(np.float32) + 1.0) * self.dt).reshape(1, 1, self.K, 1)

        self.act_low = np.asarray(cfg["action"]["low"], dtype=np.float32)
        self.act_high = np.asarray(cfg["action"]["high"], dtype=np.float32)
        self.noise_std = np.asarray(cfg["mppi"]["noise_std"], dtype=np.float32)
        self.noise_clip = float(cfg["mppi"]["noise_clip"])
        self.w_act = float(cfg["cost"]["w_action"])
        self.w_rate = float(cfg["cost"]["w_action_rate"])

        # Build exact linear knot-to-horizon interpolation matrix [H, K]
        self.W_interp = np.zeros((self.H, self.K), dtype=np.float32)
        for h in range(self.H):
            if h <= self.knot_idx[0]:
                self.W_interp[h, 0] = 1.0
            elif h >= self.knot_idx[-1]:
                self.W_interp[h, -1] = 1.0
            else:
                j = int(np.searchsorted(self.knot_idx, h, side="right")) - 1
                t0, t1 = float(self.knot_idx[j]), float(self.knot_idx[j + 1])
                a = (float(h) - t0) / max(t1 - t0, 1e-6)
                self.W_interp[h, j] = 1.0 - a
                self.W_interp[h, j + 1] = a

        # Temporal correlation Cholesky factor over K knots
        tau_s = float(cfg["mppi"]["corr_tau_s"])
        tk = self.knot_idx.astype(np.float32) * self.dt
        cov = np.exp(-np.abs(tk[:, None] - tk[None, :]) / max(tau_s, 1e-3)) + 1e-5 * np.eye(self.K, dtype=np.float32)
        self.L_corr = np.linalg.cholesky(cov).astype(np.float32)

        so = ort.SessionOptions()
        so.intra_op_num_threads = int(num_threads)
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        provs = providers or ["CPUExecutionProvider"]
        self.enc_sess = ort.InferenceSession(str(onnx_dir / "history_encoder.onnx"), sess_options=so, providers=provs)
        self.crit_sess = ort.InferenceSession(str(onnx_dir / "value_critic_kv.onnx"), sess_options=so, providers=provs)

    def _decode_and_action_cost(self, dknots: np.ndarray, prev_da: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray]:
        """dknots: [M, K, 3] -> (dU: [M, H, 3], c_u: [1, M]), matching PyTorch compute_action_cost."""
        dU = np.einsum("hk,mkd->mhd", self.W_interp, dknots)
        dU = np.clip(dU, -self.noise_clip, self.noise_clip)
        if prev_da is None:
            prev_exp = np.zeros((dU.shape[0], 1, 3), dtype=np.float32)
        else:
            prev_exp = np.broadcast_to(prev_da.reshape(1, 1, 3), (dU.shape[0], 1, 3))
        diff = dU - np.concatenate([prev_exp, dU[:, :-1, :]], axis=1)
        c_u = (self.w_act * np.sum(dU * dU, axis=(1, 2)) + self.w_rate * np.sum(diff * diff, axis=(1, 2))) * self.dt
        return dU, c_u.astype(np.float32)[None, :]

    def _build_future_tokens(self, dknots: np.ndarray, rp_rel_yaw: np.ndarray) -> np.ndarray:
        """dknots: [M, K, 3], rp_rel_yaw: [K, 9] -> fut: [1, M, K, 16]."""
        M = dknots.shape[0]
        dk = dknots[None, :, :, :]  # [1, M, K, 3]
        z0 = np.zeros((1, M, 1, 3), dtype=np.float32)
        ddk = dk - np.concatenate([z0, dk[:, :, :-1, :]], axis=2)
        rp = np.broadcast_to(rp_rel_yaw.reshape(1, 1, self.K, 9), (1, M, self.K, 9))
        t_rel = np.broadcast_to(self.t_rel, (1, M, self.K, 1))
        return np.concatenate([dk, ddk, rp, t_rel], axis=-1).astype(np.float32)

    @staticmethod
    def _ess_weights(costs: np.ndarray, target_ess: float = 8.0) -> np.ndarray:
        c = costs - np.min(costs)
        lo, hi = 1e-3, 1e3
        for _ in range(18):
            mid = 0.5 * (lo + hi)
            w = np.exp(-np.clip(c / mid, 0.0, 60.0))
            w /= max(float(np.sum(w)), 1e-12)
            ess = 1.0 / max(float(np.sum(w * w)), 1e-12)
            if ess < target_ess:
                lo = mid
            else:
                hi = mid
        w = np.exp(-np.clip(c / hi, 0.0, 60.0))
        return (w / max(float(np.sum(w)), 1e-12)).astype(np.float32)

    def _sample_knots(self, mean: Optional[np.ndarray], std_scale: float, M: int, include_zero: bool) -> np.ndarray:
        """Antithetic temporally-correlated knot sampling matching MinimalResidualMPPI._sample_antithetic."""
        half = (M - 1) // 2
        eps_half = self.rng.standard_normal((half, self.K, 3)).astype(np.float32)
        zeros = np.zeros((1, self.K, 3), dtype=np.float32)
        if 1 + 2 * half < M:
            extra = self.rng.standard_normal((1, self.K, 3)).astype(np.float32)
            eps = np.concatenate([zeros, eps_half, -eps_half, extra], axis=0)
        else:
            eps = np.concatenate([zeros, eps_half, -eps_half], axis=0)
        corr = np.einsum("ij,mjd->mid", self.L_corr, eps)
        dk = corr * (self.noise_std[None, None, :] * std_scale)
        if mean is not None:
            dk = mean[None, :, :] + dk
        dk = np.clip(dk, -self.noise_clip, self.noise_clip)
        if include_zero:
            dk[0] = 0.0
        return dk

    def plan(
        self,
        hist: np.ndarray,
        pad_mask: np.ndarray,
        rp_rel_yaw: np.ndarray,
        prev_da: np.ndarray,
    ) -> Tuple[np.ndarray, Dict[str, float]]:
        """Run 1x History Encode + 2-stage KV-cached search (66 total evaluations).

        Args:
            hist: [1, 32, 34] float32 yaw-aligned proprioceptive history
            pad_mask: [1, 32] bool (True = padded)
            rp_rel_yaw: [6, 9] float32 yaw-aligned relative reference preview
            prev_da: [3,] float32 previous residual acceleration
        Returns:
            (da_0 [3,], info dict)
        """
        # 1. Encode history ONCE -> shared KV cache
        k0, v0, k1, v1, vm = self.enc_sess.run(None, {"hist": hist.astype(np.float32), "pad_mask": pad_mask.astype(bool)})
        kv_feed = {"k0": k0, "v0": v0, "k1": k1, "v1": v1, "valid_mask_4d": vm}

        def _score(dk: np.ndarray) -> np.ndarray:
            _, c_u = self._decode_and_action_cost(dk, prev_da=None)
            fut = self._build_future_tokens(dk, rp_rel_yaw)
            j_hat, _ = self.crit_sess.run(None, {**kv_feed, "fut": fut, "c_u": c_u})
            return j_hat[0]

        # 2. Stage 1: 32 antithetic candidates around zero anchor (index 0 = exact zero residual)
        dk1 = self._sample_knots(None, std_scale=1.0, M=32, include_zero=True)
        J1 = _score(dk1)
        J_zero = float(J1[0])

        if self.planner in ("cem", "hybrid"):
            top6 = np.argsort(J1)[:6]
            center = np.clip(np.mean(dk1[top6], axis=0), -self.noise_clip, self.noise_clip)
        else:
            w1 = self._ess_weights(J1, target_ess=8.0)
            center = np.clip(np.sum(w1[:, None, None] * dk1, axis=0), -self.noise_clip, self.noise_clip)

        # 3. Stage 2: 32 refined antithetic candidates around Stage-1 center (0.40x std, matching PyTorch)
        dk2 = self._sample_knots(center, std_scale=0.40, M=32, include_zero=False)
        J2 = _score(dk2)

        dk_all = np.concatenate([dk1, dk2], axis=0)
        J_all = np.concatenate([J1, J2], axis=0)

        if self.planner == "cem":
            top_el = np.argsort(J2)[:6]
            agg_mean = np.clip(np.mean(dk2[top_el], axis=0), -self.noise_clip, self.noise_clip)
        else:
            w_all = self._ess_weights(J_all, target_ess=8.0)
            agg_mean = np.clip(np.sum(w_all[:, None, None] * dk_all, axis=0), -self.noise_clip, self.noise_clip)

        top3 = np.argsort(J_all)[:3]
        elite3 = np.clip(np.mean(dk_all[top3], axis=0), -self.noise_clip, self.noise_clip)

        # 4. Re-score aggregated mean + Top-3 elite (2 evals -> 66 total) & apply 0-residual fallback
        dk_eval = np.stack([agg_mean, elite3], axis=0)
        J_eval = _score(dk_eval)
        best_idx = int(np.argmin(J_eval))
        J_best = float(J_eval[best_idx])

        if J_best < J_zero:
            da_0 = dk_eval[best_idx, 0].copy()
            used_fallback = 0.0
        else:
            da_0 = np.zeros(3, dtype=np.float32)
            used_fallback = 1.0
            J_best = J_zero

        return da_0, {"J_zero": J_zero, "J_best": J_best, "used_fallback": used_fallback}
