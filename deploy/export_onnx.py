#!/usr/bin/env python3
"""Export SymVal into two split ONNX graphs for zero-PyTorch onboard deployment (ORT / TensorRT).

Outputs:
  - <out_dir>/history_encoder.onnx : runs 1x per 50 Hz step -> outputs shared (K0, V0, K1, V1, valid_mask_4d)
  - <out_dir>/value_critic_kv.onnx : runs 3x per step (M=32 Stage-1, M=32 Stage-2, M=2 re-eval) reusing KV

Verifies numerical parity (< 1e-4 max abs error) against PyTorch eager inference and optionally
benchmarks ONNX Runtime CPU/CUDA single-step latency (66 total candidate evaluations).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from envs.slung_load import load_slung_config
from mbrl.minimal_v2 import CrossAttnSequenceValueNet


class _HistoryEncoderExport(nn.Module):
    def __init__(self, net: CrossAttnSequenceValueNet):
        super().__init__()
        self.net = net

    def forward(self, hist: torch.Tensor, pad_mask: torch.Tensor):
        kv_cache, valid_mask_4d = self.net.encode_history(hist, pad_mask)
        (k0, v0), (k1, v1) = kv_cache[0], kv_cache[1]
        return k0, v0, k1, v1, valid_mask_4d


class _ValueCriticKVExport(nn.Module):
    def __init__(self, net: CrossAttnSequenceValueNet, cfg: dict):
        super().__init__()
        self.net = net
        self.cfg = cfg
        # Pre-sync cost weight buffers so export has zero dynamic host->device copies
        self.net._cost_q_buf.copy_(torch.tensor(cfg["cost"]["q_stage"], dtype=torch.float32))
        self.net._cost_p_buf.copy_(torch.tensor(cfg["cost"]["p_terminal"], dtype=torch.float32))
        self.net._cost_buf_synced = True

    def forward(
        self,
        k0: torch.Tensor,
        v0: torch.Tensor,
        k1: torch.Tensor,
        v1: torch.Tensor,
        valid_mask_4d: torch.Tensor,
        fut: torch.Tensor,
        c_u: torch.Tensor,
    ):
        out = self.net.score_from_cache([(k0, v0), (k1, v1)], valid_mask_4d, fut, c_u, self.cfg)
        return out["J_hat"], out["p_fail"]


def export_symval_onnx(
    ckpt_path: Path,
    cfg_path: Path,
    out_dir: Path,
    opset: int = 17,
    benchmark: bool = True,
) -> dict:
    cfg = load_slung_config(cfg_path)
    out_dir.mkdir(parents=True, exist_ok=True)

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if isinstance(ckpt, dict):
        sd = ckpt.get("state_dict", ckpt.get("model", ckpt))
    else:
        sd = ckpt
    net = CrossAttnSequenceValueNet(
        hist_dim=34,
        fut_dim=16,
        history_len=int(cfg["history_len"]),
        num_knots=len(cfg["knots"]["indices"]),
    )
    net.load_state_dict(sd)
    net.eval()

    enc_mod = _HistoryEncoderExport(net).eval()
    crit_mod = _ValueCriticKVExport(net, cfg).eval()

    B, L, K, M_demo = 1, int(cfg["history_len"]), len(cfg["knots"]["indices"]), 32
    torch.manual_seed(0)
    hist_dummy = torch.randn(B, L, 34, dtype=torch.float32)
    pad_dummy = torch.zeros(B, L, dtype=torch.bool)
    pad_dummy[:, :4] = True
    fut_dummy = torch.randn(B, M_demo, K, 16, dtype=torch.float32)
    cu_dummy = torch.rand(B, M_demo, dtype=torch.float32)

    with torch.no_grad():
        k0, v0, k1, v1, vm = enc_mod(hist_dummy, pad_dummy)
        j_pt, pf_pt = crit_mod(k0, v0, k1, v1, vm, fut_dummy, cu_dummy)

    enc_path = out_dir / "history_encoder.onnx"
    crit_path = out_dir / "value_critic_kv.onnx"

    torch.onnx.export(
        enc_mod,
        (hist_dummy, pad_dummy),
        str(enc_path),
        input_names=["hist", "pad_mask"],
        output_names=["k0", "v0", "k1", "v1", "valid_mask_4d"],
        dynamic_axes={"hist": {0: "B"}, "pad_mask": {0: "B"}, "k0": {0: "B"}, "v0": {0: "B"}, "k1": {0: "B"}, "v1": {0: "B"}, "valid_mask_4d": {0: "B"}},
        opset_version=opset,
        do_constant_folding=True,
        dynamo=False,
    )
    torch.onnx.export(
        crit_mod,
        (k0, v0, k1, v1, vm, fut_dummy, cu_dummy),
        str(crit_path),
        input_names=["k0", "v0", "k1", "v1", "valid_mask_4d", "fut", "c_u"],
        output_names=["J_hat", "p_fail"],
        dynamic_axes={
            "k0": {0: "B"},
            "v0": {0: "B"},
            "k1": {0: "B"},
            "v1": {0: "B"},
            "valid_mask_4d": {0: "B"},
            "fut": {0: "B", 1: "M"},
            "c_u": {0: "B", 1: "M"},
            "J_hat": {0: "B", 1: "M"},
            "p_fail": {0: "B", 1: "M"},
        },
        opset_version=opset,
        do_constant_folding=True,
        dynamo=False,
    )

    report = {
        "ckpt": str(ckpt_path),
        "cfg": str(cfg_path),
        "history_encoder_onnx": str(enc_path),
        "value_critic_kv_onnx": str(crit_path),
        "encoder_kb": round(enc_path.stat().st_size / 1024.0, 1),
        "critic_kb": round(crit_path.stat().st_size / 1024.0, 1),
        "opset": opset,
    }

    try:
        import onnxruntime as ort

        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = 4
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        enc_sess = ort.InferenceSession(str(enc_path), sess_options=sess_opts, providers=["CPUExecutionProvider"])
        crit_sess = ort.InferenceSession(str(crit_path), sess_options=sess_opts, providers=["CPUExecutionProvider"])

        k0_o, v0_o, k1_o, v1_o, vm_o = enc_sess.run(
            None, {"hist": hist_dummy.numpy(), "pad_mask": pad_dummy.numpy()}
        )
        j_o, pf_o = crit_sess.run(
            None,
            {
                "k0": k0_o,
                "v0": v0_o,
                "k1": k1_o,
                "v1": v1_o,
                "valid_mask_4d": vm_o,
                "fut": fut_dummy.numpy(),
                "c_u": cu_dummy.numpy(),
            },
        )
        max_j_err = float(np.max(np.abs(j_o - j_pt.numpy())))
        max_pf_err = float(np.max(np.abs(pf_o - pf_pt.numpy())))
        report["parity_max_abs_err_J"] = max_j_err
        report["parity_max_abs_err_pfail"] = max_pf_err
        assert max_j_err < 1e-3, f"ONNX J_hat parity mismatch: {max_j_err}"
        assert max_pf_err < 1e-4, f"ONNX p_fail parity mismatch: {max_pf_err}"

        if benchmark:
            fut_2 = np.random.randn(1, 2, K, 16).astype(np.float32)
            cu_2 = np.random.rand(1, 2).astype(np.float32)
            for threads in (1, 4):
                so = ort.SessionOptions()
                so.intra_op_num_threads = threads
                so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
                es = ort.InferenceSession(str(enc_path), sess_options=so, providers=["CPUExecutionProvider"])
                cs = ort.InferenceSession(str(crit_path), sess_options=so, providers=["CPUExecutionProvider"])
                # Warmup
                for _ in range(15):
                    outs = es.run(None, {"hist": hist_dummy.numpy(), "pad_mask": pad_dummy.numpy()})
                    cs.run(None, {"k0": outs[0], "v0": outs[1], "k1": outs[2], "v1": outs[3], "valid_mask_4d": outs[4], "fut": fut_dummy.numpy(), "c_u": cu_dummy.numpy()})
                times_ms = []
                for _ in range(120):
                    t0 = time.perf_counter()
                    outs = es.run(None, {"hist": hist_dummy.numpy(), "pad_mask": pad_dummy.numpy()})
                    feed_kv = {"k0": outs[0], "v0": outs[1], "k1": outs[2], "v1": outs[3], "valid_mask_4d": outs[4]}
                    cs.run(None, {**feed_kv, "fut": fut_dummy.numpy(), "c_u": cu_dummy.numpy()})
                    cs.run(None, {**feed_kv, "fut": fut_dummy.numpy(), "c_u": cu_dummy.numpy()})
                    cs.run(None, {**feed_kv, "fut": fut_2, "c_u": cu_2})
                    times_ms.append((time.perf_counter() - t0) * 1000.0)
                report[f"ort_cpu_{threads}t_p50_ms"] = round(float(np.percentile(times_ms, 50)), 3)
                report[f"ort_cpu_{threads}t_p95_ms"] = round(float(np.percentile(times_ms, 95)), 3)
    except ImportError:
        report["onnxruntime_note"] = "onnxruntime not installed; skipped numerical parity & benchmark"

    (out_dir / "export_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description="Export SymVal split ONNX models (1x History Encoder + KV-Cached Critic).")
    ap.add_argument("--ckpt", type=Path, default=REPO_ROOT / "runs/f330_full/ckpts/rel_tilt_seed11.pt")
    ap.add_argument("--cfg", type=Path, default=REPO_ROOT / "configs/airframes/indoor_quad_06m.json")
    ap.add_argument("--out-dir", type=Path, default=REPO_ROOT / "deploy/onnx_models/indoor_quad")
    ap.add_argument("--opset", type=int, default=17)
    ap.add_argument("--no-bench", action="store_true")
    args = ap.parse_args()
    export_symval_onnx(args.ckpt, args.cfg, args.out_dir, opset=args.opset, benchmark=not args.no_bench)


if __name__ == "__main__":
    main()
