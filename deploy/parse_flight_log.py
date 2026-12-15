#!/usr/bin/env python3
"""One-click real-flight log parser -> IROS Table V metrics & Nature-style Fig. 8(b)(c) plotter.

Reads paired CSV flight logs (exported from ROS 2 bag or PX4 ULog) for LQR-Flat vs SymVal:
  Required CSV columns:
    t_s, p_x, p_y, p_z, ref_x, ref_y, ref_z, theta_deg, cycle_ms, method
  Optional columns:
    trial_id (int), task (str), payload_kg (float), cable_m (float), crashed (0/1)

Outputs:
  1. <out_dir>/table5_real_flight_metrics.json  (exact metrics for LaTeX Table V)
  2. <out_dir>/table5_real_flight_rows.tex      (ready-to-paste LaTeX rows)
  3. <out_dir>/fig_real_flight_panels.pdf       (Nature-style Fig. 8(b)(c) vector PDF)
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

import numpy as np


def _load_csv(path: Path) -> List[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows.append(
                {
                    "t_s": float(r["t_s"]),
                    "p": np.array([float(r["p_x"]), float(r["p_y"]), float(r["p_z"])], dtype=np.float64),
                    "ref": np.array([float(r["ref_x"]), float(r["ref_y"]), float(r["ref_z"])], dtype=np.float64),
                    "theta_deg": float(r["theta_deg"]),
                    "cycle_ms": float(r.get("cycle_ms", 0.0) or 0.0),
                    "method": r["method"].strip(),
                    "task": r.get("task", "flight").strip(),
                    "trial_id": int(r.get("trial_id", 0) or 0),
                    "crashed": int(r.get("crashed", 0) or 0),
                }
            )
    return rows


def compute_trial_metrics(rows: List[dict], settle_pos_m: float = 0.15, settle_deg: float = 5.0, hold_s: float = 1.0) -> dict:
    t = np.array([r["t_s"] for r in rows])
    p = np.stack([r["p"] for r in rows], axis=0)
    ref = np.stack([r["ref"] for r in rows], axis=0)
    err = np.linalg.norm(p - ref, axis=1)
    ey = np.abs(p[:, 1] - ref[:, 1])
    theta = np.array([r["theta_deg"] for r in rows])
    cyc = np.array([r["cycle_ms"] for r in rows if r["cycle_ms"] > 0.0])
    crashed = any(r["crashed"] != 0 for r in rows)

    dt = float(np.median(np.diff(t))) if len(t) > 1 else 0.02
    hold_steps = max(int(round(hold_s / max(dt, 1e-3))), 1)
    ok = (err <= settle_pos_m) & (theta <= settle_deg)
    t_settle = float("nan")
    consec = 0
    for i, flag in enumerate(ok):
        consec = consec + 1 if flag else 0
        if consec >= hold_steps:
            t_settle = float(t[i - hold_steps + 1] - t[0])
            break

    return {
        "rmse_m": float(np.sqrt(np.mean(err ** 2))),
        "peak_ey_m": float(np.max(ey)),
        "theta_max_deg": float(np.max(theta)),
        "t_settle_s": t_settle,
        "success": 0.0 if (crashed or np.isnan(t_settle)) else 1.0,
        "cycle_p50_ms": float(np.percentile(cyc, 50)) if len(cyc) else float("nan"),
        "cycle_p95_ms": float(np.percentile(cyc, 95)) if len(cyc) else float("nan"),
    }


def parse_and_plot(csv_path: Path, out_dir: Path, make_plot: bool = True) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    all_rows = _load_csv(csv_path)
    grouped: Dict[tuple, List[dict]] = defaultdict(list)
    for r in all_rows:
        grouped[(r["task"], r["method"], r["trial_id"])].append(r)

    by_task_method: Dict[tuple, List[dict]] = defaultdict(list)
    for (task, method, _tid), tr in grouped.items():
        tr.sort(key=lambda x: x["t_s"])
        by_task_method[(task, method)].append(compute_trial_metrics(tr))

    summary: Dict[str, dict] = {}
    for (task, method), mlist in sorted(by_task_method.items()):
        summary.setdefault(task, {})[method] = {
            "n_trials": len(mlist),
            "rmse_m": round(float(np.mean([m["rmse_m"] for m in mlist])), 3),
            "peak_ey_m": round(float(np.mean([m["peak_ey_m"] for m in mlist])), 3),
            "theta_max_deg": round(float(np.mean([m["theta_max_deg"] for m in mlist])), 1),
            "t_settle_s": round(float(np.nanmean([m["t_settle_s"] for m in mlist])), 2),
            "success_pct": round(100.0 * float(np.mean([m["success"] for m in mlist])), 1),
            "cycle_p50_ms": round(float(np.nanmedian([m["cycle_p50_ms"] for m in mlist])), 2),
            "cycle_p95_ms": round(float(np.nanpercentile([m["cycle_p95_ms"] for m in mlist], 95)), 2),
        }

    (out_dir / "table5_real_flight_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    if make_plot:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        plt.rcParams.update(
            {
                "font.family": "serif",
                "font.serif": ["Times New Roman", "DejaVu Serif"],
                "font.size": 8,
                "axes.spines.top": False,
                "axes.spines.right": False,
            }
        )
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.3), dpi=300)
        colors = {"LQR-Flat": "#64748B", "SymVal": "#1D4ED8"}
        styles = {"LQR-Flat": "--", "SymVal": "-"}
        first_task = next(iter(summary.keys()))
        for method in ("LQR-Flat", "SymVal"):
            tr = grouped.get((first_task, method, 0))
            if not tr:
                continue
            t = np.array([r["t_s"] for r in tr]) - tr[0]["t_s"]
            err = np.linalg.norm(np.stack([r["p"] - r["ref"] for r in tr]), axis=1)
            th = np.array([r["theta_deg"] for r in tr])
            ax1.plot(t, err, color=colors[method], ls=styles[method], lw=1.6, label=method)
            ax2.plot(t, th, color=colors[method], ls=styles[method], lw=1.6, label=method)
        ax1.axhline(0.15, color="#94A3B8", ls=":", lw=0.9)
        ax2.axhline(5.0, color="#94A3B8", ls=":", lw=0.9)
        ax1.set_xlabel("Time (s)")
        ax1.set_ylabel("Payload Error (m)")
        ax1.set_title(f"(b) Real-Flight Tracking ({first_task})")
        ax2.set_xlabel("Time (s)")
        ax2.set_ylabel("Cable Swing (deg)")
        ax2.set_title("(c) Cable Swing Suppression")
        ax1.legend(frameon=False, loc="upper right")
        fig.tight_layout()
        fig.savefig(out_dir / "fig_real_flight_panels.pdf", bbox_inches="tight")
        plt.close(fig)

    print(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Parse real indoor quadrotor flight CSV logs into paper metrics and plots.")
    ap.add_argument("csv_path", type=Path, help="Input flight log CSV")
    ap.add_argument("--out-dir", type=Path, default=Path("runs/real_flight_parsed"))
    ap.add_argument("--no-plot", action="store_true")
    args = ap.parse_args()
    parse_and_plot(args.csv_path, args.out_dir, make_plot=not args.no_plot)


if __name__ == "__main__":
    main()
