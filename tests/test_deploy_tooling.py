#!/usr/bin/env python3
"""Unit tests for SymVal deployment tooling: ONNX export/runtime, flight log parser, and safety geofence."""
from __future__ import annotations

import csv
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

from deploy.parse_flight_log import parse_and_plot
from deploy.ros2_px4_node import check_flight_envelope_guard


class TestDeployTooling(unittest.TestCase):
    def test_geofence_and_angle_guards(self):
        gf = ((-2.8, 2.8), (-2.8, 2.8), (0.35, 3.2))
        c_tilt = math.cos(math.radians(55.0))
        c_swing = math.cos(math.radians(55.0))

        # 1. Safe hover inside geofence, upright, payload straight down
        self.assertIsNone(
            check_flight_envelope_guard((0.0, 0.0, 1.2), (1.0, 0.0, 0.0, 0.0), (0.0, 0.0, 0.6), gf, c_tilt, c_swing)
        )
        # 2. Geofence violation (X > 2.8)
        v = check_flight_envelope_guard((3.0, 0.0, 1.2), (1.0, 0.0, 0.0, 0.0), (3.0, 0.0, 0.6), gf, c_tilt, c_swing)
        self.assertIsNotNone(v)
        self.assertIn("geofence", v)
        # 3. Tilt violation (70 deg roll)
        q70 = (math.cos(math.radians(35.0)), math.sin(math.radians(35.0)), 0.0, 0.0)
        v = check_flight_envelope_guard((0.0, 0.0, 1.2), q70, (0.0, 0.0, 0.6), gf, c_tilt, c_swing)
        self.assertIsNotNone(v)
        self.assertIn("tilt", v)
        # 4. Cable swing violation (70 deg swing)
        p_sw = (0.6 * math.sin(math.radians(70.0)), 0.0, 1.2 - 0.6 * math.cos(math.radians(70.0)))
        v = check_flight_envelope_guard((0.0, 0.0, 1.2), (1.0, 0.0, 0.0, 0.0), p_sw, gf, c_tilt, c_swing)
        self.assertIsNotNone(v)
        self.assertIn("swing", v)

    def test_flight_log_parser(self):
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            csv_p = tdp / "demo_flight.csv"
            with csv_p.open("w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(["t_s", "p_x", "p_y", "p_z", "ref_x", "ref_y", "ref_z", "theta_deg", "cycle_ms", "method", "task", "trial_id", "crashed"])
                for method, err_scale, sw_scale in [("LQR-Flat", 0.35, 16.0), ("SymVal", 0.14, 7.5)]:
                    for k in range(200):
                        t = k * 0.02
                        decay = math.exp(-1.5 * t)
                        w.writerow([
                            f"{t:.3f}", f"{decay * err_scale:.4f}", f"{0.5 * decay * err_scale:.4f}", "1.0",
                            "0.0", "0.0", "1.0", f"{decay * sw_scale:.2f}", "3.1", method, "HoverGust", 0, 0
                        ])
            summary = parse_and_plot(csv_p, tdp / "out", make_plot=True)
            self.assertIn("HoverGust", summary)
            self.assertLess(summary["HoverGust"]["SymVal"]["peak_ey_m"], summary["HoverGust"]["LQR-Flat"]["peak_ey_m"])
            self.assertTrue((tdp / "out" / "fig_real_flight_panels.pdf").exists())

    def test_onnx_export_and_zero_pytorch_planner(self):
        try:
            import onnx  # noqa: F401
            import onnxruntime  # noqa: F401
        except ImportError:
            self.skipTest("onnx / onnxruntime not installed in this environment")
        from deploy.export_onnx import export_symval_onnx
        from deploy.onnx_runtime import SymValONNXPlanner
        from envs.slung_load import load_slung_config

        repo = Path(__file__).resolve().parent.parent
        ckpt = repo / "runs/f330_full/ckpts/rel_tilt_seed11.pt"
        if not ckpt.exists():
            ckpt = repo / "runs/f330_full_pre_hardening/ckpts/rel_tilt_seed11.pt"
        if not ckpt.exists():
            self.skipTest("No F330 checkpoint available for ONNX test")
        cfg_p = repo / "configs/airframes/dji_f330_06m.json"
        cfg = load_slung_config(cfg_p)

        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td) / "onnx"
            rep = export_symval_onnx(ckpt, cfg_p, out_dir, benchmark=False)
            self.assertLess(rep["parity_max_abs_err_J"], 1e-3)
            self.assertLess(rep["parity_max_abs_err_pfail"], 1e-4)

            for planner_name in ("cem", "mppi", "hybrid"):
                planner = SymValONNXPlanner(out_dir, cfg, planner=planner_name, num_threads=1, seed=0)
                hist = np.zeros((1, 32, 34), dtype=np.float32)
                pm = np.zeros((1, 32), dtype=bool)
                rp = np.zeros((6, 9), dtype=np.float32)
                prev_da = np.zeros(3, dtype=np.float32)
                da, info = planner.plan(hist, pm, rp, prev_da)
                self.assertEqual(da.shape, (3,))
                self.assertTrue(np.all(np.isfinite(da)))
                self.assertLessEqual(info["J_best"], info["J_zero"] + 1e-5)


if __name__ == "__main__":
    unittest.main()
