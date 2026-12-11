#!/usr/bin/env python3
"""Validate SymVal airframe preset JSONs for physical consistency and CARE LQR Hurwitz stability."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from mbrl.minimal_v2 import solve_nominal_slung_lqr


def validate_one(path: Path) -> bool:
    cfg = json.loads(path.read_text(encoding="utf-8"))
    ref_cfg = json.loads((REPO_ROOT / "configs/slung_load.json").read_text(encoding="utf-8"))

    missing = [k for k in ref_cfg.keys() if k not in cfg]
    assert not missing, f"{path.name}: missing required keys {missing}"

    mq = float(cfg["quad_mass"])
    mp0 = float(cfg["nominal_payload_mass"])
    L = float(cfg["cable_length"])
    kc = float(cfg["cable_stiffness"])
    g = float(cfg["gravity"])
    af = cfg.get("airframe", {})
    f_max = float(af.get("max_motor_thrust_N", 5.0))
    mp_ood_max = max(cfg["mass_splits"]["ood_heavy"])

    twr_nom = (4.0 * f_max) / ((mq + mp0) * g)
    twr_max = (4.0 * f_max) / ((mq + mp_ood_max) * g)
    stretch_mm = (mp_ood_max * g / kc) * 1000.0
    hov_u = math.sqrt((mq + mp0) * g / (4.0 * f_max))

    # Check CARE LQR closed-loop Hurwitz stability on nominal linearized taut pendulum
    tau_mid = float(np.mean(af.get("motor_tau_range_s", [0.025, 0.035])))
    tau_eff = tau_mid + 0.035
    gains = solve_nominal_slung_lqr(cfg, tau_eff=tau_eff)
    mu_r = (mq + mp0) / mq
    rat = mp0 / mq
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
    K_vec = np.array([[gains["kx"], gains["kv"], -gains["kq"], -gains["kqd"], gains["ka"]]], dtype=np.float64)
    A_cl = A - B @ K_vec
    max_eig_real = float(np.max(np.real(np.linalg.eigvals(A_cl))))
    hurwitz = max_eig_real < -1e-3

    ok = (twr_max >= 1.20) and (stretch_mm <= 10.0) and hurwitz and (0.25 <= hov_u <= 0.85)
    status = "PASS" if ok else "WARN"
    print(
        f"[{status}] {path.name:26s} | m_q={mq:4.2f}kg m_p0={mp0:4.2f}kg L={L:4.2f}m | "
        f"TWR(nom/max)={twr_nom:4.2f}/{twr_max:4.2f} | hov_u={hov_u:.2f} | "
        f"stretch={stretch_mm:4.1f}mm | maxRe(eig)={max_eig_real:+.3f}"
    )
    return ok


def main() -> None:
    targets = [Path(a) for a in sys.argv[1:]] if len(sys.argv) > 1 else sorted((REPO_ROOT / "configs/airframes").glob("*.json"))
    all_ok = True
    for p in targets:
        all_ok &= validate_one(p)
    if not all_ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
