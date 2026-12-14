"""GPU-vectorized Genesis slung-load quadrotor environment (unilateral taut cable).

Independent implementation reusing quadrotor.urdf and Genesis 1.4.7 CUDA rigid solver.
No privileged payload mass or ground-truth tension enters deployment observations.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, Optional, Tuple

import torch

from mbrl.utils import rotation

_ARM_XY = 0.1414
_KM_OVER_KF = 0.02
_MAX_MOTOR_THRUST = 5.0
_MAX_RPM = 20000.0
_INERTIA = (0.02, 0.02, 0.035)


def load_slung_config(path: Optional[str | Path] = None) -> dict:
    p = (
        Path(path)
        if path is not None
        else Path(__file__).resolve().parent.parent / "configs" / "slung_load.json"
    )
    return json.loads(p.read_text(encoding="utf-8"))


def slung_reference(
    t: torch.Tensor | float,
    task_id: torch.Tensor | int,
    cfg: dict,
    batch_size: Optional[int] = None,
    device: Optional[torch.device | str] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Smooth finite-horizon payload reference (p_ref, v_ref, a_ref) with post-arrival hold."""
    if batch_size is not None:
        dev = torch.device(device) if device is not None else torch.device("cpu")
        if isinstance(t, torch.Tensor):
            t = t.to(device=dev, dtype=torch.float32)
            if t.ndim == 0:
                t = t.expand(int(batch_size)).clone()
        else:
            t = torch.full((int(batch_size),), float(t), device=dev, dtype=torch.float32)
    else:
        t = torch.as_tensor(t, dtype=torch.float32)
        if device is not None:
            t = t.to(device)
    device = t.device
    if isinstance(task_id, str):
        task_id = 0 if task_id == "straight" else 1
    if isinstance(task_id, int):
        tid = torch.full_like(t, task_id, dtype=torch.long)
    else:
        tid = torch.as_tensor(task_id, device=device, dtype=torch.long).expand_as(t)

    # Task 0: straight minimum-jerk
    c0 = cfg["tasks"]["straight"]
    p0_0 = torch.tensor(c0["start_payload"], device=device, dtype=torch.float32)
    pg_0 = torch.tensor(c0["goal_payload"], device=device, dtype=torch.float32)
    T0 = float(c0["move_duration_s"])
    tau0 = (t / T0).clamp(0.0, 1.0)
    s0 = tau0**3 * (10.0 - 15.0 * tau0 + 6.0 * tau0**2)
    ds0 = (30.0 * tau0**2 - 60.0 * tau0**3 + 30.0 * tau0**4) / T0
    dds0 = (60.0 * tau0 - 180.0 * tau0**2 + 120.0 * tau0**3) / (T0 * T0)
    active0 = (t <= T0).float()
    ds0 = ds0 * active0
    dds0 = dds0 * active0
    dp0 = pg_0 - p0_0
    p_str = p0_0 + s0[..., None] * dp0
    v_str = ds0[..., None] * dp0
    a_str = dds0[..., None] * dp0

    # Task 1: smooth quadratic Bezier + minimum-jerk timing
    c1 = cfg["tasks"]["turn"]
    b0 = torch.tensor(c1["start_payload"], device=device, dtype=torch.float32)
    b1 = torch.tensor(c1["corner_payload"], device=device, dtype=torch.float32)
    b2 = torch.tensor(c1["goal_payload"], device=device, dtype=torch.float32)
    T1 = float(c1["move_duration_s"])
    tau1 = (t / T1).clamp(0.0, 1.0)
    s1 = tau1**3 * (10.0 - 15.0 * tau1 + 6.0 * tau1**2)
    ds1 = (30.0 * tau1**2 - 60.0 * tau1**3 + 30.0 * tau1**4) / T1
    dds1 = (60.0 * tau1 - 180.0 * tau1**2 + 120.0 * tau1**3) / (T1 * T1)
    active1 = (t <= T1).float()
    ds1 = ds1 * active1
    dds1 = dds1 * active1

    om = 1.0 - s1
    p_trn = (om * om)[..., None] * b0 + (2.0 * om * s1)[..., None] * b1 + (s1 * s1)[..., None] * b2
    dB = (2.0 * om)[..., None] * (b1 - b0) + (2.0 * s1)[..., None] * (b2 - b1)
    ddB = 2.0 * (b2 - 2.0 * b1 + b0)
    v_trn = ds1[..., None] * dB
    a_trn = dds1[..., None] * dB + (ds1 * ds1)[..., None] * ddB

    is_turn = (tid == 1)[..., None]
    p_ref = torch.where(is_turn, p_trn, p_str)
    v_ref = torch.where(is_turn, v_trn, v_str)
    a_ref = torch.where(is_turn, a_trn, a_str)
    return p_ref, v_ref, a_ref


def swing_metrics_from_cable(
    cable_dir: torch.Tensor, cable_dir_rate: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute swing angle theta (rad) from -z and swing angular speed ||q_hat x q_hat_dot||."""
    cos_th = (-cable_dir[..., 2]).clamp(-1.0, 1.0)
    theta = torch.acos(cos_th)
    omega_sw = torch.linalg.cross(cable_dir, cable_dir_rate, dim=-1).norm(dim=-1)
    return theta, omega_sw


def sample_payload_masses(
    num_envs: int, split: str, cfg: dict, device: torch.device, generator: Optional[torch.Generator] = None
) -> torch.Tensor:
    """Sample per-environment payload masses from frozen train / holdout / OOD splits."""
    ms = cfg["mass_splits"]
    if split == "train":
        ranges = ms["train_ranges"]
        lens = torch.tensor([r[1] - r[0] for r in ranges], device=device, dtype=torch.float32)
        probs = lens / lens.sum()
        idx = torch.multinomial(probs, num_envs, replacement=True, generator=generator)
        u = torch.rand(num_envs, device=device, generator=generator)
        lo = torch.tensor([r[0] for r in ranges], device=device, dtype=torch.float32)[idx]
        hi = torch.tensor([r[1] for r in ranges], device=device, dtype=torch.float32)[idx]
        return lo + u * (hi - lo)
    if split == "holdout":
        pts = torch.tensor(ms["holdout_points"], device=device, dtype=torch.float32)
        idx = torch.arange(num_envs, device=device) % len(pts)
        return pts[idx]
    if split == "ood_light":
        lo, hi = ms["ood_light"]
        return torch.linspace(lo, hi, num_envs, device=device, dtype=torch.float32)
    if split == "ood_heavy":
        lo, hi = ms["ood_heavy"]
        return torch.linspace(lo, hi, num_envs, device=device, dtype=torch.float32)
    if split == "ood_all":
        pts = torch.tensor(ms["ood_light"] + ms["ood_heavy"], device=device, dtype=torch.float32)
        idx = torch.arange(num_envs, device=device) % len(pts)
        return pts[idx]
    if split == "nominal":
        return torch.full((num_envs,), float(cfg["nominal_payload_mass"]), device=device, dtype=torch.float32)
    raise ValueError(f"Unknown mass split: {split}")


class SlungLoadGenesisBackend:
    """Genesis 1.4.7 CUDA rigid-body backend: Drone + point-mass Sphere + unilateral cable."""

    _gs_initialized = False

    def __init__(self, num_envs: int, cfg: dict, device: torch.device):
        if device.type != "cuda" or not torch.cuda.is_available():
            raise RuntimeError("SlungLoadGenesisBackend requires CUDA; no CPU fallback.")
        import genesis as gs

        if not getattr(gs, "_initialized", False):
            gs.init(backend=gs.gpu, logging_level="warning")
        SlungLoadGenesisBackend._gs_initialized = True
        if torch.device(gs.device) != device:
            raise RuntimeError(f"Genesis device {gs.device} != PyTorch device {device}")

        self.num_envs = num_envs
        self.device = device
        self.dt = float(cfg["dt"])
        self.substeps = int(cfg["substeps"])
        self.dt_phys = self.dt / self.substeps
        self.cable_length = float(cfg["cable_length"])
        self.k_c = float(cfg["cable_stiffness"])
        self.c_c = float(cfg["cable_damping"])
        self.g = float(cfg["gravity"])

        self.scene = gs.Scene(
            sim_options=gs.options.SimOptions(dt=self.dt_phys, gravity=(0.0, 0.0, -self.g)),
            rigid_options=gs.options.RigidOptions(enable_collision=False, batch_links_info=True),
            show_viewer=False,
        )
        af = cfg.get("airframe", {})
        urdf_name = str(af.get("urdf", "quadrotor.urdf"))
        self.drone = self.scene.add_entity(
            gs.morphs.Drone(
                file=str(Path(__file__).with_name(urdf_name)),
                model="CF2X",
                propellers_spin=(1, -1, 1, -1),
                default_base_ang_damping_scale=0.0,
            )
        )
        self.payload = self.scene.add_entity(
            gs.morphs.Sphere(radius=0.04, pos=(0.0, 0.0, 1.0), fixed=False, collision=False)
        )
        self.scene.build(n_envs=num_envs)
        self._all_envs_idx = list(range(num_envs))

        # Precompute allocation inverse B_inv for X-quad matching URDF
        d = float(af.get("arm_xy_m", _ARM_XY))
        c = float(af.get("km_over_kf", _KM_OVER_KF))
        self.max_motor_thrust = float(af.get("max_motor_thrust_N", _MAX_MOTOR_THRUST))
        B = torch.tensor(
            [
                [1.0, 1.0, 1.0, 1.0],
                [d, d, -d, -d],
                [-d, d, d, -d],
                [c, -c, c, -c],
            ],
            device=device,
            dtype=torch.float32,
        )
        self.B_inv = torch.linalg.inv(B)
        self.inertia = torch.tensor(af.get("inertia_diag", _INERTIA), device=device, dtype=torch.float32)
        self.att_kR = torch.tensor(af.get("att_kR", [1.8, 1.8, 0.5]), device=device, dtype=torch.float32)
        self.att_kW = torch.tensor(af.get("att_kW", [0.32, 0.32, 0.14]), device=device, dtype=torch.float32)

    def set_payload_mass(self, masses: torch.Tensor) -> None:
        self.payload.set_links_mass(masses[:, None], links_idx_local=[0], envs_idx=self._all_envs_idx)

    def get_payload_mass(self) -> torch.Tensor:
        return self.payload.get_links_mass(links_idx_local=[0]).squeeze(-1)

    def get_rigid_state(self) -> Dict[str, torch.Tensor]:
        return {
            "drone_pos": self.drone.get_pos().clone(),
            "drone_quat": self.drone.get_quat().clone(),
            "drone_dofs_vel": self.drone.get_dofs_velocity().clone(),
            "payload_pos": self.payload.get_pos().clone(),
            "payload_quat": self.payload.get_quat().clone(),
            "payload_dofs_vel": self.payload.get_dofs_velocity().clone(),
        }

    def set_rigid_state(self, state: Dict[str, torch.Tensor], mask: Optional[torch.Tensor] = None) -> None:
        if mask is None:
            self.drone.set_pos(state["drone_pos"], zero_velocity=False)
            self.drone.set_quat(state["drone_quat"], zero_velocity=False)
            self.drone.set_dofs_velocity(state["drone_dofs_vel"])
            self.payload.set_pos(state["payload_pos"], zero_velocity=False)
            self.payload.set_quat(state["payload_quat"], zero_velocity=False)
            self.payload.set_dofs_velocity(state["payload_dofs_vel"])
            return
        m = mask[:, None]
        self.drone.set_pos(torch.where(m, state["drone_pos"], self.drone.get_pos()), zero_velocity=False)
        self.drone.set_quat(torch.where(m, state["drone_quat"], self.drone.get_quat()), zero_velocity=False)
        self.drone.set_dofs_velocity(
            torch.where(m, state["drone_dofs_vel"], self.drone.get_dofs_velocity())
        )
        self.payload.set_pos(torch.where(m, state["payload_pos"], self.payload.get_pos()), zero_velocity=False)
        self.payload.set_quat(torch.where(m, state["payload_quat"], self.payload.get_quat()), zero_velocity=False)
        self.payload.set_dofs_velocity(
            torch.where(m, state["payload_dofs_vel"], self.payload.get_dofs_velocity())
        )

    def step_substeps(self, rpm: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Advance physics by `substeps` with unilateral Kelvin-Voigt cable force."""
        t_min = torch.full((self.num_envs,), 1e9, device=self.device)
        t_sum = torch.zeros((self.num_envs,), device=self.device)
        r_max = torch.zeros((self.num_envs,), device=self.device)
        L = self.cable_length
        for _ in range(self.substeps):
            pq = self.drone.get_pos()
            vq = self.drone.get_vel()
            pp = self.payload.get_pos()
            vp = self.payload.get_vel()
            d = pp - pq
            r = d.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            q_hat = d / r
            r_dot = ((vp - vq) * q_hat).sum(dim=-1, keepdim=True)
            stretch = (r - L).clamp_min(0.0)
            taut = (r > L).float()
            T = taut * (self.k_c * stretch + self.c_c * r_dot).clamp_min(0.0)
            F_p = -T * q_hat
            F_q = T * q_hat
            self.drone.apply_links_external_wrench(force=F_q, links_idx_local=[0])
            self.payload.apply_links_external_wrench(force=F_p, links_idx_local=[0])
            self.drone.set_propellers_rpm(rpm)
            self.scene.step()
            T_s = T.squeeze(-1)
            t_min = torch.minimum(t_min, T_s)
            t_sum = t_sum + T_s
            r_max = torch.maximum(r_max, r.squeeze(-1))
        return t_min, t_sum / self.substeps, r_max


class SlungLoadEnv:
    """GPU-vectorized slung-load transport & settle environment (50 Hz control, 400 Hz physics)."""

    obs_dim = 33
    action_dim = 3

    def __init__(
        self,
        cfg: Optional[dict] = None,
        num_envs: int = 64,
        device: str = "cuda:0",
        mass_split: str = "train",
        task_mode: str = "straight",
        auto_reset: bool = False,
        seed: int = 0,
    ):
        self.cfg = cfg if cfg is not None else load_slung_config()
        self.num_envs = int(num_envs)
        self.device = torch.device(device)
        if self.device.type == "cuda" and self.device.index is None:
            self.device = torch.device("cuda", torch.cuda.current_device())
        self.mass_split = mass_split
        self.task_mode = task_mode
        self.auto_reset = auto_reset
        self.dt = float(self.cfg["dt"])
        self.L = float(self.cfg["cable_length"])
        self.g = float(self.cfg["gravity"])
        self.m_nom = float(self.cfg["quad_mass"]) + float(self.cfg["nominal_payload_mass"])

        self.act_low = torch.tensor(self.cfg["action"]["low"], device=self.device, dtype=torch.float32)
        self.act_high = torch.tensor(self.cfg["action"]["high"], device=self.device, dtype=torch.float32)
        self.act_max_delta = float(self.cfg["action"]["max_delta_per_step"])
        self.motor_max_delta = float(self.cfg["action"]["motor_max_delta_per_step"])

        self.generator = torch.Generator(device=self.device).manual_seed(seed)
        self.backend = SlungLoadGenesisBackend(self.num_envs, self.cfg, self.device)

        self.payload_mass = torch.full((self.num_envs,), float(self.cfg["nominal_payload_mass"]), device=self.device)
        self.task_id = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)
        self.max_steps = torch.full(
            (self.num_envs,), int(self.cfg["tasks"]["straight"]["episode_steps"]), device=self.device, dtype=torch.long
        )
        self.step_buf = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)
        self.motors = torch.full((self.num_envs, 4), math.sqrt(self.m_nom * self.g / 20.0), device=self.device)
        self.prev_action = torch.zeros((self.num_envs, 3), device=self.device)
        self.active = torch.ones(self.num_envs, device=self.device, dtype=torch.bool)
        self.failed = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
        self.hold_steps = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)
        self.arrived = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
        self.arrival_step = torch.full((self.num_envs,), -1, device=self.device, dtype=torch.long)
        self.settled = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
        self.settle_step = torch.full((self.num_envs,), -1, device=self.device, dtype=torch.long)
        self.slack_consec = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)
        self.slack_total = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)
        self.slack_events = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)
        self.in_slack_event = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
        self.last_tension = torch.zeros(self.num_envs, device=self.device)
        self.last_cable_len = torch.full((self.num_envs,), self.L, device=self.device)
        self.last_motor_sat = torch.zeros(self.num_envs, device=self.device)
        self.fixed_yaw_rad: float = 0.0
        af_cfg = cfg.get("airframe", {})
        self.kp_att = torch.tensor(af_cfg.get("kp_att", [6.5, 6.5, 3.0]), device=self.device, dtype=torch.float32)
        self.max_body_rate = float(af_cfg.get("max_body_rate_rps", 6.0))

        self.reset()

    def _assign_tasks(self, mask: torch.Tensor) -> None:
        if self.task_mode == "straight":
            tid = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)
        elif self.task_mode == "turn":
            tid = torch.ones(self.num_envs, device=self.device, dtype=torch.long)
        elif self.task_mode == "mixed":
            tid = torch.arange(self.num_envs, device=self.device, dtype=torch.long) % 2
        else:
            raise ValueError(f"Unknown task_mode: {self.task_mode}")
        self.task_id = torch.where(mask, tid, self.task_id)
        ms0 = int(self.cfg["tasks"]["straight"]["episode_steps"])
        ms1 = int(self.cfg["tasks"]["turn"]["episode_steps"])
        self.max_steps = torch.where(self.task_id == 1, ms1, ms0)

    def reset(
        self,
        mask: Optional[torch.Tensor] = None,
        masses: Optional[torch.Tensor] = None,
        init_pos_noise: float = 0.0,
    ) -> torch.Tensor:
        if mask is None:
            mask = torch.ones(self.num_envs, device=self.device, dtype=torch.bool)
        else:
            mask = mask.to(device=self.device, dtype=torch.bool)
        if not mask.any():
            return self.get_observations()

        self._assign_tasks(mask)
        if masses is not None:
            new_m = masses.to(device=self.device, dtype=torch.float32)
        else:
            new_m = sample_payload_masses(self.num_envs, self.mass_split, self.cfg, self.device, self.generator)
        self.payload_mass = torch.where(mask, new_m, self.payload_mass)
        self.backend.set_payload_mass(self.payload_mass)

        p_start = torch.tensor(self.cfg["tasks"]["straight"]["start_payload"], device=self.device, dtype=torch.float32)
        stretch0 = (self.payload_mass * self.g) / float(self.cfg["cable_stiffness"])
        pp0 = p_start[None, :].repeat(self.num_envs, 1)
        if init_pos_noise > 0.0:
            noise = (
                torch.rand((self.num_envs, 3), device=self.device, generator=self.generator) * 2.0 - 1.0
            ) * init_pos_noise
            noise[:, 2] *= 0.3
            pp0 = pp0 + noise
        pq0 = pp0.clone()
        pq0[:, 2] = pp0[:, 2] + self.L + stretch0
        q0 = torch.tensor([1.0, 0.0, 0.0, 0.0], device=self.device).repeat(self.num_envs, 1)
        zvel = torch.zeros((self.num_envs, 6), device=self.device)
        rigid = {
            "drone_pos": pq0,
            "drone_quat": q0,
            "drone_dofs_vel": zvel,
            "payload_pos": pp0,
            "payload_quat": q0,
            "payload_dofs_vel": zvel,
        }
        self.backend.set_rigid_state(rigid, mask=mask)

        u_hov_nom = math.sqrt(self.m_nom * self.g / (4.0 * self.backend.max_motor_thrust))
        self.motors = torch.where(mask[:, None], torch.full_like(self.motors, u_hov_nom), self.motors)
        self.prev_action = torch.where(mask[:, None], torch.zeros_like(self.prev_action), self.prev_action)
        self.step_buf = torch.where(mask, torch.zeros_like(self.step_buf), self.step_buf)
        self.active = torch.where(mask, torch.ones_like(self.active), self.active)
        self.failed = torch.where(mask, torch.zeros_like(self.failed), self.failed)
        self.hold_steps = torch.where(mask, torch.zeros_like(self.hold_steps), self.hold_steps)
        self.arrived = torch.where(mask, torch.zeros_like(self.arrived), self.arrived)
        self.arrival_step = torch.where(mask, torch.full_like(self.arrival_step, -1), self.arrival_step)
        self.settled = torch.where(mask, torch.zeros_like(self.settled), self.settled)
        self.settle_step = torch.where(mask, torch.full_like(self.settle_step, -1), self.settle_step)
        self.slack_consec = torch.where(mask, torch.zeros_like(self.slack_consec), self.slack_consec)
        self.slack_total = torch.where(mask, torch.zeros_like(self.slack_total), self.slack_total)
        self.slack_events = torch.where(mask, torch.zeros_like(self.slack_events), self.slack_events)
        self.in_slack_event = torch.where(mask, torch.zeros_like(self.in_slack_event), self.in_slack_event)
        self.last_tension = torch.where(mask, self.payload_mass * self.g, self.last_tension)
        self.last_cable_len = torch.where(mask, self.L + stretch0, self.last_cable_len)
        self.last_motor_sat = torch.where(mask, torch.zeros_like(self.last_motor_sat), self.last_motor_sat)
        return self.get_observations()

    def get_full_state(self) -> Dict[str, torch.Tensor]:
        st = self.backend.get_rigid_state()
        st.update(
            {
                "payload_mass": self.payload_mass.clone(),
                "task_id": self.task_id.clone(),
                "max_steps": self.max_steps.clone(),
                "step_buf": self.step_buf.clone(),
                "motors": self.motors.clone(),
                "prev_action": self.prev_action.clone(),
                "active": self.active.clone(),
                "failed": self.failed.clone(),
                "hold_steps": self.hold_steps.clone(),
                "arrived": self.arrived.clone(),
                "arrival_step": self.arrival_step.clone(),
                "settled": self.settled.clone(),
            "success": self.settled.clone(),
                "settle_step": self.settle_step.clone(),
                "slack_consec": self.slack_consec.clone(),
                "slack_total": self.slack_total.clone(),
                "slack_events": self.slack_events.clone(),
                "in_slack_event": self.in_slack_event.clone(),
                "last_tension": self.last_tension.clone(),
                "last_cable_len": self.last_cable_len.clone(),
                "last_motor_sat": self.last_motor_sat.clone(),
            }
        )
        return st

    def set_full_state(self, state: Dict[str, torch.Tensor]) -> None:
        self.payload_mass = state["payload_mass"].clone()
        self.backend.set_payload_mass(self.payload_mass)
        self.backend.set_rigid_state(state, mask=None)
        self.task_id = state["task_id"].clone()
        self.max_steps = state["max_steps"].clone()
        self.step_buf = state["step_buf"].clone()
        self.motors = state["motors"].clone()
        self.prev_action = state["prev_action"].clone()
        self.active = state["active"].clone()
        self.failed = state["failed"].clone()
        self.hold_steps = state["hold_steps"].clone()
        self.arrived = state["arrived"].clone()
        self.arrival_step = state["arrival_step"].clone()
        self.settled = state["settled"].clone()
        self.settle_step = state["settle_step"].clone()
        self.slack_consec = state["slack_consec"].clone()
        self.slack_total = state["slack_total"].clone()
        self.slack_events = state["slack_events"].clone()
        self.in_slack_event = state["in_slack_event"].clone()
        self.last_tension = state["last_tension"].clone()
        self.last_cable_len = state["last_cable_len"].clone()
        self.last_motor_sat = state["last_motor_sat"].clone()

    def _compute_body_rate_setpoint(self, a_cmd: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """50 Hz outer flatness -> (T_d [N], omega_des [N, 3] in body FLU) matching real PX4 Body-Rate + Thrust."""
        q = self.backend.drone.get_quat()
        R = rotation(q)

        F_d = self.m_nom * torch.stack(
            (a_cmd[:, 0], a_cmd[:, 1], a_cmd[:, 2] + self.g), dim=-1
        )
        F_dz = F_d[:, 2].clamp_min(0.25 * self.m_nom * self.g)
        F_xy = F_d[:, :2]
        xy_norm = F_xy.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        max_xy = F_dz[:, None] * 1.0
        scale = torch.minimum(torch.ones_like(xy_norm), max_xy / xy_norm)
        F_d = torch.cat((F_xy * scale, F_dz[:, None]), dim=-1)

        b3 = R[:, :, 2]
        f_max_tot = 4.0 * self.backend.max_motor_thrust * 0.98
        T_d = (F_d * b3).sum(dim=-1).clamp(0.25 * self.m_nom * self.g, f_max_tot)

        b3d = F_d / F_d.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        b1c = torch.zeros_like(b3d)
        b1c[:, 0] = math.cos(self.fixed_yaw_rad)
        b1c[:, 1] = math.sin(self.fixed_yaw_rad)
        b2d = torch.linalg.cross(b3d, b1c, dim=-1)
        b2d = b2d / b2d.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        b1d = torch.linalg.cross(b2d, b3d, dim=-1)
        R_d = torch.stack((b1d, b2d, b3d), dim=-1)

        err_mat = 0.5 * (R_d.transpose(-1, -2) @ R - R.transpose(-1, -2) @ R_d)
        e_R = torch.stack((err_mat[:, 2, 1], err_mat[:, 0, 2], err_mat[:, 1, 0]), dim=-1)
        omega_des = (-self.kp_att * e_R).clamp(-self.max_body_rate, self.max_body_rate)
        return T_d, omega_des

    def _inner_rate_mixer_400hz(
        self,
        T_d: torch.Tensor,
        omega_des: torch.Tensor,
        R: torch.Tensor,
        omega_w: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """400 Hz Pixhawk native body-rate controller + X-mixer tracking held 50 Hz (T_d, omega_des)."""
        omega_b = (R.transpose(-1, -2) @ omega_w[..., None]).squeeze(-1)
        kW = self.backend.att_kW
        tau_d = kW * (omega_des - omega_b) + torch.linalg.cross(
            omega_b, self.backend.inertia * omega_b, dim=-1
        )
        wrench = torch.cat((T_d[:, None], tau_d), dim=-1)
        f_motor = (self.backend.B_inv @ wrench[..., None]).squeeze(-1)
        f_lim = self.backend.max_motor_thrust
        sat_flag = ((f_motor <= 0.02) | (f_motor >= f_lim - 0.02)).float().mean(dim=-1)
        u_raw = (f_motor.clamp(0.0, f_lim) / f_lim).sqrt()
        return u_raw, sat_flag

    def _inner_attitude_mixer(self, a_cmd: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Single-tick SO(3) wrapper retained for backwards compatibility."""
        T_d, omega_des = self._compute_body_rate_setpoint(a_cmd)
        R = rotation(self.backend.drone.get_quat())
        omega_w = self.backend.drone.get_ang()
        u_raw, sat_flag = self._inner_rate_mixer_400hz(T_d, omega_des, R, omega_w)
        lo = (self.motors - self.motor_max_delta).clamp(0.0, 1.0)
        hi = (self.motors + self.motor_max_delta).clamp(0.0, 1.0)
        return u_raw.clamp(lo, hi), sat_flag

    def get_state_dict(self) -> Dict[str, torch.Tensor]:
        pq = self.backend.drone.get_pos()
        vq = self.backend.drone.get_vel()
        q = self.backend.drone.get_quat()
        R = rotation(q)
        omega_b = (R.transpose(-1, -2) @ self.backend.drone.get_ang()[..., None]).squeeze(-1)
        pp = self.backend.payload.get_pos()
        vp = self.backend.payload.get_vel()

        d = pp - pq
        r = d.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        q_hat = d / r
        dv = vp - vq
        q_hat_dot = (dv - (dv * q_hat).sum(dim=-1, keepdim=True) * q_hat) / self.L

        pp_obs = pq + self.L * q_hat
        vp_obs = vq + self.L * q_hat_dot

        t = self.step_buf.float() * self.dt
        p_ref, v_ref, a_ref = slung_reference(t, self.task_id, self.cfg)
        theta, omega_sw = swing_metrics_from_cable(q_hat, q_hat_dot)
        return {
            "drone_pos": pq,
            "drone_vel": vq,
            "drone_quat": q,
            "drone_R": R,
            "drone_omega_body": omega_b,
            "payload_pos": pp,
            "payload_vel": vp,
            "payload_pos_obs": pp_obs,
            "payload_vel_obs": vp_obs,
            "cable_dir": q_hat,
            "cable_dir_rate": q_hat_dot,
            "cable_len": r.squeeze(-1),
            "swing_angle": theta,
            "swing_vel": omega_sw,
            "p_ref": p_ref,
            "v_ref": v_ref,
            "a_ref": a_ref,
            "prev_action": self.prev_action,
            "tension": self.last_tension,
        }

    def get_observations(self) -> torch.Tensor:
        """Strictly observable 33-D tensor; payload_mass and ground-truth tension excluded."""
        s = self.get_state_dict()
        rot6d = s["drone_R"][:, :, :2].reshape(self.num_envs, 6)
        return torch.cat(
            (
                s["drone_pos"],
                s["drone_vel"],
                rot6d,
                s["drone_omega_body"],
                s["cable_dir"],
                s["cable_dir_rate"],
                s["payload_pos_obs"] - s["p_ref"],
                s["payload_vel_obs"] - s["v_ref"],
                s["a_ref"],
                s["prev_action"],
            ),
            dim=-1,
        )

    def get_ref_preview(self, knot_offsets: torch.Tensor) -> torch.Tensor:
        """Return known future reference preview [N, K, 9] = (p_ref, v_ref, a_ref)."""
        t_cur = self.step_buf.float() * self.dt
        t_fut = t_cur[:, None] + (knot_offsets.to(self.device).float()[None, :] + 1.0) * self.dt
        tid = self.task_id[:, None].expand_as(t_fut)
        p_r, v_r, a_r = slung_reference(t_fut, tid, self.cfg)
        return torch.cat((p_r, v_r, a_r), dim=-1)

    @torch.no_grad()
    def step(self, action: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        """Execute one 50 Hz control step (action: [N, 3] desired acceleration command)."""
        if action.shape != (self.num_envs, 3) or action.device != self.device:
            raise ValueError(f"Expected action [{self.num_envs}, 3] on {self.device}")
        active_before = self.active.clone()
        finite_act = torch.isfinite(action).all(dim=-1)
        a_clean = torch.nan_to_num(action, nan=0.0, posinf=0.0, neginf=0.0)
        lo = torch.maximum(self.act_low, self.prev_action - self.act_max_delta)
        hi = torch.minimum(self.act_high, self.prev_action + self.act_max_delta)
        a_exec = a_clean.clamp(lo, hi)

        u_motor, sat_flag = self._inner_attitude_mixer(a_exec)
        u_motor = torch.where(active_before[:, None], u_motor, torch.zeros_like(u_motor))
        self.motors = torch.where(active_before[:, None], u_motor, self.motors)
        rpm = _MAX_RPM * u_motor

        t_min, t_mean, r_max = self.backend.step_substeps(rpm)
        self.last_tension = torch.where(active_before, t_mean, self.last_tension)
        self.last_cable_len = torch.where(active_before, r_max, self.last_cable_len)
        self.last_motor_sat = torch.where(active_before, sat_flag, self.last_motor_sat)

        self.step_buf = self.step_buf + active_before.long()
        self.prev_action = torch.where(active_before[:, None], a_exec, self.prev_action)

        s = self.get_state_dict()
        acc_cfg = self.cfg["acceptance"]

        is_slack_step = active_before & (t_min < float(acc_cfg["slack_tension_ratio"]) * self.payload_mass * self.g)
        self.slack_consec = torch.where(is_slack_step, self.slack_consec + 1, torch.zeros_like(self.slack_consec))
        self.slack_total = self.slack_total + is_slack_step.long()
        enter_event = (~self.in_slack_event) & (self.slack_consec >= int(acc_cfg["slack_min_consec_steps"]))
        self.slack_events = self.slack_events + enter_event.long()
        self.in_slack_event = torch.where(
            is_slack_step, self.in_slack_event | enter_event, torch.zeros_like(self.in_slack_event)
        )
        severe_slack = (
            (self.slack_consec >= int(acc_cfg["severe_slack_single_steps"]))
            | (self.slack_total >= int(acc_cfg["severe_slack_total_steps"]))
            | (self.slack_events > int(acc_cfg["severe_slack_max_events"]))
        )

        tilt = torch.acos(s["drone_R"][:, 2, 2].clamp(-1.0, 1.0))
        omega_norm = s["drone_omega_body"].norm(dim=-1)
        pos_err_vec = s["payload_pos"] - s["p_ref"]
        corridor_fail = pos_err_vec[:, :2].norm(dim=-1) > float(acc_cfg["corridor_xy_margin_m"])
        z_fail = (
            (s["drone_pos"][:, 2] < float(acc_cfg["z_drone_min_m"]))
            | (s["drone_pos"][:, 2] > float(acc_cfg["z_drone_max_m"]))
            | (s["payload_pos"][:, 2] < float(acc_cfg["z_payload_min_m"]))
        )
        nonfinite = ~(
            torch.isfinite(s["drone_pos"]).all(dim=-1)
            & torch.isfinite(s["payload_pos"]).all(dim=-1)
            & torch.isfinite(s["drone_vel"]).all(dim=-1)
            & torch.isfinite(s["payload_vel"]).all(dim=-1)
            & finite_act
        )
        step_fail = active_before & (
            nonfinite
            | (tilt > float(acc_cfg["max_tilt_rad"]))
            | (omega_norm > float(acc_cfg["max_omega_rps"]))
            | z_fail
            | corridor_fail
            | severe_slack
        )
        self.failed = self.failed | step_fail

        t_goal = torch.full((self.num_envs,), 100.0, device=self.device)
        p_goal, _, _ = slung_reference(t_goal, self.task_id, self.cfg)
        goal_pos_err = (s["payload_pos"] - p_goal).norm(dim=-1)
        goal_vel_norm = s["payload_vel"].norm(dim=-1)

        just_arrived = active_before & (~self.arrived) & (goal_pos_err <= float(acc_cfg["arrival_pos_m"]))
        self.arrived = self.arrived | just_arrived
        self.arrival_step = torch.where(just_arrived, self.step_buf, self.arrival_step)

        in_settle = (
            active_before
            & (~self.failed)
            & (goal_pos_err <= float(acc_cfg["settle_pos_m"]))
            & (goal_vel_norm <= float(acc_cfg["settle_vel_mps"]))
            & (s["swing_angle"] <= float(acc_cfg["settle_swing_rad"]))
            & (s["swing_vel"] <= float(acc_cfg["settle_swing_vel_rps"]))
        )
        self.hold_steps = torch.where(in_settle, self.hold_steps + 1, torch.zeros_like(self.hold_steps))
        just_settled = (~self.settled) & (self.hold_steps >= int(acc_cfg["hold_steps"]))
        self.settled = self.settled | just_settled
        self.settle_step = torch.where(
            just_settled, self.step_buf - int(acc_cfg["hold_steps"]) + 1, self.settle_step
        )

        timeout = active_before & (self.step_buf >= self.max_steps)
        done = active_before & (step_fail | timeout)
        self.active = self.active & (~done)

        info = {
            "executed": active_before,
            "action_exec": a_exec,
            "motor_sat": sat_flag,
            "tension_min": t_min,
            "tension_mean": t_mean,
            "cable_len_max": r_max,
            "is_slack": is_slack_step,
            "step_fail": step_fail,
            "failed": self.failed.clone(),
            "timeout": timeout,
            "settled": self.settled.clone(),
            "success": self.settled.clone(),
            "arrived": self.arrived.clone(),
            "arrival_step": self.arrival_step.clone(),
            "settle_step": self.settle_step.clone(),
            "state": s,
        }
        if self.auto_reset and done.any():
            self.reset(done)
        return self.get_observations(), done, info
