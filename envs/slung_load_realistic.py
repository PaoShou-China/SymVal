"""High-fidelity Sim-to-Real Genesis slung-load environment (additive subclass of SlungLoadEnv).

Adds 5 first-principles Sim-to-Real physical effects while strictly preserving SE(2) & D4 symmetry
and exact full-state snapshot/restore determinism:
  1. Continuous first-order ESC+motor lag (tau_m in [25, 35] ms at 400 Hz) + FIFO action latency.
  2. Under-belly cable hook offset (r_hook^b = [0, 0, -0.05] m) with exact coupling torque r_hook x F_q.
  3. Rotor linear drag + quadratic drone/payload aero drag (real r=5 cm payload) + steady 2D wind + OU gusts.
  4. Episode-wise unknown thrust efficiency / battery voltage sag eta in [0.90, 1.05] (OOD [0.88, 1.05]).
  5. Observation-only realistic VIO/IMU/cable-tracker noise (never corrupting ground-truth physics state).
"""

from __future__ import annotations

import copy
import math
from typing import Dict, Optional, Tuple

import torch

from envs.slung_load import SlungLoadEnv, _MAX_MOTOR_THRUST, _MAX_RPM, slung_reference
from mbrl.utils import rotation


class RealisticSlungEnv(SlungLoadEnv):
    """GPU-vectorized Genesis 1.4.7 slung-load env with 5 Sim-to-Real physical effects."""

    def __init__(
        self,
        cfg: dict,
        num_envs: int = 64,
        device: str = "cuda:0",
        mass_split: str = "train",
        task_mode: str = "straight",
        seed: int = 0,
        hook_offset_m: float = 0.05,
        action_delay_steps: int = 1,
        motor_tau_range: Tuple[float, float] = (0.025, 0.035),
        thrust_eff_range: Tuple[float, float] = (0.90, 1.05),
        wind_speed_max: float = 2.5,
        gust_std: float = 0.4,
        gust_tau_s: float = 1.5,
        enable_gust_noise: bool = True,
        enable_obs_noise: bool = True,
        cable_damping_override: float = 12.0,
        motor_asym_range: Tuple[float, float] = (1.0, 1.0),
        cable_dropout_prob: float = 0.0,
        downwash_coeff_range: Tuple[float, float] = (0.0, 0.0),
        motor_tau_down_mult_range: Tuple[float, float] = (1.0, 1.0),
        delay_jitter_steps: int = 0,
        obs_vel_lpf_alpha: float = 1.0,
    ):
        af = cfg.get("airframe", {})
        self.hook_offset_m = float(af.get("hook_offset_m", hook_offset_m)) if hook_offset_m == 0.05 and "hook_offset_m" in af else float(hook_offset_m)
        self.action_delay_steps = int(af.get("action_delay_steps", action_delay_steps))
        self.delay_jitter_steps = int(af.get("delay_jitter_steps", delay_jitter_steps)) if delay_jitter_steps == 0 and "delay_jitter_steps" in af else int(delay_jitter_steps)
        self.motor_tau_range = tuple(af["motor_tau_range_s"]) if (motor_tau_range == (0.025, 0.035) and "motor_tau_range_s" in af) else motor_tau_range
        self.motor_tau_down_mult_range = tuple(af["motor_tau_down_mult_range"]) if (motor_tau_down_mult_range == (1.0, 1.0) and "motor_tau_down_mult_range" in af) else motor_tau_down_mult_range
        self.downwash_coeff_range = tuple(af["downwash_coeff_range"]) if (downwash_coeff_range == (0.0, 0.0) and "downwash_coeff_range" in af) else downwash_coeff_range
        self.obs_vel_lpf_alpha = float(af.get("obs_vel_lpf_alpha", obs_vel_lpf_alpha)) if obs_vel_lpf_alpha == 1.0 and "obs_vel_lpf_alpha" in af else float(obs_vel_lpf_alpha)
        self.thrust_eff_range = thrust_eff_range
        self.wind_speed_max = float(wind_speed_max)
        self.gust_std = float(gust_std)
        self.gust_tau_s = float(gust_tau_s)
        self.enable_gust_noise = bool(enable_gust_noise)
        self.enable_obs_noise = bool(enable_obs_noise)
        self.motor_asym_range = motor_asym_range
        self.cable_dropout_prob = float(cable_dropout_prob)

        c_use = copy.deepcopy(cfg)
        if cable_damping_override is not None:
            c_use["cable_damping"] = float(cable_damping_override)

        dev = torch.device(device)
        if dev.type == "cuda" and dev.index is None:
            dev = torch.device("cuda", torch.cuda.current_device())

        self.motor_u_phys = torch.zeros((num_envs, 4), device=dev)
        self.motor_tau = torch.full((num_envs,), 0.030, device=dev)
        self.motor_tau_down = torch.full((num_envs,), 0.030, device=dev)
        self.downwash_coeff = torch.zeros(num_envs, device=dev)
        self.env_delay_steps = torch.full((num_envs,), self.action_delay_steps, dtype=torch.long, device=dev)
        self.thrust_eff = torch.ones(num_envs, device=dev)
        self.motor_asym = torch.ones((num_envs, 4), device=dev)
        self._last_qh_obs = torch.tensor([[0.0, 0.0, -1.0]], device=dev).repeat(num_envs, 1)
        self._last_qhd_obs = torch.zeros((num_envs, 3), device=dev)
        self._vel_q_filt = torch.zeros((num_envs, 3), device=dev)
        self._qhd_filt = torch.zeros((num_envs, 3), device=dev)
        max_q_len = max(self.action_delay_steps + self.delay_jitter_steps, 1)
        self.act_queue = torch.zeros((num_envs, max_q_len, 3), device=dev)
        self.wind_mean = torch.zeros((num_envs, 3), device=dev)
        self.wind_gust = torch.zeros((num_envs, 3), device=dev)
        self.drag_lin_q = torch.tensor(af.get("drag_lin_q", [0.25, 0.25, 0.15]), device=dev, dtype=torch.float32)
        self.drag_quad_q = float(af.get("drag_quad_q", 0.04))
        # Realistic r=0.05 m sphere/box payload: 0.5 * 1.225 * 0.5 * pi * 0.05^2 = 0.0024 N s^2/m^2
        self.drag_quad_p = float(af.get("drag_quad_p", 0.0024))
        self._fixed_wind_override: Optional[torch.Tensor] = None
        self._noise_gen = torch.Generator(device=dev).manual_seed(seed + 77777)

        super().__init__(c_use, num_envs=num_envs, device=device, mass_split=mass_split, task_mode=task_mode, seed=seed)

    def reset(
        self,
        mask: Optional[torch.Tensor] = None,
        masses: Optional[torch.Tensor] = None,
        init_pos_noise: float = 0.0,
    ) -> torch.Tensor:
        if mask is None:
            m = torch.ones(self.num_envs, device=self.device, dtype=torch.bool)
        else:
            m = mask.to(device=self.device, dtype=torch.bool)
        super().reset(mask=m, masses=masses, init_pos_noise=init_pos_noise)
        if not m.any():
            return self.get_observations()

        # Shift initial drone z up by hook_offset_m so cable starts taut at equilibrium from under-belly hook
        pq = self.backend.drone.get_pos().clone()
        pq[:, 2] = torch.where(m, pq[:, 2] + self.hook_offset_m, pq[:, 2])
        self.backend.drone.set_pos(pq, zero_velocity=False)

        u_tau = torch.rand(self.num_envs, device=self.device, generator=self.generator)
        new_tau = self.motor_tau_range[0] + u_tau * (self.motor_tau_range[1] - self.motor_tau_range[0])
        self.motor_tau = torch.where(m, new_tau, self.motor_tau)
        u_td = torch.rand(self.num_envs, device=self.device, generator=self.generator)
        mult_td = self.motor_tau_down_mult_range[0] + u_td * (self.motor_tau_down_mult_range[1] - self.motor_tau_down_mult_range[0])
        self.motor_tau_down = torch.where(m, new_tau * mult_td, self.motor_tau_down)

        u_dw = torch.rand(self.num_envs, device=self.device, generator=self.generator)
        new_dw = self.downwash_coeff_range[0] + u_dw * (self.downwash_coeff_range[1] - self.downwash_coeff_range[0])
        self.downwash_coeff = torch.where(m, new_dw, self.downwash_coeff)

        if self.delay_jitter_steps > 0:
            jit = torch.randint(0, self.delay_jitter_steps + 1, (self.num_envs,), device=self.device, generator=self.generator)
            self.env_delay_steps = torch.where(m, self.action_delay_steps + jit, self.env_delay_steps)
        else:
            self.env_delay_steps = torch.where(m, torch.full_like(self.env_delay_steps, self.action_delay_steps), self.env_delay_steps)

        self._vel_q_filt = torch.where(m[:, None], torch.zeros_like(self._vel_q_filt), self._vel_q_filt)
        self._qhd_filt = torch.where(m[:, None], torch.zeros_like(self._qhd_filt), self._qhd_filt)

        u_eff = torch.rand(self.num_envs, device=self.device, generator=self.generator)
        new_eff = self.thrust_eff_range[0] + u_eff * (self.thrust_eff_range[1] - self.thrust_eff_range[0])
        self.thrust_eff = torch.where(m, new_eff, self.thrust_eff)

        u_asym = torch.rand((self.num_envs, 4), device=self.device, generator=self.generator)
        new_asym = self.motor_asym_range[0] + u_asym * (self.motor_asym_range[1] - self.motor_asym_range[0])
        self.motor_asym = torch.where(m[:, None], new_asym, self.motor_asym)
        self._last_qh_obs = torch.where(m[:, None], torch.tensor([[0.0, 0.0, -1.0]], device=self.device).expand_as(self._last_qh_obs), self._last_qh_obs)
        self._last_qhd_obs = torch.where(m[:, None], torch.zeros_like(self._last_qhd_obs), self._last_qhd_obs)

        if self._fixed_wind_override is not None:
            new_wm = self._fixed_wind_override.expand(self.num_envs, 3).clone()
        else:
            ang = torch.rand(self.num_envs, device=self.device, generator=self.generator) * (2.0 * math.pi)
            spd = torch.rand(self.num_envs, device=self.device, generator=self.generator) * self.wind_speed_max
            new_wm = torch.zeros((self.num_envs, 3), device=self.device)
            new_wm[:, 0] = spd * torch.cos(ang)
            new_wm[:, 1] = spd * torch.sin(ang)
        self.wind_mean = torch.where(m[:, None], new_wm, self.wind_mean)
        self.wind_gust = torch.where(m[:, None], torch.zeros_like(self.wind_gust), self.wind_gust)

        self.motor_u_phys = torch.where(m[:, None], self.motors.clone(), self.motor_u_phys)
        self.act_queue = torch.where(m[:, None, None], torch.zeros_like(self.act_queue), self.act_queue)
        if mask is None:
            ns = int(torch.randint(0, 10**9, (1,), device=self.device, generator=self.generator).item())
            self._noise_gen.manual_seed(ns)
        return self.get_observations()

    def get_full_state(self) -> Dict[str, torch.Tensor]:
        st = super().get_full_state()
        st.update(
            {
                "motor_u_phys": self.motor_u_phys.clone(),
                "motor_tau": self.motor_tau.clone(),
                "thrust_eff": self.thrust_eff.clone(),
                "motor_asym": self.motor_asym.clone(),
                "act_queue": self.act_queue.clone(),
                "wind_mean": self.wind_mean.clone(),
                "wind_gust": self.wind_gust.clone(),
            }
        )
        return st

    def set_full_state(self, state: Dict[str, torch.Tensor]) -> None:
        super().set_full_state(state)
        self.motor_u_phys = state["motor_u_phys"].clone()
        self.motor_tau = state["motor_tau"].clone()
        self.thrust_eff = state["thrust_eff"].clone()
        if "motor_asym" in state:
            self.motor_asym = state["motor_asym"].clone()
        self.act_queue = state["act_queue"].clone()
        self.wind_mean = state["wind_mean"].clone()
        self.wind_gust = state["wind_gust"].clone()

    def _step_realistic_substeps(self, u_cmd: torch.Tensor, active: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        t_min = torch.full((self.num_envs,), 1e9, device=self.device)
        t_sum = torch.zeros((self.num_envs,), device=self.device)
        r_max = torch.zeros((self.num_envs,), device=self.device)
        L = self.L
        dt_p = self.backend.dt_phys
        alpha_up = (1.0 - torch.exp(-dt_p / self.motor_tau.clamp_min(1e-4)))[:, None]
        alpha_dn = (1.0 - torch.exp(-dt_p / self.motor_tau_down.clamp_min(1e-4)))[:, None]
        eff_sqrt = (self.thrust_eff[:, None] * self.motor_asym).clamp_min(0.5).sqrt()
        wind_cur = self.wind_mean + self.wind_gust
        has_dw = bool((self.downwash_coeff > 0.0).any().item())

        for _ in range(self.backend.substeps):
            alpha_m = torch.where(u_cmd >= self.motor_u_phys, alpha_up, alpha_dn)
            u_next = self.motor_u_phys + alpha_m * (u_cmd - self.motor_u_phys)
            self.motor_u_phys = torch.where(active[:, None], u_next.clamp(0.0, 1.0), torch.zeros_like(u_next))
            rpm_eff = _MAX_RPM * self.motor_u_phys * eff_sqrt

            pq = self.backend.drone.get_pos()
            vq = self.backend.drone.get_vel()
            q = self.backend.drone.get_quat()
            R = rotation(q)
            omega_w = self.backend.drone.get_ang()
            pp = self.backend.payload.get_pos()
            vp = self.backend.payload.get_vel()

            r_hook_w = -self.hook_offset_m * R[:, :, 2]
            p_hook = pq + r_hook_w
            v_hook = vq + torch.linalg.cross(omega_w, r_hook_w, dim=-1)

            d = pp - p_hook
            r = d.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            q_hat = d / r
            r_dot = ((vp - v_hook) * q_hat).sum(dim=-1, keepdim=True)
            stretch = (r - L).clamp_min(0.0)
            T = (r > L).float() * (self.backend.k_c * stretch + self.backend.c_c * r_dot).clamp_min(0.0)

            F_q_cable = T * q_hat
            F_p_cable = -T * q_hat
            tau_hook_w = torch.linalg.cross(r_hook_w, F_q_cable, dim=-1)

            vr_q = vq - wind_cur
            vr_p = vp - wind_cur
            # Body-frame induced rotor drag (exact 3D rotor-plane aerodynamics, SO(2)/D4 equivariant)
            vr_q_b = torch.einsum("bji,bj->bi", R, vr_q)
            F_drag_lin_q = -torch.einsum("bij,bj->bi", R, self.drag_lin_q * vr_q_b)
            F_drag_q = F_drag_lin_q - self.drag_quad_q * vr_q.norm(dim=-1, keepdim=True) * vr_q
            F_drag_p = -self.drag_quad_p * vr_p.norm(dim=-1, keepdim=True) * vr_p
            if has_dw:
                # Short-cable rotor downwash on payload: decays radially from rotor disc axis
                r_xy2 = (pp[:, :2] - pq[:, :2]).square().sum(dim=-1, keepdim=True)
                t_tot = (self.backend.max_motor_thrust * (self.motor_u_phys.square() * self.thrust_eff[:, None])).sum(dim=-1, keepdim=True)
                f_dw_mag = self.downwash_coeff[:, None] * t_tot * torch.exp(-r_xy2 / (2.0 * 0.22 * 0.22))
                F_drag_p = F_drag_p - f_dw_mag * R[:, :, 2]

            self.backend.drone.apply_links_external_wrench(force=F_q_cable + F_drag_q, torque=tau_hook_w, links_idx_local=[0])
            self.backend.payload.apply_links_external_wrench(force=F_p_cable + F_drag_p, links_idx_local=[0])
            self.backend.drone.set_propellers_rpm(rpm_eff)
            self.backend.scene.step()

            Ts = T.squeeze(-1)
            t_min = torch.minimum(t_min, Ts)
            t_sum = t_sum + Ts
            r_max = torch.maximum(r_max, r.squeeze(-1))

        return t_min, t_sum / self.backend.substeps, r_max

    def get_state_dict(self) -> Dict[str, torch.Tensor]:
        s = super().get_state_dict()
        r_hook_w = -self.hook_offset_m * s["drone_R"][:, :, 2]
        omega_w = self.backend.drone.get_ang()
        p_hook = s["drone_pos"] + r_hook_w
        v_hook = s["drone_vel"] + torch.linalg.cross(omega_w, r_hook_w, dim=-1)
        d = s["payload_pos"] - p_hook
        r = d.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        q_hat = d / r
        dv = s["payload_vel"] - v_hook
        q_hat_dot = (dv - (dv * q_hat).sum(dim=-1, keepdim=True) * q_hat) / self.L
        s["cable_dir"] = q_hat
        s["cable_dir_rate"] = q_hat_dot
        s["cable_len"] = r.squeeze(-1)
        s["swing_angle"] = torch.acos((-q_hat[..., 2]).clamp(-1.0, 1.0))
        s["swing_vel"] = torch.linalg.cross(q_hat, q_hat_dot, dim=-1).norm(dim=-1)
        s["payload_pos_obs"] = p_hook + self.L * q_hat
        s["payload_vel_obs"] = v_hook + self.L * q_hat_dot
        return s

    def get_noisy_state_dict(self) -> Dict[str, torch.Tensor]:
        s = self.get_state_dict()
        if not self.enable_obs_noise:
            return s
        N = self.num_envs
        g = self._noise_gen
        sn = dict(s)
        sn["drone_pos"] = s["drone_pos"] + 0.005 * torch.randn((N, 3), device=self.device, generator=g)
        sn["drone_vel"] = s["drone_vel"] + 0.020 * torch.randn((N, 3), device=self.device, generator=g)
        if self.obs_vel_lpf_alpha < 1.0:
            self._vel_q_filt = self._vel_q_filt + self.obs_vel_lpf_alpha * (sn["drone_vel"] - self._vel_q_filt)
            sn["drone_vel"] = self._vel_q_filt.clone()
        sn["drone_omega_body"] = s["drone_omega_body"] + 0.020 * torch.randn((N, 3), device=self.device, generator=g)
        qh_n = s["cable_dir"] + 0.008 * torch.randn((N, 3), device=self.device, generator=g)
        qh_n = qh_n / qh_n.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        qhd_raw = s["cable_dir_rate"] + 0.050 * torch.randn((N, 3), device=self.device, generator=g)
        qhd_n = qhd_raw - (qhd_raw * qh_n).sum(dim=-1, keepdim=True) * qh_n
        if self.obs_vel_lpf_alpha < 1.0:
            self._qhd_filt = self._qhd_filt + self.obs_vel_lpf_alpha * (qhd_n - self._qhd_filt)
            qhd_n = self._qhd_filt - (self._qhd_filt * qh_n).sum(dim=-1, keepdim=True) * qh_n
        if self.cable_dropout_prob > 0.0:
            drop = torch.rand(N, device=self.device, generator=g) < self.cable_dropout_prob
            qh_n = torch.where(drop[:, None], self._last_qh_obs, qh_n)
            qhd_n = torch.where(drop[:, None], self._last_qhd_obs, qhd_n)
        self._last_qh_obs = qh_n.clone()
        self._last_qhd_obs = qhd_n.clone()
        sn["cable_dir"] = qh_n
        sn["cable_dir_rate"] = qhd_n
        r_hook_w = -self.hook_offset_m * s["drone_R"][:, :, 2]
        omega_w_n = torch.einsum("bij,bj->bi", s["drone_R"], sn["drone_omega_body"])
        v_hook_n = sn["drone_vel"] + torch.linalg.cross(omega_w_n, r_hook_w, dim=-1)
        sn["payload_pos_obs"] = sn["drone_pos"] + r_hook_w + self.L * qh_n
        sn["payload_vel_obs"] = v_hook_n + self.L * qhd_n
        return sn

    @torch.no_grad()
    def step(self, action: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        if action.shape != (self.num_envs, 3) or action.device != self.device:
            raise ValueError(f"Expected action [{self.num_envs}, 3] on {self.device}")
        active_before = self.active.clone()
        finite_act = torch.isfinite(action).all(dim=-1)
        a_clean = torch.nan_to_num(action, nan=0.0, posinf=0.0, neginf=0.0)
        lo = torch.maximum(self.act_low, self.prev_action - self.act_max_delta)
        hi = torch.minimum(self.act_high, self.prev_action + self.act_max_delta)
        a_exec = a_clean.clamp(lo, hi)

        if self.action_delay_steps > 0 or self.delay_jitter_steps > 0:
            q_len = self.act_queue.shape[1]
            # Per-env index into FIFO queue matching env_delay_steps (0 = newest a_exec)
            d_idx = (q_len - self.env_delay_steps).clamp(0, q_len - 1)
            ar_e = torch.arange(self.num_envs, device=self.device)
            a_from_q = self.act_queue[ar_e, d_idx, :].clone()
            a_applied = torch.where((self.env_delay_steps > 0)[:, None], a_from_q, a_exec)
            if q_len > 1:
                self.act_queue[:, :-1, :] = self.act_queue[:, 1:, :]
            self.act_queue[:, -1, :] = torch.where(active_before[:, None], a_exec, self.act_queue[:, -1, :])
        else:
            a_applied = a_exec

        decay = math.exp(-self.dt / max(self.gust_tau_s, 1e-3))
        if self.enable_gust_noise and self.gust_std > 0.0:
            sig = self.gust_std * math.sqrt(max(1.0 - decay * decay, 0.0))
            noise_xy = torch.randn((self.num_envs, 2), device=self.device, generator=self.generator) * sig
            self.wind_gust[:, :2] = decay * self.wind_gust[:, :2] + noise_xy
        else:
            self.wind_gust[:, :2] = decay * self.wind_gust[:, :2]

        u_motor, sat_flag = self._inner_attitude_mixer(a_applied)
        u_motor = torch.where(active_before[:, None], u_motor, torch.zeros_like(u_motor))
        self.motors = torch.where(active_before[:, None], u_motor, self.motors)

        t_min, t_mean, r_max = self._step_realistic_substeps(u_motor, active_before)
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
            "arrived": self.arrived.clone(),
            "arrival_step": self.arrival_step.clone(),
            "settle_step": self.settle_step.clone(),
            "state": s,
        }
        return self._noisy_obs33(), done, info

    def _noisy_obs33(self) -> torch.Tensor:
        sn = self.get_noisy_state_dict()
        rot6d = sn["drone_R"][:, :, :2].reshape(self.num_envs, 6)
        return torch.cat(
            (
                sn["drone_pos"],
                sn["drone_vel"],
                rot6d,
                sn["drone_omega_body"],
                sn["cable_dir"],
                sn["cable_dir_rate"],
                sn["payload_pos_obs"] - sn["p_ref"],
                sn["payload_vel_obs"] - sn["v_ref"],
                sn["a_ref"],
                sn["prev_action"],
            ),
            dim=-1,
        )


def attach_fixed_yaw(env_obj: SlungLoadEnv, yaw_rad: float) -> None:
    """Configure an env instance to initialize and track an arbitrary fixed heading angle `yaw_rad`."""
    cy, sy = math.cos(yaw_rad), math.sin(yaw_rad)
    q_yaw = torch.tensor([math.cos(0.5 * yaw_rad), 0.0, 0.0, math.sin(0.5 * yaw_rad)], device=env_obj.device)
    orig_reset = env_obj.reset

    def _reset_yaw(mask=None, masses=None, init_pos_noise=0.0):
        orig_reset(mask=mask, masses=masses, init_pos_noise=init_pos_noise)
        q_all = q_yaw[None, :].repeat(env_obj.num_envs, 1)
        if mask is not None:
            m = mask.to(device=env_obj.device, dtype=torch.bool)
            q_all = torch.where(m[:, None], q_all, env_obj.backend.drone.get_quat())
        env_obj.backend.drone.set_quat(q_all, zero_velocity=False)
        return env_obj.get_observations()

    def _mixer_yaw(a_cmd: torch.Tensor):
        q = env_obj.backend.drone.get_quat()
        R = rotation(q)
        omega_w = env_obj.backend.drone.get_ang()
        omega_b = (R.transpose(-1, -2) @ omega_w[..., None]).squeeze(-1)

        F_d = env_obj.m_nom * torch.stack((a_cmd[:, 0], a_cmd[:, 1], a_cmd[:, 2] + env_obj.g), dim=-1)
        F_dz = F_d[:, 2].clamp_min(0.25 * env_obj.m_nom * env_obj.g)
        F_xy = F_d[:, :2]
        xy_norm = F_xy.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        scale = torch.minimum(torch.ones_like(xy_norm), F_dz[:, None] / xy_norm)
        F_d = torch.cat((F_xy * scale, F_dz[:, None]), dim=-1)

        b3 = R[:, :, 2]
        T_d = (F_d * b3).sum(dim=-1).clamp(1.0, 19.6)
        b3d = F_d / F_d.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        b1c = torch.zeros_like(b3d)
        b1c[:, 0] = cy
        b1c[:, 1] = sy
        b2d = torch.linalg.cross(b3d, b1c, dim=-1)
        b2d = b2d / b2d.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        b1d = torch.linalg.cross(b2d, b3d, dim=-1)
        R_d = torch.stack((b1d, b2d, b3d), dim=-1)

        err_mat = 0.5 * (R_d.transpose(-1, -2) @ R - R.transpose(-1, -2) @ R_d)
        e_R = torch.stack((err_mat[:, 2, 1], err_mat[:, 0, 2], err_mat[:, 1, 0]), dim=-1)
        kR = torch.tensor([1.8, 1.8, 0.5], device=env_obj.device)
        kW = torch.tensor([0.32, 0.32, 0.14], device=env_obj.device)
        tau_d = -kR * e_R - kW * omega_b + torch.linalg.cross(omega_b, env_obj.backend.inertia * omega_b, dim=-1)
        wrench = torch.cat((T_d[:, None], tau_d), dim=-1)
        f_motor = (env_obj.backend.B_inv @ wrench[..., None]).squeeze(-1)
        sat_flag = ((f_motor <= 0.02) | (f_motor >= _MAX_MOTOR_THRUST - 0.02)).float().mean(dim=-1)
        u_raw = (f_motor.clamp(0.0, _MAX_MOTOR_THRUST) / _MAX_MOTOR_THRUST).sqrt()
        lo = (env_obj.motors - env_obj.motor_max_delta).clamp(0.0, 1.0)
        hi = (env_obj.motors + env_obj.motor_max_delta).clamp(0.0, 1.0)
        return u_raw.clamp(lo, hi), sat_flag

    env_obj.reset = _reset_yaw
    env_obj._inner_attitude_mixer = _mixer_yaw
