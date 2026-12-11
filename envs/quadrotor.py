"""Genesis vector environment; the production path requires CUDA."""

from pathlib import Path

import torch

from mbrl.utils import (
    DT,
    goal_met,
    in_domain,
    initial,
    input_bounds,
    reference,
    rotation,
    stage_cost,
)


class GenesisBackend:
    def __init__(self, num_envs, device, substeps=4):
        if device.type != "cuda" or not torch.cuda.is_available():
            raise RuntimeError(
                "Genesis research backend requires CUDA; no CPU fallback"
            )
        import genesis as gs

        gs.init(backend=gs.gpu, logging_level="warning")
        if torch.device(gs.device) != device:
            raise RuntimeError("Genesis and PyTorch must use the same CUDA device")
        self.scene = gs.Scene(
            sim_options=gs.options.SimOptions(dt=DT / substeps), show_viewer=False
        )
        self.drone = self.scene.add_entity(
            gs.morphs.Drone(
                file=str(Path(__file__).with_name("quadrotor.urdf")),
                model="CF2X",
                propellers_spin=(1, -1, 1, -1),
                default_base_ang_damping_scale=0.0,
            )
        )
        self.scene.build(n_envs=num_envs)
        self.substeps = substeps
        self.device = device

    def reset_masked(self, mask, state):
        pos = torch.where(mask[:, None], state[:, :3], self.drone.get_pos())
        quat = torch.where(mask[:, None], state[:, 6:10], self.drone.get_quat())
        velocity = self.drone.get_dofs_velocity()
        velocity = torch.where(mask[:, None], torch.zeros_like(velocity), velocity)
        self.drone.set_pos(pos, zero_velocity=False)
        self.drone.set_quat(quat, zero_velocity=False)
        self.drone.set_dofs_velocity(velocity)

    def tick(self, rpm):
        self.drone.set_propellers_rpm(rpm)
        self.scene.step()

    def state(self, motors):
        # 状态顺序：位置3、世界系速度3、wxyz四元数4、机体系角速度3、电机4。
        q = self.drone.get_quat()
        omega = (
            rotation(q).transpose(-1, -2) @ self.drone.get_ang()[..., None]
        ).squeeze(-1)
        return torch.cat(
            (self.drone.get_pos(), self.drone.get_vel(), q, omega, motors), -1
        )


class QuadrotorVecEnv:
    """RSL-RL-style API; task and unknown fault parameters never enter policy obs."""

    num_actions = 4

    def __init__(
        self,
        cfg,
        num_envs=1024,
        device="cuda:0",
        backend=None,
        num_domains=16,
        auto_reset=True,
        efficiency_range=(0.82, 0.99),
        seed=0,
    ):
        if (
            not isinstance(num_envs, int)
            or not isinstance(num_domains, int)
            or num_envs < 1
            or (num_domains < 1)
        ):
            raise ValueError("Positive integer environment/domain counts required")
        if not 0 < efficiency_range[0] <= efficiency_range[1] <= 1:
            raise ValueError("Invalid efficiency range")
        if num_envs % (2 * num_domains):
            raise ValueError("num_envs must divide into domain × two tasks × replicas")
        self.device = torch.device(device)
        if self.device.type == "cuda" and self.device.index is None:
            self.device = torch.device("cuda", torch.cuda.current_device())
        self.num_envs = num_envs
        self.cfg = cfg
        self.generator = torch.Generator(device=self.device).manual_seed(seed)
        self.control_generator = torch.Generator(device=self.device).manual_seed(
            seed + 1
        )
        if backend is None and self.device.type != "cuda":
            raise RuntimeError("CUDA required")
        self.backend = backend or GenesisBackend(num_envs, self.device)
        self.max_episode_length = cfg["episode_steps"]
        self.num_domains = num_domains
        self.auto_reset = auto_reset
        self.dt = DT
        self.efficiency_range = efficiency_range
        self.ids = torch.arange(num_envs, device=self.device)
        self.domain = self.ids % num_domains
        self.sampling_weights = None
        self.tracking = (self.ids // num_domains % 2).bool()
        self.episode_length_buf = torch.zeros(
            num_envs, dtype=torch.long, device=self.device
        )
        self.hold = torch.zeros_like(self.episode_length_buf)
        self.returns = torch.zeros(num_envs, device=self.device)
        self.previous = torch.full((num_envs, 4), 0.70036, device=self.device)
        self.motors = self.previous.clone()
        self.x = initial(num_envs, self.device)
        self.failed = torch.zeros(num_envs, dtype=torch.bool, device=self.device)
        self.active = torch.ones_like(self.failed)
        self.num_obs = 34
        self.reset()

    def refs(self, horizon=0):
        time = (
            self.episode_length_buf[:, None]
            + torch.arange(horizon + 1, device=self.device)
        ) * DT
        return torch.where(
            self.tracking[:, None, None], reference(time, True), reference(time, False)
        )

    def _obs(self, x=None, ref=None, previous=None):
        from tensordict import TensorDict

        values = torch.cat(
            (
                self.x if x is None else x,
                self.refs()[:, 0] if ref is None else ref,
                self.previous if previous is None else previous,
            ),
            -1,
        )
        return TensorDict(
            {"policy": values}, batch_size=[self.num_envs], device=self.device
        )

    def get_observations(self):
        return self._obs()

    @torch.no_grad()
    def reset(self, mask=None):
        if mask is None:
            mask = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)
        if (
            mask.shape != (self.num_envs,)
            or mask.dtype != torch.bool
            or mask.device != self.device
        ):
            raise ValueError("Reset mask must be a device boolean vector")
        base = self.ids % self.num_domains
        if self.sampling_weights is None:
            proposed = base
        else:
            proposed = torch.multinomial(
                self.sampling_weights,
                self.num_envs,
                replacement=True,
                generator=self.generator,
            )
            proposed = torch.where(self.ids < 2 * self.num_domains, base, proposed)
        self.domain = torch.where(mask, proposed, self.domain)
        fresh = initial(self.num_envs, self.device)
        fresh[:, :3] += (
            torch.randn(self.num_envs, 3, device=self.device, generator=self.generator)
            * 0.01
        )
        self.backend.reset_masked(mask, fresh)
        self.x = torch.where(mask[:, None], fresh, self.x)
        self.episode_length_buf = torch.where(mask, 0, self.episode_length_buf)
        self.hold = torch.where(mask, 0, self.hold)
        self.returns = torch.where(mask, 0.0, self.returns)
        self.failed &= ~mask
        self.active |= mask
        self.previous = torch.where(
            mask[:, None], torch.full_like(self.previous, 0.70036), self.previous
        )
        self.motors = torch.where(mask[:, None], self.previous, self.motors)
        return self.get_observations()

    @torch.no_grad()
    def step(self, actions, certificate_valid=None):
        if (
            actions.shape != (self.num_envs, 4)
            or actions.device != self.device
            or actions.dtype != self.x.dtype
        ):
            raise ValueError(
                "Actions must have shape [num_envs,4] on the environment device"
            )
        if certificate_valid is not None and (
            certificate_valid.shape != (self.num_envs,)
            or certificate_valid.device != self.device
            or certificate_valid.dtype != torch.bool
        ):
            raise ValueError("Certificate validity must be a device boolean vector")
        active = self.active.clone()
        lo, hi = input_bounds(self.previous, self.cfg["planner"])
        finite = torch.isfinite(actions).all(-1)
        u = torch.nan_to_num(actions, nan=0.0, posinf=1.0, neginf=0.0).clamp(lo, hi)
        certified = (
            torch.ones_like(active)
            if certificate_valid is None
            else certificate_valid & ((u - actions).abs().amax(-1) <= 1e-07)
        )
        blocked = active & (~finite | ~certified)
        executed = active & ~blocked
        motor = (self.domain - 1).remainder(4)
        low, high = self.efficiency_range
        severity = high - (high - low) * self.domain / max(self.num_domains - 1, 1)
        fault = (self.domain > 0) & (
            self.episode_length_buf >= int(0.4 * self.max_episode_length)
        )
        eff = torch.where(
            fault[:, None] & (torch.arange(4, device=self.device) == motor[:, None]),
            severity[:, None],
            1.0,
        )
        tau = 0.025 + 0.015 * self.domain[:, None] / max(self.num_domains - 1, 1)
        for _ in range(self.backend.substeps):
            proposed = u + (self.motors - u) * torch.exp(
                -DT / self.backend.substeps / tau
            )
            self.motors = torch.where(executed[:, None], proposed, self.motors)
            # 推力与 RPM² 成正比，因此效率故障通过 sqrt(eff) 注入。
            # 已终止槽位只随共享场景推进，不形成有效控制转移。
            rpm = torch.where(
                executed[:, None], 20000 * self.motors * eff.sqrt(), torch.zeros_like(u)
            )
            self.backend.tick(rpm)
        physical = self.backend.state(self.motors)
        # 保留原始失败标签；有限观测替代仅供环境消费者读取。
        raw_post = torch.where(executed[:, None], physical, self.x)
        finite_post = torch.isfinite(raw_post).all(-1)
        post = torch.where(finite_post[:, None], raw_post, self.x)
        self.episode_length_buf += executed.long()
        rn = self.refs()[:, 0]
        physical_failure = executed & (
            ~finite_post | ~in_domain(raw_post, rn, self.cfg["planner"])
        )
        failed = blocked | physical_failure
        self.failed |= failed
        self.hold = torch.where(
            executed & goal_met(post, rn, self.cfg), self.hold + 1, 0
        )
        timeout = executed & (self.episode_length_buf >= self.max_episode_length)
        done = active & (failed | timeout)
        reward = torch.where(
            executed & finite_post,
            -DT * stage_cost(post, rn, u, self.previous),
            torch.zeros_like(self.returns),
        )
        reward -= failed * self.cfg["failure_cost"]
        reward = torch.nan_to_num(
            reward, nan=-self.cfg["failure_cost"], neginf=-self.cfg["failure_cost"]
        )
        self.returns += reward
        success = (
            done
            & timeout
            & ~self.failed
            & (self.hold >= self.cfg["success_hold_steps"])
        )
        self.x = post
        self.previous = torch.where(executed[:, None], u, self.previous)
        self.active &= ~done
        extras = {
            "time_outs": timeout & ~self.failed,
            "final_obs": self._obs(),
            "transition": {
                "x_next": raw_post.clone(),
                "u": u.clone(),
                "r_next": rn.clone(),
                "executed": executed.clone(),
                "active_before": active,
                "phase": fault.clone(),
                "domain": self.domain.clone(),
                "task": self.tracking.clone(),
            },
            "episode": {
                "done": done.clone(),
                "success": success,
                "return": self.returns.clone(),
                "length": self.episode_length_buf.clone(),
                "failed": self.failed.clone(),
                "rejected": blocked.clone(),
                "physical_failure": physical_failure.clone(),
                "nonfinite_state": (executed & ~finite_post).clone(),
            },
        }
        if self.auto_reset:
            self.reset(done)
        return (self.get_observations(), reward, done, extras)
