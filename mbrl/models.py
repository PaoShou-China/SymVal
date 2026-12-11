"""World model, actor, learned CLF and independent-step MPPI."""

import math
from dataclasses import dataclass

import torch
from torch import nn

from mbrl.utils import (
    DT,
    apply_residual,
    error,
    features,
    floor_value,
    in_domain,
    input_bounds,
    mlp,
    quat_mul,
    rotation,
    stage_cost,
)


class CLF(nn.Module):
    def __init__(self):
        super().__init__()
        self.L = nn.Parameter(torch.eye(12))

    def matrix(self):
        a = self.L @ self.L.T + 1e-05 * torch.eye(12, device=self.L.device)
        return 0.01 * torch.eye(12, device=self.L.device) + 0.88 * a / a.trace()

    def forward(self, e):
        return (e @ self.matrix() * e).sum(-1)


class Actor(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = mlp(24, 4)
        nn.init.zeros_(self.net[-1].weight)
        nn.init.constant_(self.net[-1].bias, math.log(0.70036 / (1 - 0.70036)))

    def forward(self, x, r, z, prev):
        return torch.sigmoid(
            self.net(torch.cat((error(x, r), x[..., 13:], z, prev), -1))
        )


class WorldModel(nn.Module):
    """物理名义模型 + 共享残差网络；z 是由历史转移估计的上下文。"""

    def __init__(self):
        super().__init__()
        self.net = mlp(30, 16)
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        self.register_buffer(
            "scale",
            torch.tensor([0.02] * 3 + [0.2] * 3 + [0.1] * 3 + [0.5] * 3 + [0.1] * 4),
        )
        self.register_buffer(
            "arm",
            torch.tensor(
                [
                    [0.1414, 0.1414, 0],
                    [-0.1414, 0.1414, 0],
                    [-0.1414, -0.1414, 0],
                    [0.1414, -0.1414, 0],
                ]
            ),
        )
        self.register_buffer("spin", torch.tensor([1.0, -1.0, 1.0, -1.0]))
        self.register_buffer("inertia", torch.tensor([0.02, 0.02, 0.035]))
        self.register_buffer("gravity", torch.tensor([0.0, 0.0, 9.81]))
        self.motor_mid = math.exp(-(DT / 4) / 0.03 / 2)
        self.motor_end = math.exp(-(DT / 4) / 0.03)

    def nominal(self, x, u):
        y = x
        dt = DT / 4
        for _ in range(4):
            p, v, q, w, n = y.split([3, 3, 4, 3, 4], -1)
            nm = u + (n - u) * self.motor_mid
            ne = u + (n - u) * self.motor_end
            thrust = 5 * nm.square()
            force = torch.cat(
                (torch.zeros_like(v[..., :2]), thrust.sum(-1, keepdim=True)), -1
            )
            acc = (rotation(q) @ force[..., None]).squeeze(-1) - 0.1 * v - self.gravity
            torque = torch.stack(
                (
                    (self.arm[:, 1] * thrust).sum(-1),
                    (-self.arm[:, 0] * thrust).sum(-1),
                    (0.02 * self.spin * thrust).sum(-1),
                ),
                -1,
            )
            wd = (torque - torch.linalg.cross(w, self.inertia * w)) / self.inertia
            wm = w + 0.5 * dt * wd
            angle = wm.norm(dim=-1, keepdim=True) * dt
            dq = torch.cat(
                (
                    torch.cos(angle / 2),
                    wm * (dt / 2) * torch.sinc(angle / (2 * torch.pi)),
                ),
                -1,
            )
            qe = quat_mul(q, dq)
            qe = qe / qe.norm(dim=-1, keepdim=True).clamp_min(1e-09)
            y = torch.cat(
                (p + dt * v + 0.5 * dt * dt * acc, v + dt * acc, qe, w + dt * wd, ne),
                -1,
            )
        return y

    def forward(self, x, u, z):
        return apply_residual(
            self.nominal(x, u),
            self.net(torch.cat((features(x, u), z), -1)) * self.scale,
        )


STATUS = {
    0: "NO_FEASIBLE_CANDIDATE",
    1: "MEAN_ACCEPTED",
    2: "SAMPLE_ACCEPTED",
    3: "CENTER_ACCEPTED",
    4: "ACTOR_UNFILTERED",
    5: "DOMAIN_FAILURE",
    6: "PLAN_ACCEPTED",
}


@dataclass
class Decision:
    action: torch.Tensor
    valid: torch.Tensor
    status: torch.Tensor
    feasible_fraction: torch.Tensor
    mean_rejected: torch.Tensor
    floor_active: torch.Tensor


class Planner:
    """每拍重新采样，先筛选再比较；valid=False 的动作不得执行。"""

    def __init__(self, cfg, margin):
        self.cfg = cfg
        self.margin = margin

    @torch.no_grad()
    def select(self, model, actor, clf, x, refs, z, prev, generator=None, mode="full"):
        c = self.cfg
        b = len(x)
        h = c["horizon"]
        n = c["samples"]
        device = x.device
        lo, hi = input_bounds(prev, c)
        center = actor(x, refs[:, 0], z, prev).clamp(lo, hi)
        domain = in_domain(x, refs[:, 0], c)
        if mode == "actor_unfiltered":
            zero = x.new_zeros(b)
            flag = torch.zeros(b, dtype=torch.bool, device=device)
            return Decision(center, domain, torch.where(domain, 4, 5), zero, flag, flag)
        p = clf.matrix()
        p_norm = (
            torch.linalg.vector_norm(p)
            if c.get("frobenius_margin", False)
            else torch.linalg.matrix_norm(p, ord=2)
        )
        current_e = error(x, refs[:, 0])
        current_v = (current_e @ p * current_e).sum(-1)
        threshold = torch.maximum(
            c["contraction"] * current_v, torch.full_like(current_v, floor_value(c))
        )
        floor_active = c["contraction"] * current_v < floor_value(c)

        def acceptable(u):
            k = u.shape[1]
            xx = x[:, None].expand(-1, k, -1).reshape(-1, 17)
            zz = z[:, None].expand(-1, k, -1).reshape(-1, 4)
            r = refs[:, 0, None].expand(-1, k, -1).reshape(-1, 13)
            rn = refs[:, 1, None].expand(-1, k, -1).reshape(-1, 13)
            flat = u.reshape(-1, 4)
            nxt = model(xx, flat, zz)
            en = error(nxt, rn)
            self.margin.require_available()
            eps = torch.as_tensor(self.margin.epsilon, device=x.device, dtype=x.dtype)
            # 二次型 CLF 的误差增量上界；eps 仅由独立数据经验校准。
            margin = 2 * (en @ p).norm(dim=-1) * eps + p_norm * eps.square()
            hh = ((en @ p * en).sum(-1) + margin).reshape(b, k) - threshold[:, None]
            valid = (
                torch.isfinite(u).all(-1)
                & (u >= lo[:, None]).all(-1)
                & (u <= hi[:, None]).all(-1)
                & torch.isfinite(hh)
                & (hh <= -c["numeric_margin"])
                & in_domain(nxt, rn, c).reshape(b, k)
                & domain[:, None]
            )
            return valid

        zeros = x.new_zeros(b)
        false = torch.zeros(b, dtype=torch.bool, device=device)
        if mode == "actor_clf":
            ok = acceptable(center[:, None])[:, 0]
            return Decision(
                center, ok, torch.where(ok, 3, 0), ok.float(), false, floor_active
            )
        xs = x[:, None].expand(-1, n, -1).reshape(-1, 17).clone()
        zz = z[:, None].expand(-1, n, -1).reshape(-1, 4)
        last = prev[:, None].expand(-1, n, -1).reshape(-1, 4)
        cost = x.new_zeros(b * n)
        alive = torch.ones(b * n, dtype=torch.bool, device=device)
        actions = []
        for k in range(h):
            r = refs[:, k, None].expand(-1, n, -1).reshape(-1, 13)
            mu = actor(xs, r, zz, last)
            noise = (
                torch.randn(mu.shape, device=device, generator=generator) * c["noise"]
            )
            lower, upper = input_bounds(last, c)
            u = (mu + noise).clamp(lower, upper)
            cost += DT * stage_cost(xs, r, u, last)
            xs = model(xs, u, zz)
            rn = refs[:, k + 1, None].expand(-1, n, -1).reshape(-1, 13)
            alive &= in_domain(xs, rn, c)
            last = u
            actions.append(u.reshape(b, n, 4))
        cost += (
            error(xs, refs[:, h, None].expand(-1, n, -1).reshape(-1, 13))
            .square()
            .sum(-1)
        )
        cost = cost.reshape(b, n)
        first = actions[0]
        feasible = acceptable(first) & alive.reshape(b, n) & torch.isfinite(cost)
        has = feasible.any(1)
        minimum = torch.where(feasible, cost, torch.inf).amin(1)
        minimum = torch.where(has, minimum, torch.zeros_like(minimum))
        logits = torch.where(
            feasible, -(cost - minimum[:, None]) / c["temperature"], -torch.inf
        )
        logits = torch.where(has[:, None], logits, torch.zeros_like(logits))
        weights = torch.softmax(logits, 1) * feasible
        mean = (
            weights[:, :, None]
            * torch.where(feasible[:, :, None], first, torch.zeros_like(first))
        ).sum(1)
        best = torch.where(feasible, cost, torch.inf).argmin(1)
        sample = first[torch.arange(b, device=device), best]
        retain = c.get("preserve_sampled_tail", False)
        candidates = (
            torch.stack((mean, sample, center, sample), 1)
            if retain
            else torch.stack((mean, sample, center), 1)
        )
        branches = candidates.shape[1]
        # 只保存本次调用内的候选尾段，下一控制拍不会复用。
        planned = torch.stack(actions, 2)[torch.arange(b, device=device), best]
        # 可行域非凸：可行动作的加权平均仍需重新检查。
        good = acceptable(candidates)
        good[:, :2] &= has[:, None]
        if retain:
            good[:, 3] &= has
        rejected = has & ~good[:, 0]
        xx = x[:, None].expand(-1, branches, -1).reshape(-1, 17).clone()
        z3 = z[:, None].expand(-1, branches, -1).reshape(-1, 4)
        pp = prev[:, None].expand(-1, branches, -1).reshape(-1, 4)
        accept = x.new_zeros(b * branches)
        trusted = torch.ones(b * branches, dtype=torch.bool, device=device)
        for k in range(h):
            rr = refs[:, k, None].expand(-1, branches, -1).reshape(-1, 13)
            lower, upper = input_bounds(pp, c)
            uu = (
                candidates.reshape(-1, 4)
                if k == 0
                else actor(xx, rr, z3, pp).clamp(lower, upper)
            )
            if retain:
                uu = uu.reshape(b, branches, 4)
                uu = torch.cat((uu[:, :3], planned[:, k, None]), 1).reshape(-1, 4)
            accept += DT * stage_cost(xx, rr, uu, pp)
            xx = model(xx, uu, z3)
            pp = uu
            trusted &= in_domain(
                xx, refs[:, k + 1, None].expand(-1, branches, -1).reshape(-1, 13), c
            )
        accept += (
            error(xx, refs[:, h, None].expand(-1, branches, -1).reshape(-1, 13))
            .square()
            .sum(-1)
        )
        accept = accept.reshape(b, branches)
        good &= trusted.reshape(b, branches) & torch.isfinite(accept)
        scores = torch.where(good, accept, torch.inf)
        selected = scores.argmin(1)
        row = torch.arange(b, device=device)
        chosen = candidates[row, selected]
        ok = good.any(1) & acceptable(chosen[:, None])[:, 0]
        return Decision(
            chosen,
            ok,
            torch.where(ok, torch.where(selected == 3, 6, selected + 1), 0),
            feasible.float().mean(1),
            rejected,
            floor_active,
        )
