"""Device-resident adaptation, replay, calibration and model/actor/CLF learning."""

import math

import torch

from mbrl.utils import (
    DT,
    batch_refs,
    error,
    floor_value,
    initial,
    input_bounds,
    residual,
    stage_cost,
)


def sanitize_transition(x, u, y, valid, normal=None):
    good = (
        valid
        & torch.isfinite(x).all(-1)
        & torch.isfinite(u).all(-1)
        & torch.isfinite(y).all(-1)
    )
    if normal is None:
        normal = initial(x.numel() // 17, x.device).reshape_as(x).to(x.dtype)
    return (
        torch.where(good[..., None], x, normal),
        torch.where(good[..., None], u, torch.full_like(u, 0.70036)),
        torch.where(good[..., None], y, normal),
        good,
    )


class DeviceContext:
    """固定长度 GPU 历史；动作选择前更新 z，执行后再写入当前转移。"""

    def __init__(self, batch, device, cfg):
        self.cfg = cfg
        w = cfg["window"]
        self.cursor = 0
        self.seen = False
        self.z = torch.zeros(batch, 4, device=device)
        self.x = initial(batch * w, device).reshape(batch, w, 17)
        self.y = self.x.clone()
        self.normal = self.x.clone()
        self.u = torch.full((batch, w, 4), 0.70036, device=device)
        self.mask = torch.zeros(batch, w, dtype=torch.bool, device=device)

    def reset(self, mask):
        self.z = torch.where(mask[:, None], torch.zeros_like(self.z), self.z)
        self.mask &= ~mask[:, None]

    @torch.no_grad()
    def observe(self, x, u, y, valid):
        x, u, y, valid = sanitize_transition(x, u, y, valid, self.normal[:, 0])
        k = self.cursor
        self.x[:, k] = x
        self.u[:, k] = u
        self.y[:, k] = y
        self.mask[:, k] = valid
        self.cursor = (k + 1) % self.cfg["window"]
        self.seen = True

    def update(self, model):
        if not self.seen:
            return self.z
        with torch.enable_grad():
            code = self.z.detach().requires_grad_(True)
            for _ in range(self.cfg["adapt_steps"]):
                x, u, y, mask = sanitize_transition(
                    self.x, self.u, self.y, self.mask, self.normal
                )
                pred = model(x, u, code[:, None].expand(-1, self.cfg["window"], -1))
                losses = (residual(pred, y) / model.scale).square().mean(-1)
                loss = (
                    torch.where(mask, losses, torch.zeros_like(losses)).sum(1)
                    / mask.sum(1).clamp_min(1)
                ).sum()
                grad = torch.autograd.grad(loss, code)[0]
                torch._assert_async(
                    torch.isfinite(grad).all(), "Nonfinite context gradient"
                )
                code = (
                    (code - self.cfg["adapt_lr"] * grad.clamp(-1, 1))
                    .clamp(-2, 2)
                    .detach()
                    .requires_grad_(True)
                )
        self.z = code.detach()
        return self.z


class DeviceReplay:
    """按完整采集块保留样本，避免多步模型标签跨越回合边界。"""

    def __init__(self, capacity_steps, num_envs, device, horizon):
        self.capacity = capacity_steps
        self.num_envs = num_envs
        self.device = device
        self.horizon = horizon
        self.data = {}
        self.length = 0
        self.cursor = 0
        self._sample_source = None
        self.next_uid = 0
        self.block_steps = None

    def add(self, block):
        n = block["x"].shape[0]
        if n < 1 or n > self.capacity or self.capacity % n:
            raise ValueError("Replay must retain whole collection blocks")
        if self.block_steps is not None and n != self.block_steps:
            raise ValueError("Variable block length would truncate causal history")
        self.block_steps = n
        block = {
            **block,
            "uid": torch.arange(
                self.next_uid, self.next_uid + n * self.num_envs, device=self.device
            ).reshape(n, self.num_envs),
        }
        self.next_uid += n * self.num_envs
        if n > self.capacity:
            raise ValueError("Replay capacity smaller than collection block")
        if not self.data:
            self.data = {
                k: torch.zeros(
                    (self.capacity, *v.shape[1:]), dtype=v.dtype, device=self.device
                )
                for k, v in block.items()
            }
        idx = (torch.arange(n, device=self.device) + self.cursor) % self.capacity
        for k, v in block.items():
            self.data[k][idx] = v.detach()
        self.cursor = (self.cursor + n) % self.capacity
        self.length = min(self.capacity, self.length + n)

    def chronological(self):
        start = (self.cursor - self.length) % self.capacity
        idx = (torch.arange(self.length, device=self.device) + start) % self.capacity
        return {k: v[idx] for k, v in self.data.items()}

    def update_contexts(self, codes):
        start = (self.cursor - self.length) % self.capacity
        idx = (torch.arange(self.length, device=self.device) + start) % self.capacity
        self.data["z"][idx] = codes

    def state_dict(self):
        return dict(
            data=self.data,
            length=self.length,
            cursor=self.cursor,
            next_uid=self.next_uid,
            capacity=self.capacity,
            num_envs=self.num_envs,
            horizon=self.horizon,
            block_steps=self.block_steps,
        )

    def load_state_dict(self, state):
        if (state["capacity"], state["num_envs"], state["horizon"]) != (
            self.capacity,
            self.num_envs,
            self.horizon,
        ):
            raise ValueError("Replay shape/protocol differs from checkpoint")
        self.data = state["data"]
        self.length = state["length"]
        self.cursor = state["cursor"]
        self.next_uid = state["next_uid"]
        self.block_steps = state["block_steps"]
        self._sample_source = None

    def prepare(self, data, weights, horizon=None):
        t, b = data["done"].shape
        h = self.horizon if horizon is None else horizon
        if not isinstance(h, int) or not 1 <= h <= self.horizon:
            raise ValueError("Invalid replay sampling horizon")
        count = t - h + 1
        if count < 1:
            raise ValueError("Not enough transitions")
        valid = torch.ones(count, b, dtype=torch.bool, device=self.device)
        for k in range(h):
            valid &= data["valid"][k : k + count]
            if k < h - 1:
                valid &= ~data["done"][k : k + count]
            if k > 0:
                valid &= ~data["start"][k : k + count]
            valid &= data["phase"][k : k + count] == data["phase"][:count]
        group = data["domain"][:count] * 2 + data["task"][:count].long()
        counts = torch.zeros(weights.numel() * 2, device=self.device).scatter_add_(
            0, group.flatten(), valid.flatten().float()
        )
        probs = valid * weights[data["domain"][:count]] / counts[group].clamp_min(1)
        if not (
            torch.isfinite(weights).all() & (weights >= 0).all() & (weights.sum() > 0)
        ).item():
            raise ValueError("Invalid sampling weights")
        if not ((counts > 0) | (weights.repeat_interleave(2) == 0)).all().item():
            raise RuntimeError(
                "Missing physical/task group: cannot apply declared TILT distribution"
            )
        self._sample_source = data
        self._probabilities = probs.flatten()
        self._sample_weights = weights
        self._sample_signature = self.signature(data, weights, h)
        self._sample_horizon = h

    @staticmethod
    def signature(data, weights, horizon):
        return (
            id(data),
            id(weights),
            horizon,
            weights._version,
            *(
                data[k]._version
                for k in ("valid", "done", "start", "phase", "domain", "task")
            ),
        )

    def sample(self, data, weights, batch, horizon=None, fields=None, sequence=True):
        h = self.horizon if horizon is None else horizon
        if self._sample_source is not data or getattr(
            self, "_sample_signature", None
        ) != self.signature(data, weights, h):
            self.prepare(data, weights, h)
        b = data["done"].shape[1]
        idx = torch.multinomial(self._probabilities, batch, replacement=True)
        row = idx // b
        col = idx % b
        result = {k: data[k][row, col] for k in (data if fields is None else fields)}
        if not sequence:
            return result
        times = row[:, None] + torch.arange(h, device=row.device)
        columns = col[:, None]
        result["sequence_u"] = data["u"][times, columns]
        result["sequence_y"] = data["y"][times, columns]
        return result

    def model_batch(self, data, weights, batch):
        return self.sample(data, weights, batch, fields=("x", "z"))

    def policy_batch(self, data, weights, batch):
        return self.sample(
            data,
            weights,
            batch,
            horizon=1,
            fields=("x", "prev", "z", "time", "task", "uid", "r", "rn"),
            sequence=False,
        )

    def cloning_batch(self, data, weights, batch):
        return self.sample(
            data,
            weights,
            batch,
            horizon=1,
            fields=("x", "r", "z", "prev", "u"),
            sequence=False,
        )


def refresh_contexts(model, data, cfg):
    """Current frozen-model replay; collection blocks start at reset (recorded start)."""
    ctx = DeviceContext(data["x"].shape[1], data["x"].device, cfg)
    codes = []
    for t in range(data["x"].shape[0]):
        reset = data["start"][t]
        ctx.reset(reset)
        # 先记录决策时可用的上下文，再观察该步结果，防止未来信息泄漏。
        codes.append(ctx.update(model).clone())
        ctx.observe(data["x"][t], data["u"][t], data["y"][t], data["valid"][t])
    return torch.stack(codes)


class DeviceMargin:
    """独立校准集上的最大误差半径；不等同于全状态域误差保证。"""

    def __init__(self, device):
        self.epsilon = torch.zeros((), device=device)
        self.available = False

    def require_available(self):
        if not self.available:
            raise RuntimeError("Calibration required before constrained selection")
        torch._assert_async(
            torch.isfinite(self.epsilon) & (self.epsilon >= 0),
            "Invalid empirical radius",
        )

    @torch.no_grad()
    def calibrate(self, model, data, code, padding, quantile, chunk_size=4096):
        """Reduce exact empirical maxima in bounded chunks; never concatenate datasets."""
        if quantile != 1.0 or chunk_size < 1:
            raise ValueError("Use quantile=1 and a positive calibration chunk")
        datasets = (
            [(data, code)]
            if isinstance(data, dict)
            else list(zip(data, code, strict=True))
        )
        device = self.epsilon.device
        peak = torch.zeros((), device=device)
        count = torch.zeros((), dtype=torch.long, device=device)
        minimum = torch.full((4,), torch.inf, device=device)
        maximum = -minimum
        first = datasets[0][0]
        grouped = "domain" in first
        if grouped:
            domains = getattr(self, "num_domains", first["x"].shape[1])
            counts = torch.zeros(4 * domains, device=device)
            errors = torch.zeros_like(counts)
            roles = torch.zeros(16 * domains, device=device)
        for dataset, codes in datasets:
            flat = {k: v.reshape(-1, *v.shape[2:]) for k, v in dataset.items()}
            codes = codes.reshape(-1, 4)
            for start in range(0, len(codes), chunk_size):
                sl = slice(start, start + chunk_size)
                x, u, y, valid = sanitize_transition(
                    flat["x"][sl], flat["u"][sl], flat["y"][sl], flat["valid"][sl]
                )
                pred = model(x, u, codes[sl])
                rn = flat["rn"][sl]
                err = (error(pred, rn) - error(y, rn)).norm(dim=-1)
                measured = torch.where(valid, err, torch.zeros_like(err))
                peak = torch.maximum(peak, measured.amax())
                count += valid.sum()
                minimum = torch.minimum(
                    minimum,
                    torch.where(valid[:, None], u, torch.full_like(u, torch.inf)).amin(
                        0
                    ),
                )
                maximum = torch.maximum(
                    maximum,
                    torch.where(valid[:, None], u, torch.full_like(u, -torch.inf)).amax(
                        0
                    ),
                )
                if grouped:
                    group = (
                        flat["domain"][sl] * 4
                        + flat["task"][sl].long() * 2
                        + flat["phase"][sl].long()
                    )
                    counts.scatter_add_(0, group, valid.float())
                    errors.scatter_reduce_(0, group, measured, reduce="amax")
                    if "proposal_role" in flat:
                        roles.scatter_add_(
                            0, group * 4 + flat["proposal_role"][sl], valid.float()
                        )
        eps = peak + padding
        self.epsilon.copy_(
            torch.where(
                (count > 0) & torch.isfinite(eps), eps, torch.full_like(eps, torch.inf)
            )
        )
        self.available = True
        self.coverage = dict(
            valid_transitions=count, action_min=minimum, action_max=maximum
        )
        if grouped:
            self.coverage.update(group_counts=counts, group_max_error=errors)
            if "proposal_role" in first:
                self.coverage["proposal_group_counts"] = roles

    def feasibility(self, clf, cfg):
        p = clf.matrix()
        norm = (
            torch.linalg.vector_norm(p)
            if cfg.get("frobenius_margin", False)
            else torch.linalg.matrix_norm(p, ord=2)
        )
        floor = self.epsilon.new_full((), floor_value(cfg))
        lower = norm * self.epsilon.square() - floor + cfg["numeric_margin"]
        return {
            "origin_margin_lower_bound": lower.detach(),
            "origin_impossible": (lower >= 0).detach(),
            "origin_epsilon_ceiling": (
                (floor - cfg["numeric_margin"]).clamp_min(0) / norm
            )
            .sqrt()
            .detach(),
        }


class CounterexampleBank:
    """Persistent transition identities + offsets; current z resolved from refreshed replay."""

    def __init__(self, capacity, device):
        self.uid = torch.full((capacity,), -1, dtype=torch.long, device=device)
        self.delta = torch.zeros(capacity, 6, device=device)
        self.positive = torch.zeros(capacity, dtype=torch.bool, device=device)
        self.cursor = 0

    def add(self, uid, delta, violation):
        n = min(len(uid), len(self.uid))
        idx = (torch.arange(n, device=uid.device) + self.cursor) % len(self.uid)
        yes = (violation[:n].detach() > 0) & torch.isfinite(violation[:n])
        self.uid[idx] = torch.where(yes, uid[:n], self.uid[idx])
        self.delta[idx] = torch.where(yes[:, None], delta[:n].detach(), self.delta[idx])
        self.positive[idx] |= yes
        self.cursor = (self.cursor + n) % len(self.uid)

    def replay(self, data, batch, fraction=0.25):
        if not 0 <= fraction <= 1:
            raise ValueError("Counterexample fraction must be in [0,1]")
        count = len(batch["x"])
        quota = int(count * fraction)
        result = dict(batch)
        delta = torch.zeros(count, 6, device=self.uid.device)
        replayed = torch.zeros(count, dtype=torch.bool, device=self.uid.device)
        if quota:
            flat = data["uid"].flatten()
            positions = torch.searchsorted(flat, self.uid).clamp_max(len(flat) - 1)
            matches = self.positive & (flat[positions] == self.uid)
            pick = torch.multinomial(matches.float() + 1e-12, quota, replacement=True)
            index = positions[pick]
            live = matches[pick]
            for key in (k for k in result if k in data):
                value = data[key].reshape(-1, *data[key].shape[2:])[index]
                shape = (quota,) + (1,) * (value.ndim - 1)
                prefix = torch.where(live.reshape(shape), value, batch[key][:quota])
                result[key] = torch.cat((prefix, batch[key][quota:]), 0)
            delta[:quota] = torch.where(
                live[:, None], self.delta[pick], torch.zeros_like(self.delta[pick])
            )
            replayed[:quota] = live
        result.update(delta=delta, counterexample_replayed=replayed, policy_only=True)
        return result

    def state_dict(self):
        return dict(
            uid=self.uid, delta=self.delta, positive=self.positive, cursor=self.cursor
        )

    def load_state_dict(self, state):
        self.uid = state["uid"]
        self.delta = state["delta"]
        self.positive = state["positive"]
        self.cursor = state["cursor"]


class Learner:
    def __init__(self, model, actor, clf, margin, cfg):
        self.model, self.actor, self.clf, self.margin, self.cfg = (
            model,
            actor,
            clf,
            margin,
            cfg,
        )
        self.optimizers = [
            torch.optim.Adam(
                obj.parameters(),
                lr=lr,
                foreach=True,
                capturable=next(obj.parameters()).device.type == "cuda",
            )
            for obj, lr in ((model, 0.001), (actor, 0.0003), (clf, 0.001))
        ]
        self.metrics = {}
        self.bank = CounterexampleBank(
            cfg["counterexample_capacity"], next(model.parameters()).device
        )

    def freeze_model(self):
        for p in self.model.parameters():
            p.requires_grad_(False)

    def model_update(self, batch):
        if batch.get("policy_only", False):
            raise ValueError(
                "Counterexample policy batch has no consistent multi-step model labels"
            )
        for p in self.model.parameters():
            p.requires_grad_(True)
        pred = batch["x"]
        sample_loss = torch.zeros(
            pred.shape[0], device=pred.device, dtype=pred.dtype
        )
        for k in range(batch["sequence_u"].shape[1]):
            pred = self.model(pred, batch["sequence_u"][:, k], batch["z"])
            per_sample = (
                (residual(pred, batch["sequence_y"][:, k]) / self.model.scale) ** 2
            ).mean(-1)
            sample_loss = sample_loss + per_sample / (k + 1)
        tail_fraction = self.cfg.get("model_tail_fraction", 1.0)
        tail_count = max(1, math.ceil(sample_loss.numel() * tail_fraction))
        loss = sample_loss.topk(tail_count, sorted=False).values.mean()
        optimize(loss, self.model, self.optimizers[0])
        self.metrics["model_loss"] = loss.detach()
        self.metrics["model_mean_loss"] = sample_loss.mean().detach()
        self.metrics["model_tail_loss"] = loss.detach()
        self.freeze_model()

    def bc_update(self, batch):
        pred = self.actor(batch["x"], batch["r"], batch["z"], batch["prev"])
        loss = (pred - batch["u"]).square().mean()
        optimize(loss, self.actor, self.optimizers[1])
        self.metrics["bc_loss"] = loss.detach()

    def violation(self, x, u, z, r, rn):
        p = self.clf.matrix()
        e = error(x, r)
        en = error(self.model(x, u, z), rn)
        threshold = torch.maximum(
            self.cfg["planner"]["contraction"] * (e @ p * e).sum(-1),
            e.new_tensor(floor_value(self.cfg["planner"])),
        )
        eps = self.margin.epsilon
        margin = (
            2 * (en @ p).norm(dim=-1) * eps
            + (
                torch.linalg.vector_norm(p)
                if self.cfg["planner"].get("frobenius_margin", False)
                else torch.linalg.matrix_norm(p, ord=2)
            )
            * eps.square()
        )
        return (en @ p * en).sum(-1) + margin - threshold

    def policy_update(self, batch, enable_clf):
        self.freeze_model()
        x = batch["x"].clone()
        delta = batch.get("delta", torch.zeros_like(x[:, :6]))
        x[:, :6] += delta
        last = batch["prev"]
        z = batch["z"]
        loss = 0.0
        for p in self.clf.parameters():
            p.requires_grad_(False)
        for k in range(self.cfg["actor_horizon"]):
            r = batch_refs(batch["time"] + k, batch["task"])
            rn = batch_refs(batch["time"] + k + 1, batch["task"])
            lo, hi = input_bounds(last, self.cfg["planner"])
            u = self.actor(x, r, z, last).clamp(lo, hi)
            nxt = self.model(x, u, z)
            loss += DT * stage_cost(x, r, u, last).mean()
            if enable_clf:
                loss += (
                    enable_clf
                    * 10
                    * torch.relu(
                        self.violation(x, u, z, r, rn)
                        + self.cfg["planner"]["numeric_margin"]
                    )
                    .square()
                    .mean()
                )
            x = nxt
            last = u
        loss += error(x, rn).square().mean()
        optimize(loss, self.actor, self.optimizers[1])
        for p in self.clf.parameters():
            p.requires_grad_(True)
        if not enable_clf:
            self.metrics["actor_loss"] = loss.detach()
            return
        candidate = batch["x"].detach().clone()
        delta = (
            batch.get("delta", torch.zeros_like(candidate[:, :6]))
            + 0.03 * torch.randn_like(candidate[:, :6])
        ).clamp(-0.15, 0.15)
        candidate[:, :6] += delta
        with torch.no_grad():
            lo, hi = input_bounds(batch["prev"], self.cfg["planner"])
            u = self.actor(candidate, batch["r"], z, batch["prev"]).clamp(lo, hi)
        violation = self.violation(candidate, u, z, batch["r"], batch["rn"])
        self.bank.add(batch["uid"], delta, violation)
        lv = enable_clf * (
            torch.relu(violation + self.cfg["planner"]["numeric_margin"])
            .square()
            .mean()
            + 0.01
            * (self.clf.matrix() - torch.eye(12, device=x.device) / 12).square().mean()
        )
        optimize(lv, self.clf, self.optimizers[2])
        self.metrics.update(
            actor_loss=loss.detach(),
            clf_loss=lv.detach(),
            counterexample_entries=self.bank.positive.sum().detach(),
        )


def tilt_update(returns, domain, done, weights, beta, ready):
    total = torch.zeros_like(weights).scatter_add_(
        0, domain, torch.where(done, returns, 0.0)
    )
    counts = torch.zeros_like(weights).scatter_add_(0, domain, done.to(weights.dtype))
    mean = total / counts.clamp_min(1)
    sd = mean.std(correction=0)
    flat = sd <= 1e-08
    proposal = torch.softmax(beta * (mean.mean() - mean) / sd.clamp_min(1e-08), 0)
    eligible = ready & (counts > 0).all() & torch.isfinite(mean).all()
    new = torch.where(eligible, proposal, weights)
    kl = (
        proposal
        * (
            proposal.clamp_min(1e-12).log()
            + torch.log(proposal.new_tensor(len(weights)))
        )
    ).sum()
    target = min(1.0, math.log(len(weights)))
    return (
        new,
        torch.where(
            eligible & ~flat,
            (beta * torch.exp(0.2 * (target - kl))).clamp(0.001, 10.0),
            beta,
        ),
    )


def checked_clip(parameters):
    norm = torch.nn.utils.clip_grad_norm_(parameters, 1.0, foreach=True)
    torch._assert_async(
        torch.isfinite(norm), "Nonfinite gradient: optimizer step refused"
    )
    return norm


def optimize(loss, network, optimizer):
    torch._assert_async(torch.isfinite(loss), "Nonfinite loss: optimizer step refused")
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    checked_clip(network.parameters())
    optimizer.step()
