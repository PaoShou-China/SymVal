"""Shared tensor mathematics, references, timing and source provenance."""

import hashlib
import time
from contextlib import contextmanager
from functools import lru_cache
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import torch
from torch import nn

DT = 0.02


def quat_mul(a, b):
    w, x, y, z = a.unbind(-1)
    W, X, Y, Z = b.unbind(-1)
    return torch.stack(
        (
            w * W - x * X - y * Y - z * Z,
            w * X + x * W + y * Z - z * Y,
            w * Y - x * Z + y * W + z * X,
            w * Z + x * Y - y * X + z * W,
        ),
        -1,
    )


def rotation(q):
    q = q / q.norm(dim=-1, keepdim=True).clamp_min(1e-09)
    w, x, y, z = q.unbind(-1)
    return torch.stack(
        (
            1 - 2 * (y * y + z * z),
            2 * (x * y - z * w),
            2 * (x * z + y * w),
            2 * (x * y + z * w),
            1 - 2 * (x * x + z * z),
            2 * (y * z - x * w),
            2 * (x * z - y * w),
            2 * (y * z + x * w),
            1 - 2 * (x * x + y * y),
        ),
        -1,
    ).reshape(*q.shape[:-1], 3, 3)


def initial(batch, device="cpu"):
    x = torch.zeros(batch, 17, device=device)
    x[:, 2] = 1.0
    x[:, 6] = 1.0
    x[:, 13:] = 0.7
    return x


def features(x, u):
    return torch.cat(
        (x[..., :6], rotation(x[..., 6:10]).flatten(-2), x[..., 10:17], u), -1
    )


def residual(a, b):
    qa = a[..., 6:10]
    qb = b[..., 6:10]
    inv = torch.cat((qb[..., :1], -qb[..., 1:]), -1)
    q = quat_mul(inv, qa)
    q = q * torch.where(q[..., :1] >= 0, 1.0, -1.0)
    return torch.cat(
        (a[..., :6] - b[..., :6], 2 * q[..., 1:], a[..., 10:] - b[..., 10:]), -1
    )


def apply_residual(x, d):
    r = d[..., 6:9]
    angle = r.norm(dim=-1, keepdim=True)
    dq = torch.cat(
        (torch.cos(angle / 2), 0.5 * r * torch.sinc(angle / (2 * torch.pi))), -1
    )
    q = quat_mul(x[..., 6:10], dq)
    q = q / q.norm(dim=-1, keepdim=True).clamp_min(1e-09)
    return torch.cat(
        (
            x[..., :6] + d[..., :6],
            q,
            x[..., 10:13] + d[..., 9:12],
            (x[..., 13:] + d[..., 12:]).clamp(0, 1),
        ),
        -1,
    )


def mlp(d, o):
    return nn.Sequential(
        nn.Linear(d, 128), nn.SiLU(), nn.Linear(128, 128), nn.SiLU(), nn.Linear(128, o)
    )


@lru_cache(maxsize=16)
def _device_constants(device, dtype):
    return (
        torch.tensor([0, 0, 9.81], device=device, dtype=dtype),
        torch.tensor([1, -1, -1, -1], device=device, dtype=dtype),
        torch.tensor(
            [4] * 3 + [1] * 3 + [2] * 3 + [0.2] * 3, device=device, dtype=dtype
        ),
    )


def attitude_from_acc(a):
    force = a + _device_constants(a.device, a.dtype)[0]
    b3 = force / force.norm(dim=-1, keepdim=True).clamp_min(1e-08)
    heading = torch.zeros_like(b3)
    heading[..., 0] = 1
    b2 = torch.linalg.cross(b3, heading)
    b2 = b2 / b2.norm(dim=-1, keepdim=True).clamp_min(1e-08)
    b1 = torch.linalg.cross(b2, b3)
    r = torch.stack((b1, b2, b3), -1)
    w = 0.5 * (1 + r.diagonal(dim1=-2, dim2=-1).sum(-1)).clamp_min(1e-08).sqrt()
    q = torch.stack(
        (
            w,
            (r[..., 2, 1] - r[..., 1, 2]) / (4 * w),
            (r[..., 0, 2] - r[..., 2, 0]) / (4 * w),
            (r[..., 1, 0] - r[..., 0, 1]) / (4 * w),
        ),
        -1,
    )
    return q / q.norm(dim=-1, keepdim=True).clamp_min(1e-08)


def reference(t, tracking=True):
    t = torch.as_tensor(t)
    if not t.is_floating_point():
        t = t.float()
    a = 0.15 if tracking else 0.0
    w = 0.7

    def acceleration(s):
        return torch.stack(
            (
                -a * w * w * torch.sin(w * s),
                -a * w * w * torch.sin(w * s + 0.5),
                torch.zeros_like(s),
            ),
            -1,
        )

    p = torch.stack(
        (a * torch.sin(w * t), a * torch.sin(w * t + 0.5), torch.ones_like(t)), -1
    )
    v = torch.stack(
        (a * w * torch.cos(w * t), a * w * torch.cos(w * t + 0.5), torch.zeros_like(t)),
        -1,
    )
    q = attitude_from_acc(acceleration(t))
    eps = 0.001
    qm = attitude_from_acc(acceleration(t - eps))
    qp = attitude_from_acc(acceleration(t + eps))
    relative = quat_mul(qm * _device_constants(qm.device, qm.dtype)[1], qp)
    omega = relative[..., 1:] / eps
    return torch.cat((p, v, q, omega), -1)


def error(x, r):
    q = x[..., 6:10]
    qr = r[..., 6:10]
    relative = quat_mul(qr * _device_constants(qr.device, qr.dtype)[1], q)
    relative = relative * torch.where(relative[..., :1] >= 0, 1.0, -1.0)
    rr = rotation(q).transpose(-1, -2) @ rotation(qr)
    wr = (rr @ r[..., 10:13].unsqueeze(-1)).squeeze(-1)
    return torch.cat(
        (
            x[..., :3] - r[..., :3],
            x[..., 3:6] - r[..., 3:6],
            4 * relative[..., 1:],
            x[..., 10:13] - wr,
        ),
        -1,
    )


def stage_cost(x, r, u, prev):
    e = error(x, r)
    weights = _device_constants(e.device, e.dtype)[2]
    return (
        (e.square() * weights).sum(-1)
        + 0.1 * (u - 0.70036).square().sum(-1)
        + 0.1 * (u - prev).square().sum(-1)
    )


def floor_value(cfg):
    return 0.01 * cfg["target_error_radius"] ** 2


def input_bounds(previous, cfg):
    radius = cfg["max_action_rate"] * DT
    return ((previous - radius).clamp(0, 1), (previous + radius).clamp(0, 1))


def in_domain(x, r, cfg):
    e = error(x, r)
    return (
        torch.isfinite(x).all(-1)
        & (e[:, :3].norm(dim=-1) <= cfg["max_position_error"])
        & (e[:, 3:6].norm(dim=-1) <= cfg["max_velocity_error"])
        & (x[:, 10:13].norm(dim=-1) <= cfg["max_rate"])
        & (
            2 * torch.asin((e[:, 6:9].norm(dim=-1) / 4).clamp(0, 1))
            <= cfg["max_attitude_rad"]
        )
        & (x[:, 2] >= 0.1)
        & (x[:, 2] <= 3.0)
        & ((x[:, 6:10].norm(dim=-1) - 1).abs() <= 0.001)
        & (x[:, 13:] >= 0).all(-1)
        & (x[:, 13:] <= 1).all(-1)
    )


def goal_met(x, r, c):
    e = error(x, r)
    ang = 2 * torch.asin((e[:, 6:9].norm(dim=-1) / 4).clamp(0, 1))
    return (
        (e[:, :3].norm(dim=-1) <= c["success_position"])
        & (e[:, 3:6].norm(dim=-1) <= c["success_velocity"])
        & (ang <= c["success_attitude_rad"])
        & (e[:, 9:12].norm(dim=-1) <= c["success_rate"])
        & torch.isfinite(e).all(-1)
    )


def batch_refs(ticks, tracking):
    t = ticks * DT
    return torch.where(tracking[..., None], reference(t, True), reference(t, False))


@torch.no_grad()
def teacher(x, r, ticks, tracking):
    t = ticks * DT
    a = 0.15 * tracking
    w = 0.7
    ar = torch.stack(
        (
            -a * w * w * torch.sin(w * t),
            -a * w * w * torch.sin(w * t + 0.5),
            torch.zeros_like(t),
        ),
        -1,
    )
    gravity = torch.zeros_like(ar)
    gravity[:, 2] = 9.81
    force = ar + gravity - 4 * (x[:, :3] - r[:, :3]) - 3 * (x[:, 3:6] - r[:, 3:6])
    desired = rotation(attitude_from_acc(force - gravity))
    actual = rotation(x[:, 6:10])
    skew = desired.transpose(-1, -2) @ actual - actual.transpose(-1, -2) @ desired
    er = 0.5 * torch.stack((skew[:, 2, 1], skew[:, 0, 2], skew[:, 1, 0]), -1)
    tau = -0.12 * er - 0.045 * x[:, 10:13]
    f = (force * actual[:, :, 2]).sum(-1).clamp(0, 20)
    roll = tau[:, 0] / (4 * 0.707)
    pitch = tau[:, 1] / (4 * 0.707)
    yaw = tau[:, 2] / 0.4
    base = f / 20
    return (
        torch.stack(
            (
                base + roll - pitch + yaw,
                base + roll + pitch - yaw,
                base - roll + pitch + yaw,
                base - roll - pitch - yaw,
            ),
            -1,
        )
        .clamp(0, 1)
        .sqrt()
    )


class StageTimer:
    def __init__(self, device):
        self.device = device
        self.events = {}
        self.host = {}

    @contextmanager
    def measure(self, name):
        start = time.perf_counter()
        if self.device.type == "cuda":
            begin = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            begin.record()
        yield
        if self.device.type == "cuda":
            end.record()
            self.events.setdefault(name, []).append((begin, end))
        self.host[name] = self.host.get(name, 0.0) + time.perf_counter() - start

    def finish(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        return {
            "host_wall_s": self.host,
            "cuda_event_ms": {
                k: sum((a.elapsed_time(b) for a, b in values))
                for k, values in self.events.items()
            },
        }


def fingerprint():
    """记录恢复协议所依赖的代码、资产及运行时；不包含训练输出文件。"""
    root = Path(__file__).resolve().parent.parent
    files = [
        root / name
        for name in (
            "mbrl/__init__.py",
            "mbrl/models.py",
            "envs/__init__.py",
            "envs/quadrotor.py",
            "mbrl/algorithm.py",
            "train.py",
            "evaluate.py",
            "benchmark.py",
            "mbrl/utils.py",
            "envs/quadrotor.urdf",
        )
    ]
    try:
        genesis_version = version("genesis-world")
    except PackageNotFoundError:
        genesis_version = None
    return dict(
        genesis=genesis_version,
        source_sha256={
            p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in files
        },
        torch=str(torch.__version__),
        cuda_runtime=torch.version.cuda,
    )
