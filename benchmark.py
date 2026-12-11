"""Real CUDA throughput measurement; no CPU production fallback."""

import argparse
import json
import time
from pathlib import Path

import torch

from mbrl.algorithm import DeviceContext, DeviceMargin
from envs.quadrotor import QuadrotorVecEnv
from mbrl.models import CLF, Actor, Planner, WorldModel
from train import select_chunked
from mbrl.utils import teacher


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--num-envs", type=int, default=1024)
    p.add_argument("--steps", type=int, default=300)
    p.add_argument("--prepare-steps", type=int, default=30)
    p.add_argument(
        "--mode", choices=["teacher", "actor_unfiltered", "full"], default="teacher"
    )
    p.add_argument("--checkpoint")
    p.add_argument("--chunk", type=int, default=256)
    p.add_argument("--output", required=True)
    args = p.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable: benchmark cannot run")
    c = json.loads(
        (Path(__file__).resolve().parent / "configs/default.json").read_text()
    )
    ex = c.pop("gpu")
    device = torch.device("cuda:0")
    ck = (
        torch.load(args.checkpoint, map_location=device, weights_only=True)
        if args.checkpoint
        else None
    )
    if ck is not None:
        c = ck["config"]
    domains = len(ck["weights"]) if ck is not None else ex["num_domains"]
    env = QuadrotorVecEnv(
        c, args.num_envs, device, num_domains=domains, auto_reset=False
    )
    model = WorldModel().to(device)
    actor = Actor().to(device)
    clf = CLF().to(device)
    margin = DeviceMargin(device)
    if args.mode == "full" and (not args.checkpoint):
        raise ValueError("Full planner benchmark requires calibrated checkpoint")
    if args.checkpoint:
        for key, obj in [("model", model), ("actor", actor), ("clf", clf)]:
            obj.load_state_dict(ck[key])
        margin.epsilon.copy_(ck["epsilon"])
        margin.available = True
    for obj in (model, actor, clf):
        for param in obj.parameters():
            param.requires_grad_(False)
    ctx = DeviceContext(env.num_envs, device, c)
    planner = Planner(c["planner"], margin)
    reset = torch.ones(env.num_envs, dtype=torch.bool, device=device)
    cohort_tick = 0
    valid_steps = torch.zeros((), device=device)
    rejections = torch.zeros((), device=device)
    post_fault = torch.zeros((), device=device)

    def step():
        nonlocal reset, cohort_tick
        if cohort_tick == env.max_episode_length:
            env.reset()
            reset = torch.ones_like(reset)
            cohort_tick = 0
        cohort_tick += 1
        ctx.reset(reset)
        z = ctx.update(model)
        x = env.x.clone()
        refs = env.refs(c["planner"]["horizon"])
        with torch.no_grad():
            valid = None
            if args.mode == "teacher":
                u = teacher(x, refs[:, 0], env.episode_length_buf, env.tracking)
            else:
                d = select_chunked(
                    planner,
                    model,
                    actor,
                    clf,
                    x,
                    refs,
                    z,
                    env.previous,
                    args.chunk,
                    args.mode,
                    generator=env.control_generator,
                )
                u = d.action
                valid = d.valid
            _, _, done, extra = env.step(u, valid)
            y = extra["transition"]["x_next"]
            finite = extra["transition"]["executed"] & torch.isfinite(y).all(-1)
            valid_steps.add_(finite.sum())
            rejections.add_(extra["episode"]["rejected"].sum())
            post_fault.add_((finite & extra["transition"]["phase"]).sum())
            ctx.observe(x, extra["transition"]["u"], y, finite)
            reset = done

    for _ in range(args.prepare_steps):
        step()
    torch.cuda.synchronize()
    # 准备阶段不计入计时与转移计数；两端同步 GPU 后再读墙钟时间。
    valid_steps.zero_()
    rejections.zero_()
    post_fault.zero_()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    for _ in range(args.steps):
        step()
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    report = {
        "device": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "num_envs": args.num_envs,
        "mode": args.mode,
        "steps": args.steps,
        "wall_s": elapsed,
        "dispatched_slot_steps_per_s": args.steps * args.num_envs / elapsed,
        "valid_transitions_per_s": valid_steps.item() / elapsed,
        "rejected_before_execution": rejections.item(),
        "timed_post_fault_transitions": post_fault.item(),
        "batch_control_ms": 1000 * elapsed / args.steps,
        "peak_torch_allocated_bytes": torch.cuda.max_memory_allocated(),
        "scope": "prepared steady-state with context+policy/planner+Genesis+cohort reset; excludes initialization/checkpoint",
        "memory_limit": "PyTorch allocator only; inspect nvidia-smi for Genesis/native allocations",
        "safety": "throughput only; no success or safety claim",
    }
    dest = Path(args.output)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(report, indent=2))
    print(json.dumps(report))


if __name__ == "__main__":
    main()
