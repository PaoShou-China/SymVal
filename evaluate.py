"""Independent held-out evaluation."""

import argparse
import json
from pathlib import Path

import torch

from mbrl.algorithm import DeviceMargin
from envs.quadrotor import QuadrotorVecEnv
from mbrl.models import CLF, Actor, WorldModel
from train import collect
from mbrl.utils import fingerprint


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--num-envs", type=int, default=1024)
    p.add_argument("--seed", type=int, default=91000)
    p.add_argument("--chunk", type=int, default=256)
    p.add_argument("--efficiency-low", type=float, default=0.7)
    p.add_argument("--efficiency-high", type=float, default=0.8)
    args = p.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required; no CPU evaluation fallback")
    if not 0 < args.efficiency_low <= args.efficiency_high <= 1:
        raise ValueError("Invalid efficiency interval")
    device = torch.device("cuda:0")
    state = torch.load(args.checkpoint, map_location=device, weights_only=True)
    if state["schema"] not in ("genesis-gpu-v1", "genesis-gpu-v2", "genesis-gpu-v3"):
        raise ValueError("Requires Genesis GPU checkpoint")
    c = state["config"]
    model = WorldModel().to(device)
    actor = Actor().to(device)
    clf = CLF().to(device)
    for key, obj in [("model", model), ("actor", actor), ("clf", clf)]:
        obj.load_state_dict(state[key])
        obj.eval()
        for param in obj.parameters():
            param.requires_grad_(False)
    margin = DeviceMargin(device)
    margin.epsilon.copy_(state["epsilon"])
    margin.available = True
    env = QuadrotorVecEnv(
        c,
        args.num_envs,
        device,
        num_domains=len(state["weights"]),
        efficiency_range=(args.efficiency_low, args.efficiency_high),
    )
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    results = {}
    raw = {}
    # 各模式重置相同随机流，按每个环境的首回合进行公平比较。
    for mode in ("teacher", "actor_unfiltered", "actor_clf", "frozen", "full"):
        torch.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)
        env.generator.manual_seed(args.seed)
        env.control_generator.manual_seed(args.seed + 1)
        data, stats = collect(
            env,
            model,
            actor,
            clf,
            margin,
            c,
            c["episode_steps"],
            mode,
            args.chunk,
            store_transitions=False,
        )
        first = stats["done"] & (stats["done"].long().cumsum(0) == 1)
        total = first.sum()
        ret = (stats["return"] * first).sum(0)
        per_domain = torch.zeros(env.num_domains, device=device).scatter_add_(
            0, env.domain, ret
        ) / (env.num_envs // env.num_domains)
        tail = lower_tail_mean(per_domain, 0.1)
        result = {
            "success_rate": stats["success_rate"],
            "failures": (stats["failed"] & first).sum(),
            "first_episodes": total,
            "rejected_before_execution": stats["rejected"].sum(),
            "return_mean": ret.mean(),
            "lower_tail_configuration_return": tail,
        }
        results[mode] = {k: v.item() for k, v in result.items()}
        raw[mode] = {"metrics": stats, "domain": env.domain, "task": env.tracking}
    torch.save(raw, output / "episodes.pt")
    report = {
        "checkpoint_provenance": state.get("provenance"),
        "evaluation_provenance": fingerprint(),
        "results": results,
        "seed": args.seed,
        "efficiency_range": [args.efficiency_low, args.efficiency_high],
        "evidence": "GPU empirical only; held-out efficiency; no calibrated uniform error bound",
        "tail_warning": f"{env.num_domains} domains; effective 10% tail count {env.num_domains * 0.1:g}; development estimate only",
        "protocol": "first episode per env, equal domains and both tasks; failed episodes retained",
    }
    (output / "evaluation.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report))


def lower_tail_mean(values, alpha):
    if values.ndim != 1 or not len(values) or (not 0 < alpha <= 1):
        raise ValueError("Invalid tail inputs")
    ordered = values.sort().values
    mass = alpha * len(values)
    whole = int(mass)
    fraction = mass - whole
    total = ordered[:whole].sum()
    if fraction:
        total = total + fraction * ordered[whole]
    return total / mass


if __name__ == "__main__":
    main()
