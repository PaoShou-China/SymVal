"""Training entry point, rollout collection, configuration and checkpoint boundaries."""

import argparse
import json
import math
from functools import partial
from pathlib import Path

import torch

from mbrl.algorithm import (
    DeviceContext,
    DeviceMargin,
    DeviceReplay,
    Learner,
    refresh_contexts,
    tilt_update,
)
from envs.quadrotor import QuadrotorVecEnv
from mbrl.models import CLF, Actor, Decision, Planner, WorldModel
from mbrl.utils import StageTimer, fingerprint, input_bounds, teacher


def validate_config(cfg):
    if cfg.get("schema_version") != 3 or cfg["bound_mode"] != "empirical":
        raise ValueError("GPU runner requires schema 3 and empirical bounds")
    positive_int = (
        "episode_steps",
        "model_horizon",
        "actor_horizon",
        "window",
        "adapt_steps",
        "counterexample_capacity",
        "success_hold_steps",
    )
    if any(type(cfg[k]) is not int or cfg[k] < 1 for k in positive_int):
        raise ValueError(
            "Positive integer horizons, buffers and episode lengths required"
        )
    if cfg["model_horizon"] >= cfg["episode_steps"]:
        raise ValueError("Model horizon exceeds usable episode")
    if (
        type(cfg.get("bc_pretrain_rounds", 1)) is not int
        or cfg.get("bc_pretrain_rounds", 1) < 0
    ):
        raise ValueError("Invalid BC pretraining length")
    for key in (
        "adapt_lr",
        "failure_cost",
        "success_position",
        "success_velocity",
        "success_attitude_rad",
        "success_rate",
    ):
        if not math.isfinite(cfg[key]) or cfg[key] <= 0:
            raise ValueError(f"Invalid {key}")
    if (
        cfg["calibration_quantile"] != 1
        or not math.isfinite(cfg["calibration_padding"])
        or cfg["calibration_padding"] < 0
    ):
        raise ValueError("Use maximum-error calibration and nonnegative padding")
    for key in ("gate_min_success", "counterexample_fraction"):
        if not 0 <= cfg[key] <= 1:
            raise ValueError(f"Invalid {key}")
    tail_fraction = cfg.get("model_tail_fraction", 1.0)
    if not math.isfinite(tail_fraction) or not 0 < tail_fraction <= 1:
        raise ValueError("model_tail_fraction must be in (0, 1]")
    planner = cfg["planner"]
    if any(
        type(planner[k]) is not int or planner[k] < 1 for k in ("samples", "horizon")
    ):
        raise ValueError("Positive planner horizon and sample count required")
    for key in (
        "temperature",
        "target_error_radius",
        "numeric_margin",
        "max_position_error",
        "max_velocity_error",
        "max_rate",
        "max_attitude_rad",
        "max_action_rate",
    ):
        if not math.isfinite(planner[key]) or planner[key] <= 0:
            raise ValueError(f"Invalid planner {key}")
    if (
        not 0 < planner["contraction"] < 1
        or not math.isfinite(planner["noise"])
        or planner["noise"] < 0
    ):
        raise ValueError("Invalid contraction or proposal noise")


def validate_execution(run, cfg):
    keys = (
        "num_envs",
        "num_domains",
        "collect_steps",
        "iterations",
        "batch_size",
        "updates",
        "planner_chunk",
        "save_every",
    )
    if any(type(run[k]) is not int or run[k] < 1 for k in keys):
        raise ValueError("Positive execution budgets required")
    if run["num_envs"] % (2 * run["num_domains"]):
        raise ValueError("Environment count must cover every domain/task pair")
    if run["collect_steps"] < cfg["episode_steps"]:
        raise ValueError("Collection must cover a complete episode")


def select_chunked(
    planner, model, actor, clf, x, refs, z, prev, chunk, mode, generator=None
):
    parts = []
    for start in range(0, len(x), chunk):
        end = start + chunk
        parts.append(
            planner.select(
                model,
                actor,
                clf,
                x[start:end],
                refs[start:end],
                z[start:end],
                prev[start:end],
                mode=mode,
                generator=generator,
            )
        )
    return Decision(
        *(
            torch.cat([getattr(p, field) for p in parts])
            for field in Decision.__dataclass_fields__
        )
    )


def collect(
    env,
    model,
    actor,
    clf,
    margin,
    cfg,
    steps,
    mode="teacher",
    chunk=64,
    balanced=True,
    store_transitions=True,
):
    if mode not in (
        "teacher",
        "calibration",
        "exploration",
        "actor_unfiltered",
        "actor_clf",
        "frozen",
        "full",
    ):
        raise ValueError("Unknown collection mode")
    if (
        not isinstance(steps, int)
        or steps < 1
        or (not isinstance(chunk, int))
        or (chunk < 1)
    ):
        raise ValueError("Positive collection length and chunk required")
    saved_weights = env.sampling_weights
    saved_auto_reset = env.auto_reset
    env.auto_reset = False
    if balanced:
        env.sampling_weights = None
    try:
        env.reset()
        ctx = DeviceContext(env.num_envs, env.device, cfg)
        planner = Planner(cfg["planner"], margin)
        records = {}
        metrics = {}
        domains = env.domain.clone().expand(steps, -1)
        tasks = env.tracking.clone().expand(steps, -1)
        reset = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
        for tick in range(steps):
            ctx.reset(reset)
            # frozen 消融保留零上下文；其他模式只用执行前的历史适应。
            z = ctx.z if mode == "frozen" else ctx.update(model)
            x = env.x.clone()
            prev = env.previous.clone()
            ticks = env.episode_length_buf.clone()
            refs = env.refs(cfg["planner"]["horizon"])
            with torch.no_grad():
                valid = None
                role = torch.full(
                    (env.num_envs,),
                    0 if mode == "teacher" else 1,
                    dtype=torch.long,
                    device=env.device,
                )
                if mode == "teacher":
                    u = teacher(x, refs[:, 0], ticks, env.tracking)
                elif mode in ("calibration", "exploration"):
                    lo, hi = input_bounds(prev, cfg["planner"])
                    noisy = (
                        torch.rand(
                            env.num_envs,
                            device=env.device,
                            generator=env.control_generator,
                        )
                        < 0.5
                    )
                    noise = torch.where(
                        noisy[:, None],
                        0.1
                        * torch.randn(
                            prev.shape,
                            device=env.device,
                            generator=env.control_generator,
                        ),
                        torch.zeros_like(prev),
                    )
                    role = torch.where(noisy, 2, 1)
                    base = actor(x, refs[:, 0], z, prev)
                    if mode == "exploration":
                        use_teacher = (
                            torch.rand(
                                env.num_envs,
                                device=env.device,
                                generator=env.control_generator,
                            )
                            < 0.5
                        )
                        base = torch.where(
                            use_teacher[:, None],
                            teacher(x, refs[:, 0], ticks, env.tracking),
                            base,
                        )
                        role = torch.where(use_teacher, torch.where(noisy, 3, 0), role)
                    u = (base + noise).clamp(lo, hi)
                else:
                    d = select_chunked(
                        planner,
                        model,
                        actor,
                        clf,
                        x,
                        refs,
                        z,
                        prev,
                        chunk,
                        mode,
                        generator=env.control_generator,
                    )
                    u = d.action
                    valid = d.valid
                _, reward, done, extras = env.step(u, certificate_valid=valid)
                tr = extras["transition"]
                y = tr["x_next"]
                finite = (
                    tr["executed"]
                    & torch.isfinite(y).all(-1)
                    & torch.isfinite(x).all(-1)
                    & torch.isfinite(tr["u"]).all(-1)
                )
                if store_transitions:
                    record = dict(
                        x=x,
                        u=tr["u"],
                        y=y,
                        r=refs[:, 0],
                        rn=tr["r_next"],
                        prev=prev,
                        z=z,
                        time=ticks,
                        domain=tr["domain"],
                        task=tr["task"],
                        phase=tr["phase"],
                        done=done,
                        valid=finite,
                        start=reset,
                        proposal_role=role,
                        teacher=torch.full_like(done, mode == "teacher"),
                    )
                    write_step(records, record, tick, steps)
                write_step(metrics, extras["episode"], tick, steps)
                ctx.observe(x, tr["u"], y, finite)
                reset = done
        data = records if store_transitions else {"domain": domains, "task": tasks}
        metrics.update(
            first_episode_statistics(
                metrics, data["domain"], data["task"], env.num_domains
            )
        )
        return (data, metrics)
    finally:
        env.sampling_weights = saved_weights
        env.auto_reset = saved_auto_reset


def first_episode_statistics(metrics, domains, tasks, num_domains):
    done = metrics["done"]
    first = done & (done.long().cumsum(0) == 1)
    groups = domains * 2 + tasks.long()
    size = 2 * num_domains
    count = torch.zeros(size, device=done.device).scatter_add_(
        0, groups.flatten(), first.flatten().float()
    )
    good = torch.zeros_like(count).scatter_add_(
        0, groups.flatten(), (metrics["success"] & first).flatten().float()
    )
    return {
        "first": first,
        "completed": first.sum(),
        "success_rate": (good / count.clamp_min(1)).mean(),
        "group_completed": count,
        "group_success": good / count.clamp_min(1),
        "coverage_complete": (count > 0).all(),
    }


def write_step(buffer, values, tick, length):
    """Allocate once, then copy into fixed device storage; never stack a trajectory list."""
    if not buffer:
        buffer.update(
            {
                key: torch.empty(
                    (length, *value.shape), dtype=value.dtype, device=value.device
                )
                for key, value in values.items()
            }
        )
    for key, value in values.items():
        buffer[key][tick].copy_(value)


def stage_ready(metrics, env, cfg):
    return (
        metrics["coverage_complete"]
        & (metrics["completed"] == env.num_envs)
        & (metrics["success_rate"] >= cfg["gate_min_success"])
    )


def calibrate_policy(rollout, model, clf, margin, cfg, validation):
    policy_data, _ = rollout(mode="calibration")
    datasets = (validation, policy_data)
    margin.calibrate(
        model,
        datasets,
        tuple(d["z"] for d in datasets),
        cfg["calibration_padding"],
        cfg["calibration_quantile"],
    )
    if not torch.isfinite(margin.epsilon).item():
        raise RuntimeError("Invalid final empirical calibration")
    return margin.feasibility(clf=clf, cfg=cfg["planner"])


def train(
    cfg,
    env,
    output,
    iterations,
    steps,
    batch,
    updates,
    chunk,
    resume=None,
    save_every=1,
):
    if any(
        not isinstance(v, int) or v < 1
        for v in (iterations, steps, batch, updates, chunk, save_every)
    ):
        raise ValueError("Positive training budgets required")
    if steps < env.max_episode_length:
        raise ValueError("Training collection must include a complete episode")
    device = env.device
    model = WorldModel().to(device)
    actor = Actor().to(device)
    clf = CLF().to(device)
    margin = DeviceMargin(device)
    margin.num_domains = env.num_domains
    learner = Learner(model, actor, clf, margin, cfg)
    learner.freeze_model()
    rollout = partial(
        collect,
        env,
        model,
        actor,
        clf=clf,
        margin=margin,
        cfg=cfg,
        steps=steps,
        chunk=chunk,
    )
    replay = DeviceReplay(steps * 4, env.num_envs, device, cfg["model_horizon"])
    weights = torch.full((env.num_domains,), 1 / env.num_domains, device=device)
    beta = torch.tensor(1.0, device=device)
    source = fingerprint()
    protocol = dict(
        num_envs=env.num_envs,
        num_domains=env.num_domains,
        steps=steps,
        batch=batch,
        updates=updates,
        chunk=chunk,
        save_every=save_every,
        backend_substeps=env.backend.substeps,
        efficiency_range=list(env.efficiency_range),
    )
    if resume is not None:
        if resume.get("schema") != "genesis-gpu-v3":
            raise ValueError(
                "Resume requires v3: earlier schemas lack independent environment/control RNG state"
            )
        if resume["config"] != cfg or resume["protocol"] != protocol:
            raise ValueError("Resume configuration/protocol mismatch")
        # 源码（包括注释）和物理资产均参与指纹，禁止悄悄改变恢复协议。
        if resume.get("provenance") != source:
            raise ValueError("Resume source/physics/runtime fingerprint mismatch")
        for key, obj in [("model", model), ("actor", actor), ("clf", clf)]:
            obj.load_state_dict(resume[key])
        for optimizer, saved in zip(learner.optimizers, resume["optimizers"]):
            optimizer.load_state_dict(saved)
        learner.bank.load_state_dict(resume["counterexamples"])
        replay.load_state_dict(resume["replay"])
        validation = resume["validation"]
        demonstrations = resume["demonstrations"]
        weights = resume["weights"]
        beta = resume["beta"]
        logs = resume["logs"]
        start = resume["next_iteration"]
        margin.epsilon.copy_(resume["epsilon"])
        margin.available = True
        torch.set_rng_state(resume["torch_rng"].cpu())
        if device.type == "cuda":
            torch.cuda.set_rng_state_all([s.cpu() for s in resume["cuda_rng"]])
        env.generator.set_state(resume["environment_rng"].cpu())
        env.control_generator.set_state(resume["control_rng"].cpu())
        env.sampling_weights = weights
    else:
        validation, _ = rollout(mode="teacher")
        demonstrations = None
        logs = []
        start = 0
    if (
        not isinstance(cfg.get("bc_pretrain_rounds", 1), int)
        or cfg.get("bc_pretrain_rounds", 1) < 0
    ):
        raise ValueError("Invalid BC pretraining length")
    if not 0 <= cfg.get("counterexample_fraction", 0.25) <= 1:
        raise ValueError("Invalid counterexample fraction")
    if iterations <= start:
        raise ValueError("Total iterations must exceed checkpoint next_iteration")
    for iteration in range(start, iterations):
        timer = StageTimer(device)
        learner.metrics = {}
        with timer.measure("collect"):
            data, _ = rollout(
                mode="full" if logs and logs[-1]["ready"] else "teacher", balanced=False
            )
            if demonstrations is None:
                demonstrations = {k: v.clone() for k, v in data.items()}
            replay.add(data)
            exploration, _ = rollout(mode="exploration", balanced=False)
            replay.add(exploration)
            data = replay.chronological()
        with timer.measure("model_updates"):
            for _ in range(updates):
                learner.model_update(replay.model_batch(data, weights, batch))
        with timer.measure("context_refresh"):
            data["z"] = refresh_contexts(model, data, cfg)
            replay.update_contexts(data["z"])
            validation["z"] = refresh_contexts(model, validation, cfg)
        with timer.measure("bc_pretrain"):
            if iteration < cfg.get("bc_pretrain_rounds", 1):
                demonstrations["z"] = refresh_contexts(model, demonstrations, cfg)
                for _ in range(updates):
                    learner.bc_update(
                        replay.cloning_batch(demonstrations, weights, batch)
                    )
        with timer.measure("unconstrained_policy"):
            for _ in range(updates):
                learner.policy_update(replay.policy_batch(data, weights, batch), 0.0)
        with timer.measure("actor_gate"):
            _, gate = rollout(mode="actor_unfiltered", store_transitions=False)
            actor_ready = stage_ready(gate, env, cfg)
        with timer.measure("calibration"):
            feasibility = calibrate_policy(rollout, model, clf, margin, cfg, validation)
        joint = bool((actor_ready & ~feasibility["origin_impossible"]).item())
        with timer.measure("joint_policy_clf"):
            if joint:
                for _ in range(updates):
                    sample = learner.bank.replay(
                        data,
                        replay.policy_batch(data, weights, batch),
                        cfg.get("counterexample_fraction", 0.25),
                    )
                    learner.policy_update(sample, 1.0)
        # 联合更新改变了策略/CLF，必须重新校准并检查最终版本。
        with timer.measure("final_calibration"):
            if joint:
                feasibility = calibrate_policy(
                    rollout, model, clf, margin, cfg, validation
                )
        with timer.measure("final_actor_gate"):
            if joint:
                _, gate = rollout(mode="actor_unfiltered", store_transitions=False)
                actor_ready = stage_ready(gate, env, cfg)
        # 未执行完整闭环时保留 None，日志中输出 null 而非虚假的零成功率。
        closed = None
        ready = torch.tensor(False, device=device)
        with timer.measure("closed_gate"):
            if bool((actor_ready & ~feasibility["origin_impossible"]).item()):
                closed_data, closed = rollout(mode="full", store_transitions=False)
                ready = stage_ready(closed, env, cfg)
        with timer.measure("tilt"):
            if closed is not None:
                weights, beta = tilt_update(
                    closed["return"].flatten(),
                    closed_data["domain"].flatten(),
                    closed["first"].flatten(),
                    weights,
                    beta,
                    ready,
                )
            env.sampling_weights = weights
        times = timer.finish()
        impossible = bool(feasibility["origin_impossible"].item())
        is_ready = bool(ready.item())
        stage = (
            "READY"
            if is_ready
            else "BLOCKED_MODEL_MARGIN"
            if impossible
            else "BLOCKED_CONTROL_GATE"
        )
        report = {
            "iteration": iteration,
            "actor_success": gate["success_rate"].item(),
            "closed_success": None if closed is None else closed["success_rate"].item(),
            "closed_evaluated": closed is not None,
            "ready": is_ready,
            "stage": stage,
            "epsilon": margin.epsilon.item(),
            "weights": weights.cpu().tolist(),
            "feasibility": {k: v.item() for k, v in feasibility.items()},
            "calibration": {k: v.cpu().tolist() for k, v in margin.coverage.items()},
            "timing": times,
            "valid_training_transitions": int(data["valid"].sum().item()),
            **{k: v.item() for k, v in learner.metrics.items()},
        }
        logs.append(report)
        print(json.dumps(report), flush=True)
        if (iteration + 1) % save_every == 0 or iteration + 1 == iterations:
            state = {
                "schema": "genesis-gpu-v3",
                "provenance": source,
                "config": cfg,
                "protocol": protocol,
                "next_iteration": iteration + 1,
                "model": model.state_dict(),
                "actor": actor.state_dict(),
                "clf": clf.state_dict(),
                "optimizers": [o.state_dict() for o in learner.optimizers],
                "replay": replay.state_dict(),
                "validation": validation,
                "demonstrations": demonstrations,
                "epsilon": margin.epsilon,
                "weights": weights,
                "beta": beta,
                "logs": logs,
                "counterexamples": learner.bank.state_dict(),
                "environment_rng": env.generator.get_state(),
                "control_rng": env.control_generator.get_state(),
                "torch_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state_all()
                if device.type == "cuda"
                else [],
                "resume": "full learner state restored; physical episodes restart; no exact Genesis solver-state claim",
            }
            torch.save(state, output / "checkpoint.tmp")
            (output / "checkpoint.tmp").replace(output / "checkpoint.pt")
        (output / "training.json").write_text(json.dumps(logs, indent=2))
    return state


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config")
    p.add_argument("--resume")
    p.add_argument("--output", required=True)
    p.add_argument("--num-envs", type=int)
    p.add_argument("--iterations", type=int)
    p.add_argument("--steps", type=int)
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required; no CPU fallback")
    device = torch.device(args.device)
    saved = (
        torch.load(args.resume, map_location=device, weights_only=True)
        if args.resume
        else None
    )
    if saved is not None:
        cfg = saved["config"]
        protocol = saved["protocol"]
        if args.config:
            requested = json.loads(Path(args.config).read_text())
            requested.pop("gpu", None)
            if requested != cfg:
                raise ValueError("Resume config differs")
        execution = dict(
            num_envs=protocol["num_envs"],
            num_domains=protocol["num_domains"],
            collect_steps=protocol["steps"],
            iterations=saved["next_iteration"] + 1,
            batch_size=protocol["batch"],
            updates=protocol["updates"],
            planner_chunk=protocol["chunk"],
            save_every=protocol["save_every"],
        )
    else:
        cfg_path = (
            Path(args.config)
            if args.config
            else Path(__file__).resolve().parent / "configs/default.json"
        )
        cfg = json.loads(cfg_path.read_text())
        execution = cfg.pop("gpu")
        torch.manual_seed(execution["seed"])
        torch.cuda.manual_seed_all(execution["seed"])
    validate_config(cfg)
    n = execution["num_envs"] if args.num_envs is None else args.num_envs
    steps = execution["collect_steps"] if args.steps is None else args.steps
    if steps < cfg["episode_steps"]:
        raise ValueError("Collection block must cover a full episode")
    execution.update(
        num_envs=n,
        collect_steps=steps,
        iterations=execution["iterations"]
        if args.iterations is None
        else args.iterations,
    )
    validate_execution(execution, cfg)
    output = Path(args.output)
    # 每次实验使用新目录，避免覆盖配置、日志或 checkpoint。
    output.mkdir(parents=True, exist_ok=False)
    torch.backends.cuda.matmul.allow_tf32 = True
    env = QuadrotorVecEnv(
        cfg,
        n,
        device,
        num_domains=execution["num_domains"],
        seed=execution.get("seed", 0),
    )
    (output / "config.json").write_text(
        json.dumps({"research": cfg, "execution": execution}, indent=2)
    )
    train(
        cfg,
        env,
        output,
        execution["iterations"] if args.iterations is None else args.iterations,
        steps,
        execution["batch_size"],
        execution["updates"],
        execution["planner_chunk"],
        saved,
        save_every=execution["save_every"],
    )


if __name__ == "__main__":
    main()
