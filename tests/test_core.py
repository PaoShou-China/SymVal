"""Current regression suite; injected CPU physics is not a Genesis performance test."""

import contextlib
import importlib.util
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from mbrl.algorithm import (
    CounterexampleBank,
    DeviceContext,
    DeviceMargin,
    DeviceReplay,
    Learner,
    refresh_contexts,
    tilt_update,
)
from envs.quadrotor import QuadrotorVecEnv
from evaluate import lower_tail_mean
from mbrl.models import CLF, Actor, Decision, Planner
from mbrl.models import WorldModel as DeviceWorld
from mbrl.models import WorldModel as World
from train import (
    collect,
    first_episode_statistics,
    train,
    validate_config,
    validate_execution,
)
from mbrl.utils import DT, initial, quat_mul, reference, rotation


def physical_step(x, u, efficiency=None):
    if efficiency is None:
        efficiency = torch.ones_like(u)
    y = x
    arm = torch.tensor(
        [
            [0.1414, 0.1414, 0],
            [-0.1414, 0.1414, 0],
            [-0.1414, -0.1414, 0],
            [0.1414, -0.1414, 0],
        ],
        device=x.device,
        dtype=x.dtype,
    )
    signs = torch.tensor([1, -1, 1, -1], device=x.device, dtype=x.dtype)
    inertia = torch.tensor([0.02, 0.02, 0.035], device=x.device, dtype=x.dtype)
    for _ in range(4):
        dt = DT / 4
        p, v, q, w, n = y.split([3, 3, 4, 3, 4], -1)
        nm = u + (n - u) * torch.exp(torch.tensor(-dt / 0.03 / 2, device=x.device))
        ne = u + (n - u) * torch.exp(torch.tensor(-dt / 0.03, device=x.device))
        thrust = 5 * nm.square() * efficiency
        force = torch.zeros_like(v)
        force[..., 2] = thrust.sum(-1)
        acc = (rotation(q) @ force.unsqueeze(-1)).squeeze(-1) - 0.1 * v
        acc = acc - torch.tensor([0, 0, 9.81], device=x.device)
        torque = torch.stack(
            (
                (arm[:, 1] * thrust).sum(-1),
                (-arm[:, 0] * thrust).sum(-1),
                (0.02 * signs * thrust).sum(-1),
            ),
            -1,
        )
        wd = (torque - torch.linalg.cross(w, inertia * w)) / inertia
        wm = w + 0.5 * dt * wd
        angle = wm.norm(dim=-1, keepdim=True) * dt
        dq = torch.cat(
            (torch.cos(angle / 2), wm * (dt / 2) * torch.sinc(angle / (2 * torch.pi))),
            -1,
        )
        qe = quat_mul(q, dq)
        qe = qe / qe.norm(dim=-1, keepdim=True).clamp_min(1e-09)
        y = torch.cat(
            (p + dt * v + 0.5 * dt * dt * acc, v + dt * acc, qe, w + dt * wd, ne), -1
        )
    return y


def rk4_step(x, u, params, tick):
    mass = params["mass"][:, None]
    drag = params["drag"][:, None]
    tau = params["tau"][:, None]
    efficiency = torch.ones_like(u)
    motor = params["motor"].long()
    fault = (motor >= 0) & (tick >= params["fault_step"])
    indices = torch.arange(len(x), device=x.device)
    efficiency[indices, motor.clamp_min(0)] = torch.where(
        fault, params["efficiency"], torch.ones_like(params["efficiency"])
    )
    inertia = x.new_tensor([0.02, 0.02, 0.035])[None] * mass
    arm = x.new_tensor(
        [
            [0.1414, 0.1414, 0],
            [-0.1414, 0.1414, 0],
            [-0.1414, -0.1414, 0],
            [0.1414, -0.1414, 0],
        ]
    )
    signs = x.new_tensor([1, -1, 1, -1])

    def rhs(state):
        p, v, q, w, n = state.split([3, 3, 4, 3, 4], -1)
        thrust = 5 * n.square() * efficiency
        force = torch.zeros_like(v)
        force[:, 2] = thrust.sum(-1)
        acc = (
            (rotation(q) @ force[..., None]).squeeze(-1) / mass
            - drag * v / mass
            + params["wind"] / mass
            - x.new_tensor([0, 0, 9.81])
        )
        torque = torch.stack(
            (
                (arm[:, 1] * thrust).sum(-1),
                (-arm[:, 0] * thrust).sum(-1),
                (0.02 * signs * thrust).sum(-1),
            ),
            -1,
        )
        wd = (torque - torch.linalg.cross(w, inertia * w)) / inertia
        qd = 0.5 * quat_mul(q, torch.cat((torch.zeros_like(w[:, :1]), w), -1))
        return torch.cat((v, acc, qd, wd, (u - n) / tau), -1)

    dt = DT / 4
    y = x
    for _ in range(4):
        a = rhs(y)
        b = rhs(y + 0.5 * dt * a)
        c = rhs(y + 0.5 * dt * b)
        d = rhs(y + dt * c)
        y = y + dt * (a + 2 * b + 2 * c + d) / 6
        q = y[:, 6:10]
        q = q / q.norm(dim=-1, keepdim=True).clamp_min(1e-09)
        y = torch.cat((y[:, :6], q, y[:, 10:13], y[:, 13:].clamp(0, 1)), -1)
    return y


def tilt_return_weights(
    returns,
    beta,
    kl_target=2.0,
    beta_lr=0.2,
    beta_min=0.001,
    beta_max=10.0,
    std_floor=1e-08,
):
    """T3/T4, uniform empirical prior. beta_next is for the NEXT round.

    Flat-batch handling (uniform + unchanged beta) is our explicit numerical
    convention, not a claim that the original paper proves this branch.
    """
    values = np.asarray(returns, dtype=np.float64)
    params = np.asarray([beta, kl_target, beta_lr, beta_min, beta_max, std_floor])
    if (
        values.ndim != 1
        or values.size < 1
        or (not np.all(np.isfinite(values)))
        or (not np.all(np.isfinite(params)))
        or (beta <= 0)
        or (beta_lr < 0)
        or (std_floor <= 0)
        or (not 0 < beta_min <= beta <= beta_max)
        or (not 0 <= kl_target <= np.log(values.size))
    ):
        raise ValueError("invalid tilt inputs; target KL must be achievable for N")
    sd = float(values.std(ddof=0))
    flat = sd <= std_floor
    if flat:
        weights = np.full(values.size, 1 / values.size)
    else:
        scores = beta * ((values.mean() - values) / sd)
        scores -= scores.max()
        weights = np.exp(scores)
        weights /= weights.sum()
    positive = weights > 0
    kl = float(np.sum(weights[positive] * np.log(values.size * weights[positive])))
    log_next = np.log(beta) if flat else np.log(beta) + beta_lr * (kl_target - kl)
    beta_next = float(np.exp(np.clip(log_next, np.log(beta_min), np.log(beta_max))))
    return {
        "weights": weights,
        "kl_empirical": kl,
        "beta_used": float(beta),
        "beta_next": beta_next,
        "return_std": sd,
        "flat_batch": flat,
        "effective_sample_size": float(1 / (weights @ weights)),
    }


def Margin(epsilon):
    margin = DeviceMargin("cpu")
    margin.epsilon.fill_(epsilon)
    margin.available = True
    return margin


class InjectedPlant:
    substeps = 1

    def __init__(self, b):
        self.x = initial(b)
        self.rpm = None

    def reset_masked(self, mask, state):
        self.x = torch.where(mask[:, None], state, self.x)

    def tick(self, rpm):
        self.rpm = rpm.clone()
        b = len(self.x)
        params = {
            "mass": torch.ones(b),
            "drag": torch.full((b,), 0.1),
            "tau": torch.full((b,), 0.03),
            "wind": torch.zeros(b, 3),
            "efficiency": torch.ones(b),
            "motor": torch.full((b,), -1),
            "fault_step": torch.zeros(b),
        }
        self.x = rk4_step(self.x, rpm / 20000, params, 0)

    def state(self, motors):
        return torch.cat((self.x[:, :13], motors), -1)


def config():
    c = json.loads(
        (Path(__file__).resolve().parents[1] / "configs/default.json").read_text()
    )
    c.pop("gpu", None)
    c.update(
        episode_steps=8,
        success_hold_steps=2,
        recovery_hold_steps=2,
        window=2,
        actor_horizon=2,
        model_horizon=2,
        adapt_steps=1,
    )
    c["planner"].update(samples=3, horizon=2)
    return c


@unittest.skipUnless(
    importlib.util.find_spec("tensordict"), "Optional TensorDict dependency absent"
)
class EnvironmentTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(11)
        self.c = config()

    def env(self):
        return QuadrotorVecEnv(
            self.c, 8, "cpu", backend=InjectedPlant(8), num_domains=2
        )

    def networks(self):
        m = World()
        a = Actor()
        v = CLF()
        for p in m.parameters():
            p.requires_grad_(False)
        return (m, a, v, DeviceMargin(torch.device("cpu")))

    def test_rsl_contract_and_observation_lifetime(self):
        env = self.env()
        obs = env.get_observations()
        before = obs["policy"].clone()
        nxt, rew, done, info = env.step(torch.full((8, 4), 0.7))
        self.assertEqual(nxt.batch_size, torch.Size([8]))
        self.assertEqual(rew.shape, (8,))
        self.assertEqual(done.dtype, torch.bool)
        self.assertTrue(torch.equal(before, obs["policy"]))
        self.assertEqual(info["final_obs"]["policy"].shape, (8, 34))

    def test_final_transition_preserved_on_timeout(self):
        env = self.env()
        env.episode_length_buf[:] = 7
        _, _, done, info = env.step(torch.full((8, 4), 0.7))
        self.assertTrue(done.all())
        self.assertTrue((env.episode_length_buf == 0).all())
        self.assertTrue((info["episode"]["length"] == 8).all())
        self.assertTrue(
            torch.equal(
                info["final_obs"]["policy"][:, :17], info["transition"]["x_next"]
            )
        )

    def test_fault_efficiency_enters_rpm_via_square_root(self):
        env = self.env()
        env.episode_length_buf[:] = 4
        env.motors[:] = 0.7
        env.step(torch.full((8, 4), 0.7))
        rpm = env.backend.rpm / 20000
        self.assertAlmostEqual(float((rpm[1, 0] / rpm[1, 1]) ** 2), 0.82, places=5)

    def test_masked_reset_preserves_other_envs(self):
        env = self.env()
        env.episode_length_buf[:] = 3
        env.x[:, 0] = 0.2
        mask = torch.arange(8) % 2 == 0
        env.reset(mask)
        self.assertTrue((env.episode_length_buf[~mask] == 3).all())
        self.assertTrue((env.x[~mask, 0] == 0.2).all())

    def test_device_replay_context_and_no_future(self):
        env = self.env()
        m, a, v, margin = self.networks()
        data, _ = collect(env, m, a, v, margin, self.c, 8)
        z = refresh_contexts(m, data, self.c)
        self.assertTrue(torch.equal(z, data["z"]))
        altered = {k: t.clone() for k, t in data.items()}
        altered["y"][-1] += 10
        self.assertTrue(torch.equal(refresh_contexts(m, altered, self.c), z))
        replay = DeviceReplay(16, 8, "cpu", 2)
        replay.add(data)
        packed = replay.chronological()
        b = replay.sample(packed, torch.tensor([0.3, 0.7]), 10000)
        self.assertLess(abs(float((b["domain"] == 1).float().mean()) - 0.7), 0.025)
        self.assertTrue(b["sequence_u"].shape == (10000, 2, 4))

    def test_replay_rejects_missing_domain_task(self):
        env = self.env()
        m, a, v, margin = self.networks()
        data, _ = collect(env, m, a, v, margin, self.c, 8)
        data["valid"][:, 1::2] = False
        with self.assertRaises(RuntimeError):
            DeviceReplay(8, 8, "cpu", 2).sample(data, torch.tensor([0.5, 0.5]), 4)

    def test_tilt_gate_and_device_weights(self):
        returns = torch.tensor([0.0, 0.0, -4.0, -4.0])
        domains = torch.tensor([0, 0, 1, 1])
        done = torch.ones(4, dtype=torch.bool)
        weights = torch.tensor([0.5, 0.5])
        beta = torch.tensor(1.0)
        w, _ = tilt_update(returns, domains, done, weights, beta, torch.tensor(False))
        self.assertTrue(torch.equal(w, weights))
        w, _ = tilt_update(returns, domains, done, weights, beta, torch.tensor(True))
        self.assertGreater(w[1], w[0])

    def test_calibration_ignores_invalid_and_rejects_empty(self):
        env = self.env()
        m, a, v, margin = self.networks()
        d, _ = collect(env, m, a, v, margin, self.c, 8)
        margin.calibrate(m, d, d["z"], 0.002, 1.0)
        self.assertTrue(torch.isfinite(margin.epsilon))
        d["valid"][:] = False
        margin.calibrate(m, d, d["z"], 0.002, 1.0)
        self.assertTrue(torch.isinf(margin.epsilon))

    def test_one_training_iteration_with_injected_plant(self):
        import contextlib
        import io

        with (
            tempfile.TemporaryDirectory() as folder,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            state = train(self.c, self.env(), Path(folder), 1, 8, 4, 1, 4)
            self.assertEqual(state["schema"], "genesis-gpu-v3")
            self.assertTrue(Path(folder, "checkpoint.pt").exists())

    def test_no_silent_cpu_backend(self):
        with self.assertRaises(RuntimeError):
            QuadrotorVecEnv(self.c, 8, "cpu", num_domains=2)


@unittest.skipUnless(
    torch.cuda.is_available() and importlib.util.find_spec("genesis"),
    "Real Genesis/CUDA not available",
)
class GenesisCudaIntegration(unittest.TestCase):
    def test_hover_and_rotor_yaw_sign(self):
        env = QuadrotorVecEnv(config(), 32, "cuda:0", num_domains=2)
        x = initial(32, "cuda:0")
        mask = torch.ones(32, dtype=torch.bool, device="cuda:0")
        env.backend.reset_masked(mask, x)
        rpm = torch.full((32, 4), 20000 * (9.81 / 20) ** 0.5, device="cuda:0")
        for _ in range(20):
            env.backend.tick(rpm)
        state = env.backend.state(x[:, 13:])
        self.assertLess(state[:, 3:6].norm(dim=-1).amax().item(), 0.05)
        env.backend.reset_masked(mask, x)
        rpm[:, 0] *= 1.05
        for _ in range(2):
            env.backend.tick(rpm)
        state = env.backend.state(x[:, 13:])
        self.assertTrue((state[:, 12] > 0).all().item())


class TiltParity(unittest.TestCase):
    def test_gpu_tilt_matches_reference_including_scale_and_flat_returns(self):
        import math

        for returns in (
            [2.0, -3.0, 1.0, 4.0],
            [2.0, 2.0, 2.0, 2.0],
            [200.0, -300.0, 100.0, 400.0],
        ):
            ref = tilt_return_weights(returns, 0.7, kl_target=min(1.0, math.log(4)))
            values = torch.tensor(returns, dtype=torch.float64)
            w, b = tilt_update(
                values,
                torch.arange(4),
                torch.ones(4, dtype=torch.bool),
                torch.full((4,), 0.25, dtype=torch.float64),
                torch.tensor(0.7, dtype=torch.float64),
                torch.tensor(True),
            )
            self.assertTrue(torch.allclose(w, torch.tensor(ref["weights"]), atol=1e-12))
            self.assertAlmostEqual(b.item(), ref["beta_next"], places=12)


class ContextTests(unittest.TestCase):
    def test_context_ignores_nonfinite_invalid_transition(self):
        m = World()
        for p in m.parameters():
            p.requires_grad_(False)
        ctx = DeviceContext(2, "cpu", config())
        x = initial(2)
        ctx.observe(
            x,
            torch.ones(2, 4) * 0.7,
            torch.full_like(x, torch.nan),
            torch.zeros(2, dtype=torch.bool),
        )
        self.assertTrue(torch.isfinite(ctx.update(m)).all())


class BufferedModel(unittest.TestCase):
    def test_buffered_nominal_matches_reference_and_differentiates(self):
        model = DeviceWorld()
        x = initial(5)
        u = torch.rand(5, 4, requires_grad=True)
        self.assertTrue(
            torch.allclose(model.nominal(x, u), physical_step(x, u), atol=1e-06)
        )
        model(x, u, torch.zeros(5, 4)).sum().backward()
        self.assertTrue(torch.isfinite(u.grad).all())


@unittest.skipUnless(
    importlib.util.find_spec("tensordict"), "Optional TensorDict dependency absent"
)
class WeightedCollection(unittest.TestCase):
    def test_gpu_sampling_preserves_coverage_and_old_transition_labels(self):
        c = config()
        b = 64
        env = QuadrotorVecEnv(c, b, "cpu", backend=InjectedPlant(b), num_domains=2)
        env.sampling_weights = torch.tensor([0.0, 1.0])
        env.reset()
        self.assertTrue(torch.equal(env.domain[:4], torch.tensor([0, 1, 0, 1])))
        self.assertTrue((env.domain[4:] == 1).all())
        old = env.domain.clone()
        env.episode_length_buf[:] = c["episode_steps"] - 1
        env.sampling_weights = torch.tensor([1.0, 0.0])
        _, _, _, extra = env.step(torch.full((b, 4), 0.7))
        self.assertTrue(torch.equal(extra["transition"]["domain"], old))
        self.assertTrue((env.domain[4:] == 0).all())


@unittest.skipUnless(
    importlib.util.find_spec("tensordict"), "Optional TensorDict dependency absent"
)
class ResetBoundary(unittest.TestCase):
    def test_training_windows_cannot_cross_manual_collection_reset(self):
        c = config()
        env = QuadrotorVecEnv(c, 8, "cpu", backend=InjectedPlant(8), num_domains=2)
        model = World()
        for p in model.parameters():
            p.requires_grad_(False)
        data, _ = collect(env, model, Actor(), CLF(), DeviceMargin("cpu"), c, 8)
        data["start"][4] = True
        data["done"][3] = False
        replay = DeviceReplay(8, 8, "cpu", 2)
        replay.prepare(data, torch.tensor([0.5, 0.5]))
        probability = replay._probabilities.reshape(7, 8)
        self.assertTrue((probability[3] == 0).all())


class CountedPlant(InjectedPlant):
    def __init__(self, n):
        super().__init__(n)
        self.reset_calls = 0
        self.commands = []

    def reset_masked(self, mask, state):
        self.reset_calls += 1
        super().reset_masked(mask, state)

    def tick(self, rpm):
        self.commands.append(rpm.clone())
        super().tick(rpm)


class TrainingTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(31)
        self.c = config()
        self.c["planner"]["frobenius_margin"] = True

    def environment(self):
        return QuadrotorVecEnv(self.c, 8, "cpu", backend=CountedPlant(8), num_domains=2)

    def model(self):
        m = DeviceWorld()
        for p in m.parameters():
            p.requires_grad_(False)
        return m

    def data(self):
        env = self.environment()
        m = self.model()
        d, _ = collect(env, m, Actor(), CLF(), DeviceMargin("cpu"), self.c, 8)
        replay = DeviceReplay(32, 8, "cpu", 2)
        replay.add(d)
        return (m, replay, replay.chronological())

    def test_invalid_inf_nan_and_reset_history_produce_finite_context(self):
        for value in (torch.inf, -torch.inf, torch.nan):
            ctx = DeviceContext(2, "cpu", self.c)
            x = initial(2)
            ctx.observe(
                x,
                torch.full((2, 4), 0.7),
                torch.full_like(x, value),
                torch.zeros(2, dtype=torch.bool),
            )
            self.assertTrue(torch.equal(ctx.update(self.model()), torch.zeros(2, 4)))
        ctx = DeviceContext(2, "cpu", self.c)
        ctx.observe(
            torch.full((2, 17), 1e20),
            torch.ones(2, 4),
            torch.full((2, 17), 1e20),
            torch.ones(2, dtype=torch.bool),
        )
        ctx.reset(torch.ones(2, dtype=torch.bool))
        self.assertTrue(torch.isfinite(ctx.update(self.model())).all())

    def test_certificate_rejection_never_sends_proposal_or_adds_transition(self):
        env = self.environment()
        env.auto_reset = False
        old = env.x.clone()
        _, _, done, info = env.step(
            torch.full((8, 4), 0.75), torch.zeros(8, dtype=torch.bool)
        )
        self.assertTrue(done.all())
        self.assertTrue((env.backend.commands[-1] == 0).all())
        self.assertTrue(torch.equal(env.x, old))
        self.assertFalse(info["transition"]["executed"].any())
        self.assertTrue((info["episode"]["length"] == 0).all())
        _, reward, done, info = env.step(torch.ones(8, 4))
        self.assertFalse(done.any())
        self.assertTrue((reward == 0).all())

    def test_post_certificate_clipping_is_rejected_before_execution(self):
        env = self.environment()
        env.auto_reset = False
        _, _, _, info = env.step(torch.ones(8, 4), torch.ones(8, dtype=torch.bool))
        self.assertTrue(info["episode"]["rejected"].all())
        self.assertTrue((env.backend.commands[-1] == 0).all())

    def test_cohort_collection_calls_physics_reset_once(self):
        env = self.environment()
        before = env.backend.reset_calls
        _, stats = collect(
            env, self.model(), Actor(), CLF(), DeviceMargin("cpu"), self.c, 12
        )
        self.assertEqual(env.backend.reset_calls - before, 1)
        self.assertEqual(int(stats["completed"]), 8)

    def test_repeated_failure_does_not_reweight_gate(self):
        done = torch.tensor([[False, True], [False, True], [True, True]])
        success = torch.tensor([[False, False], [False, False], [True, False]])
        result = first_episode_statistics(
            {"done": done, "success": success},
            torch.zeros(3, 2, dtype=torch.long),
            torch.tensor([[False, True]]).expand(3, -1),
            1,
        )
        self.assertEqual(result["completed"].item(), 2)
        self.assertEqual(result["success_rate"].item(), 0.5)

    def test_unconstrained_policy_updates_with_no_calibrated_margin(self):
        m, replay, d = self.data()
        actor = Actor()
        v = CLF()
        margin = DeviceMargin("cpu")
        learner = Learner(m, actor, v, margin, self.c)
        sample = replay.sample(d, torch.tensor([0.5, 0.5]), 4)
        old = [p.clone() for p in actor.parameters()]
        learner.policy_update(sample, 0.0)
        self.assertTrue(
            any((not torch.equal(a, b) for a, b in zip(old, actor.parameters())))
        )
        self.assertFalse(margin.available)

    def test_counterexample_resolves_original_state_with_current_context_and_evicts(
        self,
    ):
        m, replay, d = self.data()
        bank = CounterexampleBank(8, "cpu")
        sample = replay.sample(d, torch.tensor([0.5, 0.5]), 4)
        uid = sample["uid"][:1]
        bank.add(uid, torch.ones(1, 6) * 0.02, torch.ones(1))
        flat = d["uid"].flatten()
        position = int(torch.searchsorted(flat, uid)[0])
        original = d["x"].reshape(-1, 17)[position].clone()
        d["z"] = torch.full_like(d["z"], 0.321)
        out = bank.replay(d, sample, fraction=1.0)
        self.assertTrue(out["counterexample_replayed"].all())
        self.assertTrue(torch.equal(out["x"], original.expand_as(out["x"])))
        self.assertTrue((out["z"] == 0.321).all())
        altered = {**d, "uid": d["uid"] + 10000}
        out = bank.replay(altered, sample)
        self.assertFalse(out["counterexample_replayed"].any())

    def test_margin_diagnoses_empty_origin_without_relaxing_condition(self):
        margin = DeviceMargin("cpu")
        margin.epsilon.fill_(0.1)
        margin.available = True
        before = self.c["planner"].copy()
        diag = margin.feasibility(CLF(), self.c["planner"])
        self.assertTrue(diag["origin_impossible"])
        self.assertEqual(before, self.c["planner"])
        margin.epsilon.fill_(0.001)
        self.assertFalse(
            margin.feasibility(CLF(), self.c["planner"])["origin_impossible"]
        )

    def test_candidate_calibration_records_actions_phase_and_domain_coverage(self):
        env = self.environment()
        model = self.model()
        margin = DeviceMargin("cpu")
        margin.num_domains = 2
        d, _ = collect(env, model, Actor(), CLF(), margin, self.c, 8, "calibration")
        margin.calibrate(model, d, d["z"], 0.002, 1.0)
        self.assertEqual(margin.coverage["group_counts"].shape, (8,))
        self.assertEqual(margin.coverage["group_counts"].sum(), d["valid"].sum())
        self.assertTrue(torch.isfinite(margin.coverage["action_min"]).all())

    def test_cached_replay_codes_match_full_causal_refresh_after_append(self):
        model, replay, data = self.data()
        data["z"] = refresh_contexts(model, data, self.c)
        replay.update_contexts(data["z"])
        env = self.environment()
        new, _ = collect(env, model, Actor(), CLF(), DeviceMargin("cpu"), self.c, 8)
        replay.add(new)
        joined = replay.chronological()
        self.assertTrue(
            torch.allclose(
                joined["z"], refresh_contexts(model, joined, self.c), atol=1e-07
            )
        )

    def test_resume_restores_learner_and_stops_bc_after_pretraining(self):

        def run(folder, rounds, saved=None):
            with contextlib.redirect_stdout(io.StringIO()):
                return train(
                    self.c, self.environment(), Path(folder), rounds, 8, 4, 1, 4, saved
                )

        with (
            tempfile.TemporaryDirectory() as a,
            tempfile.TemporaryDirectory() as b,
            tempfile.TemporaryDirectory() as c,
        ):
            torch.manual_seed(17)
            prefix = run(a, 1)
            restored = torch.load(Path(a) / "checkpoint.pt", weights_only=True)
            with patch.object(
                Learner,
                "bc_update",
                side_effect=AssertionError("BC repeated after pretraining"),
            ):
                continued = run(b, 2, restored)
            torch.manual_seed(17)
            full = run(c, 2)
            for group in ("model", "actor", "clf"):
                for key in full[group]:
                    self.assertTrue(
                        torch.equal(full[group][key], continued[group][key]),
                        (group, key),
                    )

            def same(a, b):
                if isinstance(a, torch.Tensor):
                    return torch.equal(a, b)
                if isinstance(a, dict):
                    return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
                if isinstance(a, (list, tuple)):
                    return len(a) == len(b) and all((same(x, y) for x, y in zip(a, b)))
                return a == b

            for key in (
                "optimizers",
                "counterexamples",
                "torch_rng",
                "environment_rng",
                "control_rng",
                "weights",
                "beta",
            ):
                self.assertTrue(same(full[key], continued[key]), key)
            for key, value in full["replay"]["data"].items():
                self.assertTrue(
                    torch.equal(value[:16], continued["replay"]["data"][key][:16]), key
                )
            self.assertEqual(continued["next_iteration"], 2)
            self.assertNotIn("bc_loss", continued["logs"][1])
            self.assertEqual(
                continued["replay"]["next_uid"], full["replay"]["next_uid"]
            )
            self.assertEqual(continued["logs"][1]["timing"]["cuda_event_ms"], {})

    def test_resume_rejects_changed_execution_protocol(self):
        with (
            tempfile.TemporaryDirectory() as first,
            tempfile.TemporaryDirectory() as second,
        ):
            with contextlib.redirect_stdout(io.StringIO()):
                state = train(self.c, self.environment(), Path(first), 1, 8, 4, 1, 4)
            with self.assertRaisesRegex(ValueError, "protocol mismatch"):
                train(self.c, self.environment(), Path(second), 2, 8, 8, 1, 4, state)


class RobustnessTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(17)
        self.c = config()

    def env(self, n=8):
        return QuadrotorVecEnv(
            self.c, n, "cpu", backend=InjectedPlant(n), num_domains=2
        )

    def model(self):
        model = DeviceWorld()
        for p in model.parameters():
            p.requires_grad_(False)
        return model

    def dataset(self):
        model = self.model()
        data, _ = collect(
            self.env(), model, Actor(), CLF(), DeviceMargin("cpu"), self.c, 8
        )
        replay = DeviceReplay(32, 8, "cpu", 2)
        replay.add(data)
        return (model, replay, replay.chronological())

    def test_noise_role_not_confounded_with_odd_physical_domains(self):
        data, _ = collect(
            self.env(64),
            self.model(),
            Actor(),
            CLF(),
            DeviceMargin("cpu"),
            self.c,
            8,
            "calibration",
        )
        for domain in (0, 1):
            for task in (False, True):
                mask = (
                    data["valid"] & (data["domain"] == domain) & (data["task"] == task)
                )
                self.assertTrue(((data["proposal_role"] == 1) & mask).any())
                self.assertTrue(((data["proposal_role"] == 2) & mask).any())

    def test_environment_reset_rng_independent_of_training_and_control_draws(self):
        a = self.env()
        b = self.env()
        torch.randn(1000)
        torch.randn(1000, generator=a.control_generator)
        a.reset()
        b.reset()
        self.assertTrue(torch.equal(a.x, b.x))
        self.assertTrue(torch.equal(a.generator.get_state(), b.generator.get_state()))

    def test_counterexamples_leave_uniform_training_fraction_intact(self):
        model, replay, data = self.dataset()
        sample = replay.sample(data, torch.tensor([0.5, 0.5]), 8)
        bank = CounterexampleBank(8, "cpu")
        bank.add(sample["uid"], torch.ones(8, 6) * 0.01, torch.ones(8))
        out = bank.replay(data, sample)
        self.assertEqual(int(out["counterexample_replayed"].sum()), 2)
        self.assertTrue(torch.equal(out["uid"][2:], sample["uid"][2:]))
        with self.assertRaisesRegex(ValueError, "policy batch"):
            Learner(model, Actor(), CLF(), DeviceMargin("cpu"), self.c).model_update(
                out
            )

    def test_nonfinite_gradients_do_not_update_actor_parameters(self):
        model, replay, data = self.dataset()
        actor = Actor()
        learner = Learner(model, actor, CLF(), DeviceMargin("cpu"), self.c)
        sample = replay.sample(data, torch.tensor([0.5, 0.5]), 4)
        old = [p.clone() for p in actor.parameters()]
        handle = actor.net[-1].bias.register_hook(
            lambda g: torch.full_like(g, torch.inf)
        )
        with self.assertRaisesRegex(RuntimeError, "Nonfinite gradient"):
            learner.bc_update(sample)
        handle.remove()
        self.assertTrue(
            all((torch.equal(x, y) for x, y in zip(old, actor.parameters())))
        )

    def test_certificate_and_reset_masks_cannot_broadcast_silently(self):
        env = self.env()
        with self.assertRaises(ValueError):
            env.step(torch.ones(8, 4), torch.ones(8, 1, dtype=torch.bool))
        with self.assertRaises(ValueError):
            env.reset(torch.tensor(True))
        with self.assertRaises(ValueError):
            env.step(torch.ones(8, 4, dtype=torch.float64))

    def test_invalid_weights_and_zero_weight_missing_group(self):
        _, replay, data = self.dataset()
        data["valid"][:, 1::2] = False
        sample = replay.sample(data, torch.tensor([1.0, 0.0]), 100)
        self.assertTrue((sample["domain"] == 0).all())
        for weights in (
            torch.tensor([-1.0, 2.0]),
            torch.tensor([torch.nan, 1.0]),
            torch.zeros(2),
        ):
            with self.assertRaises(ValueError):
                replay.sample(data, weights, 4)

    def test_inplace_weight_changes_invalidate_sampler_cache(self):
        _, replay, data = self.dataset()
        weights = torch.tensor([1.0, 0.0])
        self.assertTrue((replay.sample(data, weights, 100)["domain"] == 0).all())
        weights.copy_(torch.tensor([0.0, 1.0]))
        self.assertTrue((replay.sample(data, weights, 100)["domain"] == 1).all())

    def test_replay_cannot_silently_cut_a_causal_collection_prefix(self):
        _, replay, data = self.dataset()
        before = replay.next_uid
        with self.assertRaises(ValueError):
            replay.add({k: v[:4] for k, v in data.items() if k != "uid"})
        self.assertEqual(before, replay.next_uid)

    def test_exception_restores_collection_configuration(self):
        env = self.env()
        weights = torch.tensor([0.2, 0.8])
        env.sampling_weights = weights
        with patch.object(env, "step", side_effect=RuntimeError("injected failure")):
            with self.assertRaisesRegex(RuntimeError, "injected failure"):
                collect(
                    env, self.model(), Actor(), CLF(), DeviceMargin("cpu"), self.c, 8
                )
        self.assertIs(env.sampling_weights, weights)
        self.assertTrue(env.auto_reset)

    def test_fractional_tail_matches_exact_mass(self):
        self.assertAlmostEqual(
            lower_tail_mean(torch.arange(16, dtype=torch.float64), 0.1).item(), 0.375
        )

    def test_resume_refuses_changed_source_or_physics_fingerprint(self):
        with (
            tempfile.TemporaryDirectory() as first,
            tempfile.TemporaryDirectory() as second,
        ):
            with contextlib.redirect_stdout(io.StringIO()):
                state = train(self.c, self.env(), Path(first), 1, 8, 4, 1, 4)
            state["provenance"] = {}
            with self.assertRaisesRegex(ValueError, "fingerprint mismatch"):
                train(self.c, self.env(), Path(second), 2, 8, 4, 1, 4, state)

    def test_invalid_collection_modes_and_budgets_fail_explicitly(self):
        env = self.env()
        for mode, steps, chunk in (
            ("unknown", 8, 4),
            ("teacher", 0, 4),
            ("teacher", 8, 0),
        ):
            with self.assertRaises(ValueError):
                collect(
                    env,
                    self.model(),
                    Actor(),
                    CLF(),
                    DeviceMargin("cpu"),
                    self.c,
                    steps,
                    mode,
                    chunk,
                )
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaises(ValueError):
                train(self.c, env, Path(folder), 1, 8, 4, 0, 4)


class PlannerTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(17)
        self.c = config()

    def fixture(self):
        model = DeviceWorld()
        for p in model.parameters():
            p.requires_grad_(False)
        env = QuadrotorVecEnv(self.c, 8, "cpu", backend=InjectedPlant(8), num_domains=2)
        data, _ = collect(env, model, Actor(), CLF(), DeviceMargin("cpu"), self.c, 8)
        replay = DeviceReplay(32, 8, "cpu", 2)
        replay.add(data)
        return (model, env, replay, replay.chronological())

    def test_policy_window_keeps_last_valid_preterminal_transition(self):
        _, env, replay, data = self.fixture()
        data["done"][:] = False
        data["done"][4] = True
        data["valid"][:] = False
        data["valid"][:5] = True
        data["phase"][:] = False
        replay.prepare(data, torch.tensor([0.5, 0.5]), horizon=2)
        self.assertTrue((replay._probabilities.reshape(7, 8)[4] == 0).all())
        replay.prepare(data, torch.tensor([0.5, 0.5]), horizon=1)
        self.assertTrue((replay._probabilities.reshape(8, 8)[4] > 0).all())
        sample = replay.sample(data, torch.tensor([0.5, 0.5]), 4, horizon=1)
        self.assertEqual(sample["sequence_u"].shape[1], 1)

    def test_decision_exposes_only_current_action_and_diagnostics(self):
        from dataclasses import fields

        self.assertEqual(
            {f.name for f in fields(Decision)},
            {
                "action",
                "valid",
                "status",
                "feasible_fraction",
                "mean_rejected",
                "floor_active",
            },
        )

    def test_preserved_sampled_tail_can_avoid_actor_tail_failure(self):

        class ActorBadTail(torch.nn.Module):
            def forward(self, x, r, z, prev):
                return torch.where(
                    x[:, 13:14] > 0.5,
                    torch.zeros_like(prev),
                    torch.full_like(prev, 0.7),
                )

        class Model(torch.nn.Module):
            def forward(self, x, u, z):
                y = x.clone()
                y[:, 0] = torch.where(
                    (x[:, 13] > 0.5) & (u[:, 0] < 0.5),
                    torch.full_like(x[:, 0], 2.0),
                    torch.zeros_like(x[:, 0]),
                )
                y[:, 13:] = 0.7
                return y

        cfg = self.c["planner"].copy()
        cfg.update(
            target_error_radius=20.0,
            noise=0.0,
            max_action_rate=100.0,
            preserve_sampled_tail=False,
        )
        x = initial(1)
        x[:, 13:] = 0.1
        refs = reference(torch.arange(3)[None] * 0.02, False)
        args = (
            Model(),
            ActorBadTail(),
            CLF(),
            x,
            refs,
            torch.zeros(1, 4),
            torch.full((1, 4), 0.7),
        )
        cfg["noise"] = 0.7

        def solve(retain):
            cfg["preserve_sampled_tail"] = retain
            calls = [0]

            def noise(shape, **kwargs):
                calls[0] += 1
                return torch.zeros(shape) if calls[0] == 1 else torch.ones(shape)

            with patch("mbrl.models.torch.randn", side_effect=noise):
                return Planner(cfg, Margin(0)).select(*args)

        self.assertFalse(solve(False).valid.item())
        out = solve(True)
        self.assertTrue(out.valid.item())
        self.assertEqual(out.status.item(), 6)
        torch.testing.assert_close(out.action, torch.full((1, 4), 0.7))

    def test_large_cost_logits_remain_finite_after_centering(self):
        model = DeviceWorld()
        cfg = self.c["planner"]
        cfg.update(temperature=1e-30, target_error_radius=20.0)
        x = initial(1)
        refs = reference(torch.arange(3)[None] * 0.02, False)
        with patch(
            "mbrl.models.stage_cost",
            side_effect=lambda x, r, u, p: torch.full((len(x),), 1e20),
        ):
            out = Planner(cfg, Margin(0)).select(
                model,
                Actor(),
                CLF(),
                x,
                refs,
                torch.zeros(1, 4),
                torch.full((1, 4), 0.7),
            )
        self.assertTrue(out.valid.item())
        self.assertFalse(out.mean_rejected.item())

    def test_nonfinite_physics_preserves_raw_failure_but_returns_finite_observation(
        self,
    ):
        model, env, _, _ = self.fixture()
        env.reset()
        env.auto_reset = False
        with patch.object(
            env.backend, "state", return_value=torch.full((8, 17), torch.nan)
        ):
            obs, rew, done, extra = env.step(torch.full((8, 4), 0.7))
        self.assertTrue(done.all())
        self.assertTrue(torch.isfinite(obs["policy"]).all())
        self.assertTrue(torch.isfinite(extra["final_obs"]["policy"]).all())
        self.assertTrue(torch.isfinite(rew).all())
        self.assertTrue(extra["episode"]["nonfinite_state"].all())
        self.assertFalse(torch.isfinite(extra["transition"]["x_next"]).any())

    def test_training_clf_penalty_uses_configured_numeric_margin(self):
        model, env, replay, data = self.fixture()
        cfg = self.c
        cfg["planner"]["numeric_margin"] = 0.001
        learner = Learner(model, Actor(), CLF(), DeviceMargin("cpu"), cfg)
        sample = replay.sample(data, torch.tensor([0.5, 0.5]), 4, horizon=1)

        def h(x, u, z, r, rn):
            return torch.full((len(x),), -0.0005) + 0 * learner.clf.L[0, 0]

        with patch.object(learner, "violation", side_effect=h):
            learner.policy_update(sample, 1.0)
        self.assertGreater(learner.metrics["clf_loss"].item(), 1e-07)

    def test_invalid_radius_is_not_accepted_as_calibrated(self):
        margin = DeviceMargin("cpu")
        margin.available = True
        for value in (torch.inf, torch.nan, -1.0):
            margin.epsilon.fill_(value)
            with self.assertRaisesRegex(RuntimeError, "Invalid empirical radius"):
                margin.require_available()

    def test_final_actor_gate_and_calibration_are_checked_after_joint_updates(self):
        import contextlib
        import io
        import tempfile
        from pathlib import Path

        original_collect = collect
        original_calibrate = DeviceMargin.calibrate
        for corrupt_final in (False, True):
            probes = {"actor": 0, "calibration": 0}
            env = QuadrotorVecEnv(
                self.c, 8, "cpu", backend=InjectedPlant(8), num_domains=2
            )

            def source(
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
                **options,
            ):
                data, stats = original_collect(
                    env,
                    model,
                    actor,
                    clf,
                    margin,
                    cfg,
                    steps,
                    "teacher",
                    chunk,
                    balanced,
                    **options,
                )
                if mode == "actor_unfiltered":
                    probes["actor"] += 1
                    stats["success_rate"] = torch.tensor(
                        1.0 if probes["actor"] == 1 else 0.0
                    )
                elif mode == "full":
                    stats["success_rate"] = torch.tensor(1.0)
                return (data, stats)

            def calibration(self, *args, **kwargs):
                original_calibrate(self, *args, **kwargs)
                probes["calibration"] += 1
                if corrupt_final and probes["calibration"] == 2:
                    self.epsilon.fill_(torch.inf)

            diag = {
                "origin_impossible": torch.tensor(False),
                "origin_margin_lower_bound": torch.tensor(-1.0),
                "origin_epsilon_ceiling": torch.tensor(1.0),
            }
            with (
                tempfile.TemporaryDirectory() as folder,
                contextlib.redirect_stdout(io.StringIO()),
                patch("train.collect", side_effect=source),
                patch.object(DeviceMargin, "feasibility", return_value=diag),
                patch.object(DeviceMargin, "calibrate", new=calibration),
            ):
                if corrupt_final:
                    with self.assertRaisesRegex(
                        RuntimeError, "Invalid final empirical calibration"
                    ):
                        train(self.c, env, Path(folder), 1, 8, 4, 1, 4)
                else:
                    state = train(self.c, env, Path(folder), 1, 8, 4, 1, 4)
                    self.assertEqual(probes["actor"], 2)
                    self.assertFalse(state["logs"][0]["ready"])
                    self.assertEqual(state["logs"][0]["actor_success"], 0.0)


class EfficiencyTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(17)
        self.cfg = config()
        self.env = QuadrotorVecEnv(
            self.cfg, 8, "cpu", backend=InjectedPlant(8), num_domains=2
        )
        self.model = DeviceWorld()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.actor = Actor()
        self.clf = CLF()
        self.margin = DeviceMargin("cpu")

    def collect(self, **options):
        return collect(
            self.env,
            self.model,
            self.actor,
            self.clf,
            self.margin,
            self.cfg,
            8,
            **options,
        )

    def test_metrics_only_collection_matches_full_collection(self):
        random = (
            self.env.generator.get_state(),
            self.env.control_generator.get_state(),
        )
        data, full = self.collect()
        self.env.generator.set_state(random[0])
        self.env.control_generator.set_state(random[1])
        metadata, lean = self.collect(store_transitions=False)
        for key in full:
            torch.testing.assert_close(full[key], lean[key])
        self.assertEqual(set(metadata), {"domain", "task"})
        self.assertGreater(
            sum(v.numel() * v.element_size() for v in data.values()),
            10 * sum(v.numel() * v.element_size() for v in metadata.values()),
        )

    def test_specialized_batches_do_not_gather_unused_labels(self):
        data, _ = self.collect()
        replay = DeviceReplay(32, 8, "cpu", 2)
        replay.add(data)
        data = replay.chronological()
        weights = torch.tensor([0.5, 0.5])
        model_batch = replay.model_batch(data, weights, 4)
        self.assertEqual(set(model_batch), {"x", "z", "sequence_u", "sequence_y"})
        policy_batch = replay.policy_batch(data, weights, 4)
        self.assertNotIn("sequence_y", policy_batch)
        self.assertNotIn("phase", policy_batch)
        self.assertEqual(
            set(replay.cloning_batch(data, weights, 4)), {"x", "r", "z", "prev", "u"}
        )

    def test_chunked_calibration_matches_whole_dataset_maximum(self):
        data, _ = self.collect()
        large = DeviceMargin("cpu")
        small = DeviceMargin("cpu")
        for margin in (large, small):
            margin.num_domains = 2
        large.calibrate(self.model, data, data["z"], 0.002, 1.0, chunk_size=4096)
        batches = []
        original = self.model.forward

        def counted(x, u, z):
            batches.append(len(x))
            return original(x, u, z)

        with patch.object(self.model, "forward", side_effect=counted):
            small.calibrate(
                self.model,
                (data, data),
                (data["z"], data["z"]),
                0.002,
                1.0,
                chunk_size=7,
            )
        self.assertLessEqual(max(batches), 7)
        torch.testing.assert_close(large.epsilon, small.epsilon)
        torch.testing.assert_close(
            large.coverage["group_counts"] * 2, small.coverage["group_counts"]
        )
        torch.testing.assert_close(
            large.coverage["group_max_error"], small.coverage["group_max_error"]
        )

    def test_blocked_preconditions_skip_full_planning_without_fake_score(self):
        modes = []
        original = collect

        def source(*args, **kwargs):
            mode = args[7] if len(args) > 7 else kwargs.get("mode", "teacher")
            modes.append(mode)
            self.assertNotEqual(mode, "full")
            return original(*args, **kwargs)

        diag = {
            "origin_impossible": torch.tensor(True),
            "origin_margin_lower_bound": torch.tensor(1.0),
            "origin_epsilon_ceiling": torch.tensor(0.01),
        }
        with (
            tempfile.TemporaryDirectory() as folder,
            contextlib.redirect_stdout(io.StringIO()),
            patch("train.collect", side_effect=source),
            patch.object(DeviceMargin, "feasibility", return_value=diag),
        ):
            state = train(self.cfg, self.env, Path(folder), 1, 8, 4, 1, 4)
        self.assertFalse(state["logs"][0]["closed_evaluated"])
        self.assertIsNone(state["logs"][0]["closed_success"])
        self.assertEqual(state["logs"][0]["stage"], "BLOCKED_MODEL_MARGIN")

    def test_gpu_configuration_is_independent_of_legacy_cpu_settings(self):
        import json

        cfg = json.loads(
            (Path(__file__).resolve().parents[1] / "configs/default.json").read_text()
        )
        run = cfg.pop("gpu")
        validate_config(cfg)
        validate_execution(run, cfg)
        self.assertNotIn("train_configurations", cfg)
        with self.assertRaises(ValueError):
            validate_execution({**run, "updates": 0}, cfg)
        cfg["calibration_quantile"] = 0.95
        with self.assertRaises(ValueError):
            validate_config(cfg)

    def test_checkpoint_cadence_still_saves_the_final_round(self):
        import json

        with (
            tempfile.TemporaryDirectory() as folder,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            original = torch.save
            with patch("train.torch.save", wraps=original) as save:
                state = train(
                    self.cfg, self.env, Path(folder), 2, 8, 4, 1, 4, save_every=5
                )
            self.assertEqual(save.call_count, 1)
            self.assertEqual(state["next_iteration"], 2)
            self.assertEqual(
                len(json.loads(Path(folder, "training.json").read_text())), 2
            )


class LayoutTests(unittest.TestCase):
    def test_runtime_imports_only_current_modules(self):
        import ast

        root = Path(__file__).resolve().parents[1]
        modules = {
            "mbrl/models",
            "envs/quadrotor",
            "mbrl/algorithm",
            "train",
            "evaluate",
            "benchmark",
            "mbrl/utils",
        }
        retired = {"gpu", "prototype", "intermediate", "reference"}
        for name in modules:
            tree = ast.parse((root / (name + ".py")).read_text())
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom) and node.module:
                    self.assertNotIn(node.module.split(".")[0], retired)

    def test_root_configuration_and_asset_are_available(self):
        root = Path(__file__).resolve().parents[1]
        c = json.loads((root / "configs/default.json").read_text())
        execution = c.pop("gpu")
        validate_config(c)
        validate_execution(execution, c)
        import xml.etree.ElementTree as xml

        self.assertEqual(xml.parse(root / "envs/quadrotor.urdf").getroot().tag, "robot")


if __name__ == "__main__":
    unittest.main(verbosity=2)
