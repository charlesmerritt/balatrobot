"""PPO: play a batch, credit every decision, and learn from it.

Strategy and tactics are credited by separate chains (`credit.rs`), judged by separate critics, and have
their advantages scaled separately, so the many small choices in a round don't drown the few between
them. The update follows PRNT's (MIT, see rust/LICENSE-PRNT): large batches, and a KL check before each
step instead of after it.
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn.functional as F

from balatro_rl import _core
from balatro_rl.env import OBS_FIELDS, ObsArrays, VecEnv
from balatro_rl.model import EntityPolicy
from balatro_rl.optim import Average, Optimizers
from balatro_rl.templates import CreditSpec, ExplorationSpec, UpdateSpec, to_plain


def sample(logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """A move from the policy, and its log-probability."""
    logp = F.log_softmax(logits, -1)
    a = torch.multinomial(logp.exp(), 1)
    return a.squeeze(-1), logp.gather(-1, a).squeeze(-1)


def advantages(
    spec: CreditSpec,
    rewards: np.ndarray,
    dones: np.ndarray,
    is_strategy: np.ndarray,
    passed: np.ndarray,
    values: np.ndarray,
    next_passed: np.ndarray,
    next_values: np.ndarray,
) -> np.ndarray:
    """`(T, N)` advantages. `values` are the estimates of the critic that owns each decision."""
    steps, envs = rewards.shape
    out = np.zeros((steps, envs), np.float32)

    def array(a: np.ndarray, kind: type) -> np.ndarray:
        return np.ascontiguousarray(a, kind)

    _core.credit_advantages(
        json.dumps(to_plain(spec)),
        steps,
        envs,
        array(rewards, np.float32),
        array(dones, np.uint8),
        array(is_strategy, np.uint8),
        array(passed, np.int16),
        array(values, np.float32),
        array(next_passed, np.int16),
        array(next_values, np.float32),
        out,
    )
    return out


@dataclass
class Episodes:
    """The runs that ended in a batch."""

    won: list[bool] = field(default_factory=list)
    ante: list[float] = field(default_factory=list)
    blinds: list[float] = field(default_factory=list)
    steps: list[int] = field(default_factory=list)
    truncated: int = 0


class Batch:
    """`steps` decisions of every environment."""

    def __init__(self, steps: int, envs: int, pin: bool) -> None:
        self.steps, self.envs = steps, envs
        self.obs: dict[str, torch.Tensor] = {}
        for name, shape, kind in OBS_FIELDS:
            # the play facts are most of the memory, and need no more precision than this
            dtype = torch.bfloat16 if name == "previews" else _DTYPES[kind]
            self.obs[name] = torch.zeros(
                (steps, envs, *shape), dtype=dtype, pin_memory=pin
            )
        t = (steps, envs)
        self.action = torch.zeros(t, dtype=torch.int64)
        self.logp = torch.zeros(t)
        self.value = torch.zeros(t)
        self.reward = np.zeros(t, np.float32)
        self.progress = np.zeros(t, np.float32)
        self.done = np.zeros(t, np.uint8)
        self.is_strategy = np.zeros(t, np.uint8)
        self.passed = np.zeros(t, np.int16)

    def store_obs(self, t: int, obs: ObsArrays) -> dict[str, torch.Tensor]:
        for name, rows in self.obs.items():
            rows[t].copy_(torch.from_numpy(getattr(obs, name)))
        self.is_strategy[t] = obs.is_strategy
        self.passed[t] = obs.passed
        return {name: rows[t] for name, rows in self.obs.items()}


_DTYPES = {np.float32: torch.float32, np.uint8: torch.uint8, np.int16: torch.int16}


@torch.inference_mode()
def play(
    policy: EntityPolicy, env: VecEnv, batch: Batch, device: torch.device
) -> tuple[Episodes, np.ndarray, np.ndarray]:
    """Fill a batch by sampling from the policy, from wherever the runs stand.

    Also returns the blinds passed and the value of the state after it."""
    policy.eval()
    eps = Episodes()
    for t in range(batch.steps):
        rows = batch.store_obs(t, env.obs)
        out = policy({k: v.to(device, non_blocking=True) for k, v in rows.items()})
        action, logp = sample(out.logits)
        is_strategy = torch.from_numpy(env.obs.is_strategy).to(device)
        batch.action[t] = action.cpu()
        batch.logp[t] = logp.cpu()
        batch.value[t] = out.value(is_strategy).cpu()
        res = env.step(batch.action[t].numpy())
        batch.reward[t] = res.reward
        batch.progress[t] = res.reward_progress
        batch.done[t] = res.done
        for i in np.flatnonzero(res.done):
            eps.won.append(bool(res.ep_won[i]))
            eps.ante.append(float(res.ep_ante[i]))
            eps.blinds.append(float(res.ep_blinds[i]))
            eps.steps.append(int(res.ep_steps[i]))
            eps.truncated += int(res.truncated[i])
    out = policy(env.obs.tensors(device))
    after = out.value(torch.from_numpy(env.obs.is_strategy).to(device))
    return eps, env.obs.passed.copy(), after.cpu().numpy()


def standardised(x: torch.Tensor, groups: torch.Tensor) -> torch.Tensor:
    """Mean 0 and deviation 1 within each group."""
    out = x.clone()
    for g in groups.unique():
        at = groups == g
        if at.sum() > 1:
            out[at] = (x[at] - x[at].mean()) / x[at].std(correction=0).clamp_min(1e-6)
    return out


class _Means:
    """Weighted means of named numbers, summed on the device and read once."""

    def __init__(self) -> None:
        self.sums: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}

    def add(
        self, name: str, x: torch.Tensor, where: torch.Tensor | None = None
    ) -> None:
        x = x.detach()
        w = torch.ones_like(x) if where is None else where.to(x.dtype)
        total, count = self.sums.get(name, (x.new_zeros(()), x.new_zeros(())))
        self.sums[name] = total + (x * w).sum(), count + w.sum()

    def read(self) -> dict[str, float]:
        return {
            k: float(t / c) if float(c) else math.nan for k, (t, c) in self.sums.items()
        }


def clipped_loss(ratio: torch.Tensor, adv: torch.Tensor, clip: float) -> torch.Tensor:
    """PPO's: nothing is gained by moving a probability further than `clip` in one update."""
    return -torch.minimum(ratio * adv, ratio.clamp(1 - clip, 1 + clip) * adv)


def update(
    policy: EntityPolicy,
    optimizers: Optimizers,
    average: Average | None,
    batch: Batch,
    adv: np.ndarray,
    spec: UpdateSpec,
    explore: ExplorationSpec,
    explore_scale: float,
    max_grad_norm: float,
    device: torch.device,
    rng: torch.Generator,
) -> dict[str, float]:
    """Learn from one batch. Returns what happened, for the log."""
    n = batch.steps * batch.envs
    flat = {k: v.reshape(n, *v.shape[2:]) for k, v in batch.obs.items()}
    kind = torch.from_numpy(batch.is_strategy.reshape(n)).bool()
    raw_adv = torch.from_numpy(adv.reshape(n))
    value = batch.value.reshape(n)
    target = raw_adv + value
    scaled = standardised(raw_adv, kind)
    action, logp = batch.action.reshape(n), batch.logp.reshape(n)

    policy.train()
    means, steps, stopped = _Means(), 0, False
    grad_norms: list[float] = []
    for _ in range(spec.epochs):
        order = torch.randperm(n, generator=rng)
        for start in range(0, n, spec.minibatch):
            chosen = order[start : start + spec.minibatch]
            if len(chosen) < spec.minibatch // 2:
                continue  # a stub of a batch would step as far as a full one
            optimizers.zero_grad()
            parts = _Means()
            for at in chosen.split(spec.microbatch):
                m = {k: v[at].to(device, non_blocking=True) for k, v in flat.items()}
                s = kind[at].to(device)
                out = policy(m)
                lp = F.log_softmax(out.logits, -1)
                new = lp.gather(-1, action[at, None].to(device)).squeeze(-1)
                log_ratio = new - logp[at].to(device)
                ratio = log_ratio.exp()
                a = scaled[at].to(device)
                pg = clipped_loss(ratio, a, spec.clip)
                y = target[at].to(device)
                v_loss = torch.where(
                    s,
                    policy.critic_strategy.loss(out.raw_strategy, y),
                    policy.critic_tactics.loss(out.raw_tactics, y),
                )
                entropy = -(lp.exp() * lp.clamp_min(-100)).sum(-1)
                bonus = entropy
                if explore.normalised:
                    legal = m["mask"].float().sum(-1)
                    bonus = entropy / legal.log().clamp_min(math.log(2))
                weight = torch.where(s, explore.strategy, explore.tactics)
                loss = (
                    pg + spec.value_weight * v_loss - explore_scale * weight * bonus
                ).sum() / len(chosen)
                loss.backward()
                parts.add("kl", ratio.detach() - 1 - log_ratio.detach())
                parts.add("policy_loss", pg)
                parts.add("clip_share", ((ratio - 1).abs() > spec.clip).float())
                for name, w in (("strategy", s), ("tactics", ~s)):
                    parts.add(f"value_loss_{name}", v_loss, w)
                    parts.add(f"entropy_{name}", entropy, w)
            stats = parts.read()
            if not math.isfinite(stats["kl"]):
                raise FloatingPointError("the update gave a KL that is not a number")
            if spec.target_kl and stats["kl"] > 1.5 * spec.target_kl:
                stopped = True
                break
            norm = torch.nn.utils.clip_grad_norm_(policy.parameters(), max_grad_norm)
            grad_norms.append(float(norm))
            if not math.isfinite(grad_norms[-1]):  # the weights are still good
                raise FloatingPointError(
                    "the update gave a gradient that is not a number"
                )
            optimizers.step()
            if average is not None:
                average.update(policy)
            steps += 1
            for k, v in stats.items():
                if not math.isnan(v):
                    means.add(k, torch.tensor(v))
        if stopped:
            break
    optimizers.zero_grad()

    result: dict[str, float] = defaultdict(float, means.read())
    result["steps"] = steps
    result["stopped_early"] = float(stopped)
    result["grad_norm"] = float(np.mean(grad_norms)) if grad_norms else 0.0
    for name, w in (("strategy", kind), ("tactics", ~kind)):
        result[f"explained_{name}"] = _explained(value[w], target[w])
        result[f"share_{name}"] = float(w.float().mean())
    return dict(result)


def _explained(value: torch.Tensor, target: torch.Tensor) -> float:
    """The share of the targets' variance the critic accounts for."""
    if len(target) < 2 or float(target.var()) < 1e-12:
        return 0.0
    return float(1 - (target - value).var() / target.var())
