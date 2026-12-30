"""Playing a policy greedily on given seeds in the simulator, one run per seed.

A simulator win rate is for tuning. Results of the two engines are never pooled: every record says which
engine it came from, and headline numbers come from the real game (`live.py`).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass

import numpy as np
import torch

from balatro_rl.env import VecEnv
from balatro_rl.model import EntityPolicy
from balatro_rl.stats import wilson
from balatro_rl.templates import Deck, Stake

SIMULATOR = "simulator"
REAL = "real"


@dataclass
class GameRecord:
    """One finished run. The seed is for reproducing it; no policy ever sees it."""

    seed: str
    deck: str
    stake: str
    engine: str
    won: bool
    ante: int
    # behind the run when it ended, skipped ones included
    blinds: int
    # that the policy made: steps with one legal move don't count
    decisions: int
    reason: str = ""

    def to_json(self) -> dict:
        return asdict(self)


def greedy(policy: EntityPolicy, obs: dict[str, torch.Tensor]) -> torch.Tensor:
    return policy(obs).logits.argmax(-1)


@torch.inference_mode()
def play_seeds(
    policy: EntityPolicy,
    spec: str,
    deck: Deck,
    stake: Stake,
    seeds: Sequence[str],
    *,
    envs: int = 128,
    device: torch.device | str = "cpu",
    threads: int = 0,
) -> list[GameRecord]:
    """One greedy run on each seed. `spec` gives the rules; its setups are ignored."""
    if not seeds:
        return []
    policy.eval()
    envs = min(envs, len(seeds))
    env = VecEnv(envs, spec, threads=threads, auto_reset=False)
    records: list[GameRecord | None] = [None] * len(seeds)
    playing = list(range(envs))  # the index of each environment's seed, -1 when idle
    decisions = np.zeros(envs, np.int64)
    for i, k in enumerate(playing):
        env.reset_one(i, seeds[k], deck.key, stake.level)
    env.observe()
    following = envs
    while any(k >= 0 for k in playing):
        moves = greedy(policy, env.obs.tensors(device)).cpu().numpy()
        moves[[i for i, k in enumerate(playing) if k < 0]] = -1
        res = env.step(moves)
        decisions += moves >= 0
        ended = np.flatnonzero(res.done)
        for i in ended:
            records[playing[i]] = GameRecord(
                seed=seeds[playing[i]],
                deck=deck.value,
                stake=stake.value,
                engine=SIMULATOR,
                won=bool(res.ep_won[i]),
                ante=int(res.ep_ante[i]),
                blinds=int(res.ep_passed[i]),
                decisions=int(decisions[i]),
                reason="step limit" if res.truncated[i] else "",
            )
            playing[i], decisions[i] = -1, 0
            if following < len(seeds):
                playing[i] = following
                env.reset_one(i, seeds[following], deck.key, stake.level)
                following += 1
        if len(ended):
            env.observe()
    return [r for r in records if r is not None]


def summary(records: Sequence[GameRecord]) -> dict:
    """The win rate with its interval, and how far the runs got. One engine and setup only."""
    kinds = {(r.engine, r.deck, r.stake) for r in records}
    if len(kinds) > 1:
        raise ValueError(f"these games are not one evaluation: {sorted(kinds)}")
    n, wins = len(records), sum(r.won for r in records)
    lo, hi = wilson(wins, n)
    out: dict = {"games": n, "wins": wins, "win_rate": wins / n if n else 0.0}
    out |= {"wilson95": [round(lo, 4), round(hi, 4)]}
    if records:
        engine, deck, stake = next(iter(kinds))
        out |= {"engine": engine, "deck": deck, "stake": stake}
        out["mean_ante"] = round(float(np.mean([r.ante for r in records])), 3)
        out["mean_blinds"] = round(float(np.mean([r.blinds for r in records])), 3)
        out["step_limit"] = sum(r.reason == "step limit" for r in records)
    return out
