"""Many Balatro runs at once, in the simulator (`balatro_rl._core`, on jackdaw's engine).

The arrays are allocated once and filled in place: a view of a batch changes with the next step.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence

import numpy as np
import torch

from balatro_rl import _core

HAND_WINDOW: int = _core.HAND_WINDOW
NUM_SUBSETS: int = _core.NUM_SUBSETS
ACTION_DIM: int = _core.ACTION_DIM
MAX_TOKENS: int = _core.MAX_TOKENS
D_GLOBAL: int = _core.D_GLOBAL
D_TOKEN: int = _core.D_TOKEN
D_PREVIEW: int = _core.D_PREVIEW
D_CONTENT: int = _core.D_CONTENT
CONTENT_ROWS: int = _core.CONTENT_ROWS

# What the network reads: name, shape of one row, type.
OBS_FIELDS: tuple[tuple[str, tuple[int, ...], type], ...] = (
    ("global_feats", (D_GLOBAL,), np.float32),
    ("tok_valid", (MAX_TOKENS,), np.uint8),
    ("tok_kind", (MAX_TOKENS,), np.int16),
    ("tok_center", (MAX_TOKENS,), np.int16),
    ("tok_slot", (MAX_TOKENS,), np.int16),
    ("tok_feats", (MAX_TOKENS, D_TOKEN), np.float32),
    ("previews", (NUM_SUBSETS, D_PREVIEW), np.float32),
    ("mask", (ACTION_DIM,), np.uint8),
)
# What the trainer needs beside them.
INFO_FIELDS = (("is_strategy", (), np.uint8), ("passed", (), np.int16))
STEP_FIELDS = (
    ("reward", np.float32),
    ("reward_progress", np.float32),
    ("terminated", np.uint8),
    ("truncated", np.uint8),
    ("ep_won", np.uint8),
    ("ep_ante", np.float32),
    ("ep_blinds", np.float32),
    ("ep_passed", np.float32),
    ("ep_steps", np.int32),
)


class ObsArrays:
    """One observation per environment, in arrays the engine writes to."""

    global_feats: np.ndarray
    tok_valid: np.ndarray
    tok_kind: np.ndarray
    tok_center: np.ndarray
    tok_slot: np.ndarray
    tok_feats: np.ndarray
    previews: np.ndarray
    mask: np.ndarray
    # a decision between rounds (strategy), not in one (tactics)
    is_strategy: np.ndarray
    # blinds cleared or skipped so far
    passed: np.ndarray

    def __init__(self, n: int) -> None:
        for name, shape, kind in OBS_FIELDS + INFO_FIELDS:
            setattr(self, name, np.zeros((n, *shape), dtype=kind))

    def tensors(self, device: torch.device | str = "cpu") -> dict[str, torch.Tensor]:
        """The network's inputs. On the CPU they share the arrays' memory."""
        return {
            name: torch.from_numpy(getattr(self, name)).to(device, non_blocking=True)
            for name, _, _ in OBS_FIELDS
        }


class StepArrays:
    """What the last step gave. The `ep_*` arrays hold only where an episode ended."""

    reward: np.ndarray
    reward_progress: np.ndarray
    terminated: np.ndarray
    truncated: np.ndarray
    ep_won: np.ndarray
    ep_ante: np.ndarray
    ep_blinds: np.ndarray  # cleared
    ep_passed: np.ndarray  # cleared or skipped
    ep_steps: np.ndarray

    def __init__(self, n: int) -> None:
        for name, kind in STEP_FIELDS:
            setattr(self, name, np.zeros(n, dtype=kind))

    @property
    def done(self) -> np.ndarray:
        return (self.terminated | self.truncated).astype(bool)


class VecEnv:
    """`num_envs` runs stepped together. `spec` is `Experiment.env_spec`."""

    def __init__(
        self,
        num_envs: int,
        spec: str,
        *,
        seed: int = 0,
        threads: int = 0,
        auto_reset: bool = True,
    ) -> None:
        self.num_envs = num_envs
        self.core = _core.VecEnv(
            num_envs, spec, seed=seed, threads=threads, auto_reset=auto_reset
        )
        self.obs = ObsArrays(num_envs)
        self.out = StepArrays(num_envs)

    def reset(self, seeds: Sequence[str] | None = None) -> ObsArrays:
        self.core.reset(self.obs, None if seeds is None else list(seeds))
        return self.obs

    def step(self, actions: np.ndarray) -> StepArrays:
        """Take one move in every environment; -1 leaves one alone. Raises on an illegal move."""
        self.core.step(np.ascontiguousarray(actions, np.int64), self.obs, self.out)
        return self.out

    def observe(self) -> ObsArrays:
        """Refresh the observations after `reset_one` or `restore`."""
        self.core.observe(self.obs)
        return self.obs

    def reset_one(
        self,
        i: int,
        seed: str | None = None,
        deck: str | None = None,
        stake: int | None = None,
    ) -> None:
        self.core.reset_one(i, seed, deck, stake)

    def set_progress_scale(self, scale: float) -> None:
        self.core.set_progress_scale(scale)

    def set_reward(self, engine: Mapping[str, float]) -> None:
        """Pay by another reward from the next step on (`RewardSpec.engine`). The games go on."""
        self.core.set_reward(json.dumps(dict(engine)))

    def snapshot(self, i: int) -> str:
        """The whole state, hidden parts included. Never show it to a policy."""
        return self.core.snapshot(i)

    def restore(
        self, i: int, snapshot: str, *, resample: int | None = None, same_run=False
    ) -> None:
        self.core.restore(i, snapshot, resample=resample, same_run=same_run)

    def bot_request(self, i: int, action: int) -> tuple[str, dict] | None:
        """The BalatroBot call a move makes; None while it is still choosing targets."""
        r = self.core.bot_request(i, action)
        return None if r is None else (r[0], json.loads(r[1]))


def move_label(action: int) -> str:
    return _core.move_label(action)


def content_table() -> np.ndarray:
    flat, rows, cols = _core.content_table()
    return np.asarray(flat, np.float32).reshape(rows, cols)


def subset_table() -> np.ndarray:
    """`(637, 10)`: which cards of the hand window each playable set holds."""
    return np.asarray(_core.subset_table(), np.float32).reshape(
        NUM_SUBSETS, HAND_WINDOW
    )
