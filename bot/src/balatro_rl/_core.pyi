"""The Rust extension (rust/src/lib.rs). `env.py` and `learner.py` wrap what is here."""

from typing import Any

import numpy as np

HAND_WINDOW: int
CHARGED_FREE_MOVES: int
NUM_SUBSETS: int
ACTION_DIM: int
MAX_TOKENS: int
D_GLOBAL: int
D_TOKEN: int
D_PREVIEW: int
D_CONTENT: int
CONTENT_ROWS: int

class VecEnv:
    def __init__(
        self,
        num_envs: int,
        spec: str,
        *,
        seed: int = 0,
        threads: int = 0,
        auto_reset: bool = True,
    ) -> None: ...
    @property
    def num_envs(self) -> int: ...
    def set_progress_scale(self, scale: float) -> None: ...
    def set_reward(self, spec: str) -> None: ...
    def reset(self, obs: Any, seeds: list[str] | None = None) -> None: ...
    def step(self, actions: np.ndarray, obs: Any, out: Any) -> None: ...
    def observe(self, obs: Any) -> None: ...
    def reset_one(
        self,
        i: int,
        seed: str | None = None,
        deck: str | None = None,
        stake: int | None = None,
    ) -> None: ...
    def snapshot(self, i: int) -> str: ...
    def restore(
        self,
        i: int,
        snapshot: str,
        *,
        resample: int | None = None,
        same_run: bool = False,
    ) -> None: ...
    def resample_hidden(self, i: int, seed: int) -> None: ...
    def bot_request(self, i: int, action: int) -> tuple[str, str] | None: ...

def credit_advantages(
    spec: str,
    steps: int,
    envs: int,
    rewards: np.ndarray,
    dones: np.ndarray,
    is_strategy: np.ndarray,
    passed: np.ndarray,
    values: np.ndarray,
    next_passed: np.ndarray,
    next_values: np.ndarray,
    out: np.ndarray,
) -> None: ...
def content_table() -> tuple[list[float], int, int]: ...
def subset_table() -> list[float]: ...
def move_label(action: int) -> str: ...
