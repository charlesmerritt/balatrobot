"""Saved policies: the weights with the experiment they came from, so a file is enough to play it."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from balatro_rl.config import ConfigError, Experiment, from_plain
from balatro_rl.model import EntityPolicy

FORMAT = (
    4  # earlier ones have no record of the games they were trained on, or of the stage
)


@dataclass
class Checkpoint:
    experiment: Experiment
    policy: EntityPolicy
    # the training weights and optimizers, to resume from; the policy may be their moving average
    training: dict[str, Any]
    version: int
    decisions: int


def new_policy(exp: Experiment) -> EntityPolicy:
    return EntityPolicy(exp.model, exp.value, exp.value_range())


def save(
    path: Path,
    exp: Experiment,
    policy: EntityPolicy,
    version: int,
    decisions: int,
    training: dict[str, Any] | None = None,
) -> None:
    """Write a checkpoint, whole or not at all."""
    tmp = path.with_name(path.name + ".tmp")
    torch.save(
        {
            "format": FORMAT,
            "experiment": exp.to_plain(),
            "policy": policy.state_dict(),
            "training": training or {},
            "version": version,
            "decisions": decisions,
        },
        tmp,
    )
    tmp.replace(path)


def load(path: str | Path, device: torch.device | str = "cpu") -> Checkpoint:
    """Read a checkpoint. Only tensors and plain values are loaded, never code."""
    d = torch.load(path, map_location=device, weights_only=True)
    if not isinstance(d, dict) or d.get("format") != FORMAT:
        raise ConfigError(
            f"{path} is not a checkpoint of this version of the trainer: it needs the code it was "
            "trained with (for ppo1 to ppo4, see bot/docs/adr/0004)"
        )
    exp = from_plain(d["experiment"])
    policy = new_policy(exp).to(device)
    policy.load_state_dict(d["policy"])
    policy.eval()
    return Checkpoint(exp, policy, d["training"], d["version"], d["decisions"])
