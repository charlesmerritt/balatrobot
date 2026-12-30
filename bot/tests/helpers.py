"""Small experiments that a test can build, play and train in a second or two."""

from __future__ import annotations

import copy
from typing import Any

from balatro_rl.config import Experiment, build

TINY: dict[str, Any] = {
    "name": "tiny",
    "decisions": 4 * 128,
    "model": {"template": "entity_tiny"},
    "update": {"template": "smoke"},
    "evaluation": {"every": 2, "games": 4, "envs": 4},
}


def tiny(**changes: Any) -> Experiment:
    """TINY with whole sections or values replaced."""
    return build({**copy.deepcopy(TINY), **changes})
