"""Win rates with their uncertainty."""

from __future__ import annotations

import math
from collections.abc import Sequence


def wilson(wins: int, games: int, z: float = 1.96) -> tuple[float, float]:
    """The 95% interval of a win rate."""
    if games == 0:
        return 0.0, 1.0
    p, z2 = wins / games, z * z
    mid = (p + z2 / (2 * games)) / (1 + z2 / games)
    half = z / (1 + z2 / games) * math.sqrt(p * (1 - p) / games + z2 / (4 * games**2))
    return max(0.0, mid - half), min(1.0, mid + half)


def mcnemar(a: Sequence[bool], b: Sequence[bool]) -> dict[str, float]:
    """Two policies on the same seeds: the difference in win rate, and the exact p-value.

    Only seeds that one won and the other lost say anything about which is better.
    """
    if len(a) != len(b):
        raise ValueError("a paired comparison needs the same seeds")
    only_a = sum(x and not y for x, y in zip(a, b, strict=True))
    only_b = sum(y and not x for x, y in zip(a, b, strict=True))
    n, k = only_a + only_b, min(only_a, only_b)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2**n if n else 1.0
    return {
        "games": len(a),
        "only_a": only_a,
        "only_b": only_b,
        "difference": (only_a - only_b) / len(a) if a else 0.0,
        "p": min(1.0, 2 * tail),
    }
