"""Paired comparison of two evaluations on the same dev seeds.

    uv run python scripts/ab_compare.py NAME_A NAME_B

Joins runs/eval/NAME_A.jsonl and NAME_B.jsonl on `seed` (infra failures are
not game records, so they never enter), then reports win rates with Wilson
95% CIs on the paired set, discordant pairs with an exact two-sided sign
test, and the paired difference in blinds passed (24 = win; a loss passes
round - 1 blinds) with its standard error.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return 0.0, 0.0
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def sign_test(a: int, b: int) -> float:
    """Exact two-sided binomial test of a vs b discordant pairs (p = 1/2)."""
    n = a + b
    if n == 0:
        return 1.0
    k = min(a, b)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2**n
    return min(1.0, 2 * p)


def load(name: str) -> dict[str, dict]:
    out = {}
    for line in open(ROOT / "runs/eval" / f"{name}.jsonl"):
        r = json.loads(line)
        if r.get("infra") or not r.get("seed"):
            continue
        out[r["seed"]] = r
    return out


def blinds(r: dict) -> int:
    return 24 if r["won"] else max(0, int(r.get("round") or 1) - 1)


def compare(a_name: str, b_name: str) -> dict:
    A, B = load(a_name), load(b_name)
    seeds = sorted(set(A) & set(B))
    n = len(seeds)
    wa = sum(A[s]["won"] for s in seeds)
    wb = sum(B[s]["won"] for s in seeds)
    only_a = sum(1 for s in seeds if A[s]["won"] and not B[s]["won"])
    only_b = sum(1 for s in seeds if B[s]["won"] and not A[s]["won"])
    d = [blinds(B[s]) - blinds(A[s]) for s in seeds]
    md = sum(d) / n if n else 0.0
    sd = math.sqrt(sum((x - md) ** 2 for x in d) / max(1, n - 1)) if n > 1 else 0.0
    return {
        "a": a_name,
        "b": b_name,
        "pairs": n,
        "a_wins": wa,
        "a_rate": round(wa / n, 4) if n else 0,
        "a_ci": [round(x, 4) for x in wilson(wa, n)],
        "b_wins": wb,
        "b_rate": round(wb / n, 4) if n else 0,
        "b_ci": [round(x, 4) for x in wilson(wb, n)],
        "only_a": only_a,
        "only_b": only_b,
        "sign_p": round(sign_test(only_a, only_b), 4),
        "blinds_diff": round(md, 3),
        "blinds_se": round(sd / math.sqrt(n), 3) if n else 0.0,
        "a_mean_ante": round(sum(A[s]["ante"] for s in seeds) / n, 3) if n else 0,
        "b_mean_ante": round(sum(B[s]["ante"] for s in seeds) / n, 3) if n else 0,
    }


if __name__ == "__main__":
    print(json.dumps(compare(sys.argv[1], sys.argv[2]), indent=1))
