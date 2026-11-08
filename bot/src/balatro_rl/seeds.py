"""Run seeds. Rules (HANDOFF.md, fairness):

- every seed comes from a CSPRNG (`secrets`), 8 characters from the vanilla
  alphabet (`random_string` in misc_functions.lua: digits 1-9 and A-Z
  without O);
- seeds are never picked, filtered or retried based on outcomes, and never
  reach the policy / expert / decision features (only the eval JSONL);
- training and headline evaluations use fresh random seeds; the fixed dev
  set (`dev_seeds.txt`, generated once with this module) is only for paired
  A/B comparisons while tuning. Exception: seeds the user queues by hand
  from the dashboard (`seed_queue.py`, hand-picked hard cases) may join
  training; eval windows never use them.
"""

from __future__ import annotations

import secrets
from pathlib import Path

ALPHABET = "123456789ABCDEFGHIJKLMNPQRSTUVWXYZ"
DEV_SEEDS = Path(__file__).resolve().parents[2] / "dev_seeds.txt"


def random_seed() -> str:
    return "".join(secrets.choice(ALPHABET) for _ in range(8))


def dev_seeds(n: int) -> list[str]:
    seeds = [s.strip() for s in DEV_SEEDS.read_text().split() if s.strip()]
    if n > len(seeds):
        raise ValueError(f"only {len(seeds)} dev seeds")
    return seeds[:n]


if __name__ == "__main__":  # (re)generate the dev set — only ever once
    if DEV_SEEDS.exists():
        raise SystemExit(f"{DEV_SEEDS} exists; never regenerate it")
    DEV_SEEDS.write_text("\n".join(random_seed() for _ in range(1000)) + "\n")
    print("wrote", DEV_SEEDS)
