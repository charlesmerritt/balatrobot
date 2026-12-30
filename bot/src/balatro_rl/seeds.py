"""Run seeds. Rules (HANDOFF.md, fairness):

- every seed comes from a CSPRNG (`secrets`), 8 characters from the vanilla
  alphabet (`random_string` in misc_functions.lua: digits 1-9 and A-Z
  without O);
- seeds are never picked, filtered or retried based on outcomes, and never
  reach a policy (only the records of evaluations hold them);
- training and headline evaluations use fresh random seeds; the fixed dev
  set (`dev_seeds.txt`, generated once with this module) is only for paired
  A/B comparisons while tuning, and for the evaluations during training.
"""

from __future__ import annotations

import re
import secrets
from pathlib import Path

ALPHABET = "123456789ABCDEFGHIJKLMNPQRSTUVWXYZ"
DEV_SEEDS = Path(__file__).resolve().parents[2] / "dev_seeds.txt"


def random_seed() -> str:
    return "".join(secrets.choice(ALPHABET) for _ in range(8))


def parse_seeds(text: str | list[str]) -> list[str]:
    """'abcd1234, EFGH5678 ...' (or a list) -> ['ABCD1234', 'EFGH5678'], duplicates dropped.

    ValueError names any string that is not a Balatro seed (1-8 of 1-9 and A-Z without O)."""
    items = text if isinstance(text, list) else re.split(r"[\s,;]+", text)
    seeds = list(dict.fromkeys(s.strip().upper() for s in items if s.strip()))
    bad = [s for s in seeds if not re.fullmatch(f"[{ALPHABET}]{{1,8}}", s)]
    if bad:
        raise ValueError(
            f"not a Balatro seed (1-8 of 1-9, A-Z without O): {', '.join(bad[:5])}"
        )
    if not seeds:
        raise ValueError("no seeds given")
    return seeds


def read_seeds(path: str | Path, n: int) -> list[str]:
    """The first n seeds of a seed file (one per line), in order."""
    seeds = [s.strip() for s in Path(path).read_text().split() if s.strip()]
    if n > len(seeds):
        raise ValueError(f"only {len(seeds)} seeds in {path}")
    return seeds[:n]


def dev_seeds(n: int) -> list[str]:
    return read_seeds(DEV_SEEDS, n)


def write_new(path: Path, n: int) -> None:
    """Write n fresh CSPRNG seeds to a new file; an existing file is never rewritten
    (regenerating until a set looks good would be picking seeds by outcome)."""
    if path.exists():
        raise SystemExit(f"{path} exists; never regenerate a seed set")
    path.write_text("\n".join(random_seed() for _ in range(n)) + "\n")
    print("wrote", path)


if __name__ == "__main__":
    import sys

    if len(sys.argv) >= 3 and sys.argv[1] == "--new":
        # a confirmation set: python -m balatro_rl.seeds --new <path> [n=500]
        write_new(Path(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else 500)
    else:  # the dev set, generated only ever once
        write_new(DEV_SEEDS, 1000)
