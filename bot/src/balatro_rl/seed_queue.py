"""Seeds queued by hand for a PPO run: the dashboard adds to the queue, the trainer works through it.

The user may put chosen seeds into training on purpose (hard cases, n games each; see the seed rule in
HANDOFF.md). The trainer's replay cycles also queue seeds here (`kind` "hard", picked by
`balatro_rl.hard_cases`); requests from the dashboard have no kind. Eval windows never use queued seeds.

Files in runs/rl/<name>/:

- seed_queue.jsonl  requests, append-only (written by the dashboard):
  {"batch", "ts", "mode": "probe" | "train", "seeds": [{"seed", "n"}], "kind"?: "hard"}, or {"clear": true, "ts"}, which
  drops every earlier request's unplayed games;
- seed_queue_done.json  games played per batch and seed, {batch: {seed: k}} (written by the trainer only).

The queue outlives the trainer: games one trainer did not play, the next one plays. A game counts as played
when it finishes or fails on infrastructure (a bad seed cannot loop forever); a game cut short by a stop
does not count and is played again.
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path

from balatro_rl.seeds import ALPHABET

MODES = ("probe", "train")
MAX_N = 1000  # games per seed in one request
MAX_SEEDS = 200  # seeds in one request
SEED_RE = re.compile(f"^[{ALPHABET}]{{1,8}}$")


def parse_seeds(text) -> list[str]:
    """'abcd1234, EFGH5678 ...' (or a list) -> ['ABCD1234', 'EFGH5678'], duplicates dropped.

    ValueError names any string that is not a Balatro seed (1-8 of 1-9 and A-Z without O).
    """
    items = text if isinstance(text, list) else re.split(r"[\s,;]+", str(text or ""))
    seeds = list(dict.fromkeys(str(s).strip().upper() for s in items if str(s).strip()))
    bad = [s for s in seeds if not SEED_RE.match(s)]
    if bad:
        raise ValueError(
            f"not a Balatro seed (1-8 of 1-9, A-Z without O): {', '.join(bad[:5])}"
        )
    if not seeds:
        raise ValueError("no seeds given")
    if len(seeds) > MAX_SEEDS:
        raise ValueError(f"at most {MAX_SEEDS} seeds per request")
    return seeds


class SeedQueue:
    def __init__(self, run_dir: Path):
        self.requests_path = run_dir / "seed_queue.jsonl"
        self.done_path = run_dir / "seed_queue_done.json"

    # -- the dashboard -----------------------------------------------------------------------------------

    def add(self, seeds, mode: str, n: int = 1) -> dict:
        """Queue `n` games on each seed; returns the request."""
        if mode not in MODES:
            raise ValueError("mode is probe or train")
        try:
            n = int(n)
        except (TypeError, ValueError):
            raise ValueError("n is a number of games per seed") from None
        if not 1 <= n <= MAX_N:
            raise ValueError(f"n is 1..{MAX_N} games per seed")
        req = {
            "batch": f"b{time.time_ns() // 1000 % 10**12}",
            "ts": round(time.time(), 1),
            "mode": mode,
            "seeds": [{"seed": s, "n": n} for s in parse_seeds(seeds)],
        }
        self._append(req)
        return req

    def add_counts(self, counts: dict[str, int], mode: str, kind: str) -> dict:
        """Queue counts[seed] games on each seed in one request tagged `kind` (the trainer's replay cycles)."""
        if mode not in MODES:
            raise ValueError("mode is probe or train")
        seeds = parse_seeds(list(counts))
        req = {
            "batch": f"{kind[:1]}{time.time_ns() // 1000 % 10**12}",
            "ts": round(time.time(), 1),
            "mode": mode,
            "kind": kind,
            "seeds": [
                {"seed": s, "n": max(1, min(MAX_N, int(counts[s])))} for s in seeds
            ],
        }
        self._append(req)
        return req

    def clear(self) -> int:
        """Drop every queued game not played yet; returns how many were dropped."""
        left = sum(p["left"] for p in self.pending())
        self._append({"clear": True, "ts": round(time.time(), 1)})
        return left

    # -- both ----------------------------------------------------------------------------------------------

    def pending(self) -> list[dict]:
        """Games still to play, oldest request first: [{"batch", "mode", "kind", "seed", "n", "done", "left"}]."""
        reqs: list[dict] = []
        for r in self._requests():
            if r.get("clear"):
                reqs = []
            elif (
                r.get("mode") in MODES
                and isinstance(r.get("batch"), str)
                and isinstance(r.get("seeds"), list)
            ):
                reqs.append(r)
        done = self.done()
        out = []
        for r in reqs:
            for s in r["seeds"]:
                if (
                    not isinstance(s, dict)
                    or not isinstance(s.get("seed"), str)
                    or not isinstance(s.get("n"), int)
                ):
                    continue
                k = done.get(r["batch"], {}).get(s["seed"], 0)
                if k < s["n"]:
                    out.append(
                        {
                            "batch": r["batch"],
                            "mode": r["mode"],
                            "kind": r.get("kind"),
                            "seed": s["seed"],
                            "n": s["n"],
                            "done": k,
                            "left": s["n"] - k,
                        }
                    )
        return out

    def done(self) -> dict[str, dict[str, int]]:
        try:
            d = json.loads(self.done_path.read_text())
        except (OSError, ValueError):
            return {}
        return d if isinstance(d, dict) else {}

    # -- the trainer ---------------------------------------------------------------------------------------

    def record(self, batch: str, seed: str) -> None:
        """One more game of `seed` from request `batch` was played."""
        d = self.done()
        d.setdefault(batch, {})[seed] = d.get(batch, {}).get(seed, 0) + 1
        tmp = self.done_path.with_name(self.done_path.name + ".tmp")
        tmp.write_text(json.dumps(d))
        tmp.replace(self.done_path)

    def _append(self, rec: dict) -> None:
        self.requests_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.requests_path, "a+b") as fh:
            fh.seek(0, 2)
            torn = (
                fh.tell() > 0 and (fh.seek(-1, 2), fh.read(1))[1] != b"\n"
            )  # a writer died mid-line
            fh.write((("\n" if torn else "") + json.dumps(rec) + "\n").encode())

    def _requests(self) -> list[dict]:
        try:
            lines = self.requests_path.read_text().splitlines()
        except OSError:
            return []
        out = []
        for line in lines:
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if isinstance(r, dict):
                out.append(r)
        return out
