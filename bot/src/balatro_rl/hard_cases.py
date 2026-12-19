"""Hard cases: seeds of hard training games, kept so the trainer can replay them in cycles.

The user asked for this (2026-11-30): remember seeds the bot lost or barely won, and alternate cycles of
fresh random seeds with cycles that replay those seeds. Replays are *replay games* (ADR 0001): the policy
still never observes the seed, but the games are marked as replays, kept out of the fresh-seed training win
rate and never used in an evaluation. Hard cases are capped at 20% of training games (HANDOFF.md).

Only regular training games (fresh CSPRNG seed, sampled policy) feed the pool: never eval-window games,
probes, or games on seeds queued by hand or by a replay cycle.

File runs/rl/<name>/hard_cases.jsonl, append-only:

- {"kind": "add", "seed", "ts", "reason": "lost" | "close", "ante", "blind", "game_id", "version"}
- {"kind": "replay", "seed", "ts", "won", "ante", "batch", "version"}

A seed leaves the pool after `max_replays` replays or `retire_wins` replay wins.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

MAX_REPLAY_SHARE = (
    0.2  # hard cases: at most 20% of training games (HANDOFF.md, "Replay games")
)


def challenge(rec: dict) -> str | None:
    """Why a finished game counts as hard: "lost", "close" (won on the last hand of the last blind) or None."""
    if rec.get("infra"):
        return None
    if not rec.get("won"):
        return "lost"
    hl = (rec.get("death") or {}).get("hands_left")
    if isinstance(hl, int) and hl <= 1:
        return "close"
    return None


class HardCases:
    def __init__(self, run_dir: Path, max_replays: int = 3, retire_wins: int = 2):
        self.path = run_dir / "hard_cases.jsonl"
        self.max_replays = max_replays
        self.retire_wins = retire_wins

    def consider(self, rec: dict) -> str | None:
        """Add a regular training game's seed if the game was hard; returns the reason or None."""
        seed = rec.get("seed")
        why = challenge(rec)
        if not seed or why is None or seed in self.pool():
            return None
        d = rec.get("death") or {}
        self._append(
            {
                "kind": "add",
                "seed": seed,
                "ts": round(time.time(), 1),
                "reason": why,
                "ante": rec.get("ante"),
                "blind": d.get("blind"),
                "game_id": rec.get("game_id"),
                "version": rec.get("version"),
            }
        )
        return why

    def record_replay(self, rec: dict, batch: str | None) -> None:
        self._append(
            {
                "kind": "replay",
                "seed": rec.get("seed"),
                "ts": round(time.time(), 1),
                "won": bool(rec.get("won")),
                "ante": rec.get("ante"),
                "batch": batch,
                "version": rec.get("version"),
            }
        )

    def pool(self) -> dict[str, dict]:
        """seed -> {"reason", "added", "replays", "wins"} for every seed ever added."""
        out: dict[str, dict] = {}
        for e in self._events():
            s = e.get("seed")
            if not isinstance(s, str):
                continue
            if e.get("kind") == "add" and s not in out:
                out[s] = {
                    "reason": e.get("reason"),
                    "added": e.get("ts") or 0,
                    "replays": 0,
                    "wins": 0,
                }
            elif e.get("kind") == "replay" and s in out:
                out[s]["replays"] += 1
                out[s]["wins"] += int(bool(e.get("won")))
        return out

    def active(self) -> dict[str, dict]:
        return {
            s: p
            for s, p in self.pool().items()
            if p["replays"] < self.max_replays and p["wins"] < self.retire_wins
        }

    def pick(self, n_games: int) -> dict[str, int]:
        """A replay cycle of up to `n_games` games: seed -> games. Least-replayed first, then newest.

        One game per seed while there are enough seeds; with fewer, seeds get more games, up to what is left
        of their `max_replays`.
        """
        act = sorted(
            self.active().items(), key=lambda kv: (kv[1]["replays"], -kv[1]["added"])
        )
        out: dict[str, int] = {}
        left = n_games
        while left > 0:
            gave = False
            for s, p in act:
                if left <= 0:
                    break
                if p["replays"] + out.get(s, 0) < self.max_replays:
                    out[s] = out.get(s, 0) + 1
                    left -= 1
                    gave = True
            if not gave:
                break
        return out

    def _append(self, e: dict) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "a") as fh:
            fh.write(json.dumps(e) + "\n")

    def _events(self) -> list[dict]:
        try:
            lines = self.path.read_text().splitlines()
        except OSError:
            return []
        out = []
        for line in lines:
            try:
                e = json.loads(line)
            except ValueError:
                continue
            if isinstance(e, dict):
                out.append(e)
        return out
