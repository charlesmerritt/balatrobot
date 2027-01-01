"""A training run's files, in the layout the dashboard reads (`dashboard/data.py`):

runs/rl/<name>/config.json      the experiment
runs/rl/<name>/metrics.jsonl    one line per update
runs/rl/<name>/eval.jsonl       one line per evaluation
runs/rl/<name>/events.jsonl     start / resume / stage / stop
runs/rl/<name>/status.json      heartbeat
runs/rl/<name>/ckpt.pt          to resume; ckpt_v<k>.pt and best.pt to play
runs/eval/rl_<name>_eval.jsonl  one line per evaluation game
"""

from __future__ import annotations

import json
import os
import subprocess
import time
from collections.abc import Sequence
from pathlib import Path
from typing import IO, Any

from balatro_rl.config import Experiment
from balatro_rl.evaluate import GameRecord, summary
from balatro_rl.process import hold, process_born
from balatro_rl.templates import ConfigError, Engine

BLINDS = ("Small Blind", "Big Blind", "Boss Blind")


def _append(path: Path, line: dict) -> None:
    with open(path, "a") as f:
        f.write(json.dumps(line) + "\n")


def code_version(root: Path) -> dict[str, Any] | None:
    """The commit a run trains with, and the files changed on top of it."""

    def git(*args: str) -> str:
        return subprocess.run(
            ["git", *args], cwd=root, capture_output=True, text=True, timeout=10
        ).stdout.strip()

    try:
        commit = git("rev-parse", "--short", "HEAD")
        changed = git("status", "--porcelain", "--", ".").splitlines()
    except (OSError, subprocess.TimeoutExpired):
        return None
    if not commit:
        return None
    dirty = [line[3:] for line in changed]
    return {
        "commit": commit,
        "dirty": dirty,
        "subject": git("log", "-1", "--format=%s"),
    }


def study_of(run: Path) -> str | None:
    """The mark of the study that began a run, if one did."""
    try:
        return json.loads((run / "config.json").read_text()).get("study")
    except (OSError, ValueError):
        return None


def hold_run(runs: Path, name: str) -> IO:
    """Be the only trainer of a run until the file is closed. It lies beside the run's directory, which a
    study may replace."""
    lock = hold(runs / "rl" / f".{name}.lock")
    if lock is None:
        raise ConfigError(f"{runs / 'rl' / name} is training already")
    return lock


def _last_time(path: Path) -> float:
    """When the last record of a file was written; 0 if there is none that says."""
    try:
        with open(path, "rb") as f:
            f.seek(max(0, path.stat().st_size - 1_000_000))
            lines = f.read().splitlines()
    except OSError:
        return 0.0
    for line in reversed(lines):
        try:
            return float(json.loads(line)["ts"])
        except (ValueError, KeyError, TypeError):
            continue
    return 0.0


class RunLog:
    def __init__(self, runs: Path, exp: Experiment, study: str | None = None) -> None:
        self.name = exp.name
        self.dir = runs / "rl" / exp.name
        self.games = runs / "eval" / f"rl_{exp.name}_eval.jsonl"
        self.study = study
        self.started, self.born = time.time(), process_born(os.getpid())
        self._last: float | None = None

    def _now(self) -> float:
        """The time, to a thousandth and later than every one before: what comes after an event in the
        files then also does by its time, whatever the clock did while the run stood still."""
        if self._last is None:
            names = ("events.jsonl", "metrics.jsonl", "eval.jsonl")
            files = [self.games, *(self.dir / n for n in names)]
            self._last = max(map(_last_time, files))
        self._last = max(round(time.time(), 3), round(self._last + 0.001, 3))
        return self._last

    def create(self, exp: Experiment) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        self.games.parent.mkdir(parents=True, exist_ok=True)
        last = exp.stages[-1].setup
        config = {
            "name": exp.name,
            # the study that began this run, if one did (`studies.py`)
            "study": self.study,
            "deck": "+".join(last.decks) if len(last.decks) < 4 else "MANY",
            "stake": "+".join(last.stakes) if len(last.stakes) < 4 else "MANY",
            "engine": Engine.JACKDAW,
            # ADR 0001: the policy never sees a seed, and no training game is a replay
            "formulation": "unseeded",
            "fingerprint": exp.fingerprint(),
            "experiment": exp.to_plain(),
        }
        (self.dir / "config.json").write_text(json.dumps(config, indent=1))

    def event(self, kind: str, **fields: Any) -> None:
        line = {"ts": self._now(), "kind": kind, **fields}
        _append(self.dir / "events.jsonl", line)

    def metrics(self, line: dict[str, Any]) -> None:
        now = self._now()
        stamp = {
            "ts": now,
            "time": time.strftime("%H:%M:%S"),
            "hours": round((now - self.started) / 3600, 3),
        }
        _append(self.dir / "metrics.jsonl", {**stamp, **line})

    def evaluation(self, records: Sequence[GameRecord], version: int) -> dict[str, Any]:
        now = self._now()
        with open(self.games, "a") as f:
            for i, r in enumerate(records):
                line = {**r.to_json(), "game_id": f"v{version}-{i}", "seeds": "dev"}
                if not r.won:
                    line["death"] = {"blind": BLINDS[r.blinds % 3]}
                f.write(json.dumps({**line, "version": version, "ts": now}) + "\n")
        s = summary(records)
        s |= {"ci95": s["wilson95"], "versions": [version, version]}
        _append(self.dir / "eval.jsonl", {"ts": now, "name": self.name, **s})
        return s

    def status(self, state: str, **fields: Any) -> None:
        """The heartbeat. Best effort: a full disk must not end a training run here."""
        tmp = self.dir / "status.json.tmp"
        line = {
            "state": state,
            "pid": os.getpid(),
            "born": self.born,
            "started": self.started,
            "updated": time.time(),
            **fields,
        }
        try:
            tmp.write_text(json.dumps(line))
            tmp.replace(self.dir / "status.json")
        except OSError:
            pass
