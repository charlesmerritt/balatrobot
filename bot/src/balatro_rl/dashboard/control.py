"""The dashboard's control panel: start / stop / scale training, queue seeds, log procedure changes.

One trainer at a time (every trainer's actor k uses ports 20000 + 125 k). The trainer is started detached
(`scripts/train.py --name N --resume` plus the run's saved settings, appending to its train.log), so it
outlives the dashboard; the dashboard talks to a running trainer only through files it polls every ~5 s
(see scripts/train.py): control.json (actor count) and the seed queue (balatro_rl.seed_queue).
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path

from balatro_rl.seed_queue import SeedQueue

from .data import RunStore, _read_json

LIVE = ("running", "stalled", "stopping")
MAX_INSTANCES = 16
NOTE_KINDS = (
    "procedure",
    "curriculum",
    "reward",
    "features",
    "code",
    "hyperparameters",
    "evaluation",
    "other",
)
Launcher = Callable[[list[str], Path, Path], subprocess.Popen]
# config.json keys a resume does not pass on: run identity, display options, and what --resume itself
# restores from config.json (deck / stake / phases / shop config)
_NOT_PASSED = (
    "name",
    "resume",
    "instances",
    "dashboard",
    "dashboard_host",
    "watch",
    "watch_speed",
    "deck",
    "stake",
    "phases",
    "expert_cfg",
    "shop_cfg",
)


def resume_args(name: str, saved: dict, instances: int | None = None) -> list[str]:
    """scripts/train.py arguments that resume `name` with its saved settings (config.json).

    A bare `--resume` takes every setting but deck / stake / phases / shop config from the command line, so
    the saved values are passed explicitly; `instances` replaces the saved actor count.
    """
    args = ["--name", name, "--resume"]
    for k, v in saved.items():
        if k in _NOT_PASSED or v is None or v is False or isinstance(v, (dict, list)):
            continue
        flag = "--" + k.replace("_", "-")
        args.append(flag if v is True else f"{flag}={v}")
    n = instances if instances is not None else saved.get("instances")
    if n is not None:
        args.append(f"--instances={int(n)}")
    return args


def _launch(cmd: list[str], cwd: Path, log: Path) -> subprocess.Popen:
    with open(log, "a") as fh:
        return subprocess.Popen(
            cmd,
            cwd=cwd,
            stdin=subprocess.DEVNULL,
            stdout=fh,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )


def _cmdline(pid: int) -> list[str]:
    try:
        return (
            Path(f"/proc/{pid}/cmdline")
            .read_bytes()
            .decode(errors="replace")
            .split("\0")
        )
    except OSError:
        return []


class Control:
    def __init__(
        self,
        store: RunStore,
        launch: Launcher | None = None,
        kill: Callable[[int, int], None] | None = None,
        cmdline: Callable[[int], list[str]] | None = None,
    ):
        self.store = store
        self.bot = store.root.parent
        self.launch = launch or _launch
        self.kill = kill or os.kill
        self.cmdline = cmdline or _cmdline
        self.launched: dict[str, tuple[subprocess.Popen, float]] = {}

    def _dir(self, name: str) -> Path:
        if name not in self.store.names():
            raise KeyError(name)
        return self.store.root / "rl" / name

    def _live(self, name: str) -> bool:
        return self.store.status(name).get("state") in LIVE

    def launching(self, name: str) -> bool:
        """Started from here and not reporting yet (loading the checkpoint, starting actors)."""
        p = self.launched.get(name)
        return bool(
            p
            and p[0].poll() is None
            and not self._live(name)
            and time.time() - p[1] < 300
        )

    def busy(self) -> list[str]:
        return [n for n in self.store.names() if self._live(n) or self.launching(n)]

    # -- trainer ---------------------------------------------------------------------------------------

    def start(self, name: str, instances: int | None = None) -> dict:
        rd = self._dir(name)
        busy = self.busy()
        if busy:
            raise RuntimeError(
                f"{busy[0]} is already training (one trainer at a time: actors share ports)"
            )
        if not (rd / "ckpt.pt").exists():
            raise ValueError(
                f"{name} has no checkpoint to resume; start a new run with scripts/train.py --init ..."
            )
        if instances is not None and not 1 <= int(instances) <= MAX_INSTANCES:
            raise ValueError(f"instances must be 1..{MAX_INSTANCES}")
        saved = _read_json(rd / "config.json") or {}
        cmd = [
            sys.executable,
            str(self.bot / "scripts/train.py"),
            *resume_args(name, saved, instances),
        ]
        self.launched[name] = (
            self.launch(cmd, self.bot, rd / "train.log"),
            time.time(),
        )
        return {"started": name, "cmd": " ".join(cmd[1:])}

    def stop(self, name: str) -> dict:
        self._dir(name)
        st = self.store.status(name)
        pid = st.get("pid")
        if st.get("state") not in LIVE or not isinstance(pid, int):
            raise RuntimeError(f"{name} is not training")
        args = self.cmdline(pid)
        if not any(a.endswith("train.py") for a in args) or name not in args:
            raise RuntimeError(f"PID {pid} is not {name}'s trainer")
        self.kill(
            pid, signal.SIGTERM
        )  # checkpoint, finish, stop the game instances (~2 min)
        return {"stopping": name, "pid": pid}

    def scale(self, name: str, instances: int) -> dict:
        rd = self._dir(name)
        if not self._live(name):
            raise RuntimeError(f"{name} is not training")
        n = int(instances)
        if not 1 <= n <= MAX_INSTANCES:
            raise ValueError(f"instances must be 1..{MAX_INSTANCES}")
        c = _read_json(rd / "control.json") or {}
        c = {
            "instances": n,
            "rev": int(c.get("rev") or 0) + 1,
            "ts": round(time.time(), 1),
        }
        tmp = rd / "control.json.tmp"
        tmp.write_text(json.dumps(c))
        tmp.replace(rd / "control.json")
        return c

    # -- seeds -------------------------------------------------------------------------------------------

    def request_seeds(self, name: str, seeds, mode: str = "probe", n: int = 1) -> dict:
        """Queue `n` games on each seed; a running trainer starts them within ~5 s, else the next one does."""
        req = SeedQueue(self._dir(name)).add(seeds, mode, n)
        return {
            **req,
            "games": sum(s["n"] for s in req["seeds"]),
            "live": self._live(name),
        }

    def clear_seeds(self, name: str) -> dict:
        """Drop the queued games not started yet (games in progress finish)."""
        return {"cleared": SeedQueue(self._dir(name)).clear()}

    # -- change log ----------------------------------------------------------------------------------------

    def add_note(
        self,
        title: str,
        detail: str = "",
        kind: str = "procedure",
        run: str | None = None,
    ) -> dict:
        title, detail = str(title or "").strip(), str(detail or "").strip()
        if not title:
            raise ValueError("a change needs a title")
        if len(title) > 160 or len(detail) > 2000:
            raise ValueError("title at most 160 characters, detail at most 2,000")
        if kind not in NOTE_KINDS:
            raise ValueError(f"kind is one of {', '.join(NOTE_KINDS)}")
        if run is not None:
            self._dir(run)
        note = {
            "ts": round(time.time(), 1),
            "kind": kind,
            "title": title,
            "detail": detail,
            "run": run,
        }
        with open(self.store.root / "changelog.jsonl", "a") as fh:
            fh.write(json.dumps(note) + "\n")
        return note
