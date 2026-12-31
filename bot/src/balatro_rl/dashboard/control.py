"""The dashboard's control panel: start and stop training, log procedure changes.

One trainer at a time (they would share the GPU and the cores). The trainer is started detached
(`scripts/train.py --name N --resume`, appending to its train.log), so it outlives the dashboard. The
settings are the run's own, saved in its config.json.
"""

from __future__ import annotations

import json
import os
import re
import signal
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path

from .data import RunStore, _read_json

LIVE = ("running", "stalled", "stopping")
NOTE_KINDS = (
    "procedure",
    "curriculum",
    "reward",
    "model",
    "code",
    "hyperparameters",
    "evaluation",
    "other",
)
Launcher = Callable[[list[str], Path, Path], subprocess.Popen]


def resume_args(name: str) -> list[str]:
    """scripts/train.py arguments that go on with a run and its saved settings."""
    return ["--name", name, "--resume"]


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


def _born(pid: int) -> float | None:
    """When a process started, in seconds since 1970; None where /proc doesn't say."""
    try:
        after_name = Path(f"/proc/{pid}/stat").read_text().rpartition(")")[2].split()
        boot = re.search(r"^btime (\d+)", Path("/proc/stat").read_text(), re.M)
        assert boot is not None
        return int(boot[1]) + int(after_name[19]) / os.sysconf("SC_CLK_TCK")
    except (OSError, AssertionError, IndexError, ValueError):
        return None


class Control:
    def __init__(
        self,
        store: RunStore,
        launch: Launcher | None = None,
        kill: Callable[[int, int], None] | None = None,
        cmdline: Callable[[int], list[str]] | None = None,
        born: Callable[[int], float | None] | None = None,
    ):
        self.store = store
        self.bot = store.root.parent
        self.launch = launch or _launch
        self.kill = kill or os.kill
        self.cmdline = cmdline or _cmdline
        self.born = born or _born
        self.launched: dict[str, tuple[subprocess.Popen, float]] = {}

    def _dir(self, name: str) -> Path:
        if name not in self.store.names():
            raise KeyError(name)
        return self.store.root / "rl" / name

    def _live(self, name: str) -> bool:
        return self.store.status(name).get("state") in LIVE

    def launching(self, name: str) -> bool:
        """Started from here and not reporting yet (loading the checkpoint)."""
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

    def start(self, name: str) -> dict:
        rd = self._dir(name)
        busy = self.busy()
        if busy:
            raise RuntimeError(f"{busy[0]} is already training (one trainer at a time)")
        if not (rd / "ckpt.pt").exists():
            raise ValueError(
                f"{name} has no checkpoint to resume; start a new run with scripts/train.py"
            )
        if "experiment" not in (_read_json(rd / "config.json") or {}):
            raise ValueError(
                f"{name} was trained by the old trainer and can't be resumed"
            )
        cmd = [
            sys.executable,
            str(self.bot / "scripts/train.py"),
            *resume_args(name),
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
        # the number may have gone to another process since: one younger than the last sign of life
        born = self.born(pid)
        recycled = born is not None and born > st.get("updated", born) + 1
        if recycled or not any(Path(a).name == "train.py" for a in args):
            raise RuntimeError(f"PID {pid} is not {name}'s trainer")
        self.kill(pid, signal.SIGTERM)  # finishes the update and saves
        return {"stopping": name, "pid": pid}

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
