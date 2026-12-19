"""Example games launched from the dashboard's "Watch a game" button.

One at a time: `scripts/watch.py --run <run>` plays a greedy game with the run's newest weights in a visible
window on this machine and logs every decision to runs/watch/<session>/plays.jsonl, which `status()` tails
for the page. Training instances stay headless; this game is separate from training and never feeds it.
"""

from __future__ import annotations

import atexit
import os
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path

from balatro_rl.seed_queue import parse_seeds

from .data import JsonlTail, _read_json, _tail_lines

DELAY_S = 0.75  # pause before each decision: slow enough to follow the shop
LINGER_S = 45.0  # the result screen stays up this long, then the window closes
SHOW_PLAYS = 40
INSTANCE = "watch_dash"

Launcher = Callable[[str, Path, str | None], subprocess.Popen]


def _slim_result(r: dict | None) -> dict | None:
    if not r:
        return None
    death = r.get("death") or {}
    return {
        "won": r.get("won"),
        "ante": r.get("ante"),
        "reason": r.get("reason"),
        "blind": death.get("blind"),
        "seconds": r.get("seconds"),
        "ended": r.get("ended"),
    }


class Spectator:
    def __init__(self, runs_root: Path, launch: Launcher | None = None):
        self.root = Path(runs_root)
        self.launch = launch or self._launch
        self.lock = threading.Lock()
        self.proc: subprocess.Popen | None = None
        self.session: Path | None = None
        self.run: str | None = None
        self.started: float | None = None
        self.stopping = False
        self.count = 0
        self.seed: str | None = None
        self.plays: JsonlTail | None = None
        atexit.register(
            self.stop
        )  # the trainer (or dashboard.py) exiting closes the game window too

    def _launch(self, run: str, out: Path, seed: str | None) -> subprocess.Popen:
        bot = self.root.parent
        out.mkdir(parents=True, exist_ok=True)
        cmd = [
            sys.executable,
            str(bot / "scripts/watch.py"),
            "--run",
            run,
            "--out",
            str(out),
            "--delay",
            str(DELAY_S),
            "--linger",
            str(LINGER_S),
            "--instance",
            INSTANCE,
        ]
        if seed:
            cmd += ["--seed", seed]
        with open(out / "watch.log", "w") as log:
            return subprocess.Popen(
                cmd,
                cwd=bot,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )

    def _alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def start(self, run: str, seed: str | None = None) -> dict:
        """Launch an example game for `run`, on `seed` if given (ValueError: no published policy or a bad seed;
        RuntimeError: one is playing)."""
        if seed:
            seed = parse_seeds([seed])[0]
        if not (self.root / "rl" / run / "latest.json").exists():
            raise ValueError(f"{run} has no published policy yet")
        with self.lock:
            if (
                self._alive()
                and not self.stopping
                and self.session is not None
                and not (self.session / "result.json").exists()
            ):
                raise RuntimeError("an example game is already running")
            self._end(wait=10.0)  # a game lingering on its result screen
            self.count += 1
            out = (
                self.root
                / "watch"
                / f"dash_{time.strftime('%Y%m%d_%H%M%S')}_{os.getpid()}_{self.count}"
            )
            self.proc = self.launch(run, out, seed)
            self.seed = seed
            self.session, self.run, self.started, self.stopping = (
                out,
                run,
                time.time(),
                False,
            )
            self.plays = JsonlTail(out / "plays.jsonl")
        return self.status()

    def stop(self) -> dict:
        with self.lock:
            self._end()
        return self.status()

    def _end(self, wait: float = 0.0) -> None:
        proc = self.proc
        if proc is None or not self._alive():
            return
        self.stopping = True
        proc.terminate()  # watch.py: SIGTERM stops the bot and closes the game
        if wait:
            try:
                proc.wait(timeout=wait)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()

    def status(self) -> dict:
        with self.lock:
            if self.proc is None or self.session is None or self.plays is None:
                return {"state": "idle"}
            out = self.session
            plays = self.plays.read()
            sess = _read_json(out / "session.json") or {}
            result = _slim_result(_read_json(out / "result.json"))
            alive = self._alive()
            if result:
                state = "finished"
            elif alive:
                state = (
                    "stopping" if self.stopping else "playing" if sess else "starting"
                )
            else:
                state = "stopped" if self.stopping else "failed"
            st = {
                "state": state,
                "alive": alive,
                "run": self.run,
                "session": out.name,
                "started": self.started,
                "version": sess.get("version"),
                "deck": sess.get("deck"),
                "stake": sess.get("stake"),
                "decisions": len(plays),
                "plays": plays[-SHOW_PLAYS:],
                "result": result,
                "delay": DELAY_S,
                "linger": LINGER_S,
                "seed": self.seed,
            }
            if state == "failed":
                st["log"] = _tail_lines(out / "watch.log", 8)
            return st
