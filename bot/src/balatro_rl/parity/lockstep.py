"""Whole games in the real game and the simulator at once, compared after every request.

Every difference is either known (jackdaw's catalogue names it), or new. A new one is a bug: in this
repository's mod, in the simulator, or in the game's mods. It stops that game and leaves a file with
everything needed to reproduce it (`jackdaw lockstep replay <file>`).
"""

from __future__ import annotations

import queue
import random
import threading
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from jackdaw.bridge.live import LiveAdapter
from jackdaw.bridge.lockstep import GameResult, Job, RandomPolicy, Summary, play_game

from balatro_rl.live import DEVIATIONS, Backend


def run(
    backends: Sequence[Backend],
    jobs: Sequence[Job],
    bundles: Path,
    *,
    max_steps: int = 1000,
    on_result: Callable[[GameResult], None] = lambda _: None,
) -> Summary:
    """Play every job with random moves, one game at a time on each backend.

    Random moves reach corners a good player avoids, which is what finds differences."""
    todo: queue.SimpleQueue[Job] = queue.SimpleQueue()
    for job in jobs:
        todo.put(job)
    summary, lock = Summary(), threading.Lock()

    def worker(k: int, backend: Backend) -> None:
        adapter = LiveAdapter(
            backend, bundle_dir=bundles, catalog=DEVIATIONS, label=f"parity{k}"
        )
        while True:
            try:
                job = todo.get_nowait()
            except queue.Empty:
                return
            rng = random.Random(f"{job.seed}/{job.deck}/{job.stake}")
            result = play_game(
                adapter, RandomPolicy(hand_skill=0.7), job, max_steps=max_steps, rng=rng
            )
            stopped = result.divergence or {}
            if stopped.get("kind") == "live-error":
                # no answer is no difference
                result.outcome, result.error = "error", stopped["message"]
                result.divergence = None
            with lock:
                summary.add(result)
                on_result(result)
            if result.outcome == "error":
                return  # the instance is gone; the others go on with the queue

    threads = [
        threading.Thread(target=worker, args=(k, b), daemon=True)
        for k, b in enumerate(backends)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return summary


def findings(summary: Summary) -> list[dict[str, Any]]:
    """New differences, grouped by what went wrong, most frequent first."""
    groups: dict[str, dict[str, Any]] = {}
    for r in summary.unclassified:
        d = r.divergence or {}
        message = str(d.get("message", "")).splitlines()[0]
        g = groups.setdefault(
            message, {"what": message, "games": 0, "bundle": d.get("bundle")}
        )
        g["games"] += 1
    return sorted(groups.values(), key=lambda g: -g["games"])
