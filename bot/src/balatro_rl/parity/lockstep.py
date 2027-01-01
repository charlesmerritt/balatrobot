"""Whole games in Balatro and jackdaw at once, compared after every request.

Every difference is either known (jackdaw's catalogue names it), or new. A new one is a bug: in this
repository's mod, in jackdaw, or in the game's other mods. It stops that game and leaves a file with
everything needed to reproduce it (`scripts/parity.py replay <file>`).
"""

from __future__ import annotations

import queue
import random
import threading
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from jackdaw.bridge.lockstep import (
    GameResult,
    Job,
    RandomPolicy,
    SmartPolicy,
    Summary,
    play_game,
)
from jackdaw.core import Game

from balatro_rl.engines import Backend, Lockstep, kind_of, request_for
from balatro_rl.parity.cases import CASES, Case, CaseResult
from balatro_rl.parity.cases import play as play_case


class Explorer:
    """Picks the moves of a parity game: deep enough to meet late blinds, and otherwise whatever has
    been compared least so far. It has nothing to do with the trained policy.

    Moves are jackdaw's `SmartPolicy`'s, except that a kind (request and phase) compared fewer than `enough`
    times is tried half of the time it is on offer (a tenth, while playing a round)."""

    name = "explorer"

    def __init__(
        self, seen: Counter[tuple[str, str]], explore: float = 0.5, enough: int = 10
    ) -> None:
        self.seen, self.explore, self.enough = seen, explore, enough
        self._smart, self._random = SmartPolicy(explore=0.05), RandomPolicy(1.0)

    def choose(
        self,
        game: Game,
        legal: Sequence[Any],
        rng: random.Random,
        view: dict | None = None,
    ) -> Any:
        view = view if view is not None else game.bot_view()
        phase = game.phase.name
        in_round = phase == "SELECTING_HAND"
        if rng.random() >= self.explore / (5 if in_round else 1):
            return self._smart.choose(game, legal, rng, view)
        kinds: dict[tuple[str, str], list[Any]] = {}
        for a in legal:
            request = request_for(game, a)
            if request is not None:
                kinds.setdefault((kind_of(*request), phase), []).append(a)
        rarest = min(kinds, key=lambda k: (self.seen[k], rng.random()), default=None)
        if rarest is None or self.seen[rarest] >= self.enough:
            return self._smart.choose(game, legal, rng, view)
        return self._random.concretize(game, rng.choice(kinds[rarest]), rng, view)


@dataclass
class Report:
    """What a parity session found."""

    summary: Summary = field(default_factory=Summary)
    cases: list[CaseResult] = field(default_factory=list)
    # requests both engines agreed on, by kind and phase
    agreed: Counter[tuple[str, str]] = field(default_factory=Counter)
    # requests that Balatro never answered, with what reproduces the state before them
    unanswered: list[dict[str, Any]] = field(default_factory=list)
    # cases and games that say nothing about parity, and why
    unplayed: list[str] = field(default_factory=list)

    def new_differences(self) -> list[dict[str, Any]]:
        """New differences, grouped by what went wrong, most frequent first."""
        found = [
            (str((r.divergence or {}).get("message", "")), r.divergence or {})
            for r in self.summary.unclassified
        ]
        found += [
            (f"[{c.case.name}] {c.detail}", c.to_json())
            for c in self.cases
            if c.outcome == "divergence"
        ]
        groups: dict[str, dict[str, Any]] = {}
        for message, d in found:
            what = (message.splitlines() or ["?"])[0]
            g = groups.setdefault(
                what, {"what": what, "games": 0, "bundle": d.get("bundle")}
            )
            g["games"] += 1
        return sorted(groups.values(), key=lambda g: -g["games"])

    def early(self) -> Counter[str]:
        """Requests answered before the game had settled. Harmless here, where the answer is read again
        until both engines agree, but any other client would have gone on with the wrong state."""
        out: Counter[str] = Counter()
        for r in (*self.summary.results, *self.cases):
            out += r.early if isinstance(r, CaseResult) else r.rechecked
        return out

    @property
    def clean(self) -> bool:
        return not (self.new_differences() or self.unanswered or self.unplayed)

    def to_json(self) -> dict[str, Any]:
        return {
            **self.summary.totals(),
            "cases": [c.to_json() for c in self.cases],
            "agreed": {f"{k} in {p}": n for (k, p), n in self.agreed.most_common()},
            "new": self.new_differences(),
            "unanswered": self.unanswered,
            "early": dict(self.early()),
            "unplayed": self.unplayed,
        }


def _name(item: Case | Job) -> str:
    if isinstance(item, Case):
        return f"case {item.name!r}"
    return f"game {item.seed} {item.deck}/{item.stake}"


def run(
    backends: Sequence[Backend],
    jobs: Sequence[Job],
    bundles: Path,
    *,
    cases: Sequence[Case] = CASES,
    max_steps: int = 1000,
    on_result: Callable[[GameResult | CaseResult], None] = lambda _: None,
    restart: Callable[[int], None] | None = None,
) -> Report:
    """Play the scripted cases, then every job, one game at a time on each backend.

    `restart(k)` brings back the instance behind backend k after it broke down or stopped answering;
    without it, that backend is out."""
    todo: queue.SimpleQueue[Case | Job] = queue.SimpleQueue()
    for item in (*cases, *jobs):
        todo.put(item)
    report, lock = Report(), threading.Lock()

    def one_case(case: Case, backend: Backend) -> bool:
        result = play_case(case, backend, bundles, report.agreed)
        with lock:
            report.cases.append(result)
            on_result(result)
            if result.outcome == "unanswered":
                found = {"what": result.detail, "in": _name(case)}
                report.unanswered.append({**found, "bundle": result.bundle})
            elif result.outcome not in ("agreed", "divergence"):
                why = f"{_name(case)}: {result.outcome}, {result.detail}"
                report.unplayed.append(why)
        return result.outcome not in ("unanswered", "error")

    def one_game(job: Job, game: Lockstep) -> bool:
        rng = random.Random(f"{job.seed}/{job.deck}/{job.stake}")
        policy = Explorer(report.agreed)
        result = play_game(game, policy, job, max_steps=max_steps, rng=rng)
        stopped = result.divergence or {}
        with lock:
            if stopped.get("kind") == "live-error":
                # no answer is no difference between the engines, but it is a finding
                found = {"what": stopped["message"], "in": _name(job)}
                report.unanswered.append({**found, "bundle": stopped.get("bundle")})
                result.outcome, result.error = "error", stopped["message"]
                result.divergence = None
            elif result.outcome not in ("won", "lost", "divergence"):
                # "error", "stuck", "max-steps", "not-ported", or a known difference jackdaw couldn't
                # take over: the game wasn't played to its end
                why = result.error or stopped.get("message", "")
                report.unplayed.append(f"{_name(job)}: {result.outcome}, {why}")
            report.summary.add(result)
            on_result(result)
        return result.outcome != "error"

    def worker(k: int, backend: Backend) -> None:
        while True:
            try:
                item = todo.get_nowait()
            except queue.Empty:
                return
            try:
                if isinstance(item, Case):
                    alive = one_case(item, backend)
                else:
                    game = Lockstep(backend, bundle_dir=bundles, label=f"parity{k}")
                    game.agreed = report.agreed
                    alive = one_game(item, game)
            except BaseException as e:  # noqa: BLE001 - jackdaw's Rust panics are no Exception
                alive = False
                with lock:
                    report.unplayed.append(f"{_name(item)}: {type(e).__name__}: {e}")
            if alive:
                continue
            if restart is None:
                return
            try:
                restart(k)
            except Exception as e:  # noqa: BLE001 - this one is out; the others play on
                with lock:
                    report.unplayed.append(f"instance {k} did not come back: {e}")
                return

    threads = [
        threading.Thread(target=worker, args=(k, b), daemon=True)
        for k, b in enumerate(backends)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    while not todo.empty():
        report.unplayed.append(f"{_name(todo.get_nowait())}: never tried")
    return report
