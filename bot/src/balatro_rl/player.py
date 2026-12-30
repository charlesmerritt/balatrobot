"""Playing a trained policy in the real game, through BalatroBot.

The simulator follows along: jackdaw's `LiveAdapter` takes every request in a shadow run first, sends it
to the game, and compares the two answers field by field. The policy reads the shadow, so it sees exactly
what it saw in training, and any difference between the two engines stops the game and is written down.
"""

from __future__ import annotations

import json
import queue
import threading
import time
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import torch
from jackdaw.bridge.backend import RPCError
from jackdaw.bridge.deviations import CATALOG
from jackdaw.bridge.live import DivergenceError, LiveAdapter, VetoedActionError

from balatro_rl.client import BalatroError, Client
from balatro_rl.env import VecEnv, move_label
from balatro_rl.evaluate import REAL, SIMULATOR, GameRecord
from balatro_rl.model import EntityPolicy
from balatro_rl.templates import Deck, RewardSpec, RulesSpec, Stake, to_plain

# Known differences that this repository's mod no longer has: `skip` here waits for a tag's pack.
FIXED_HERE = frozenset({"BB-SKIP-PACK"})
DEVIATIONS = tuple(d for d in CATALOG if d.id not in FIXED_HERE)


class Backend(Protocol):
    """Anything that answers BalatroBot requests: the game, or jackdaw's `SimBackend`."""

    def handle(self, method: str, params: dict[str, Any] | None) -> Any: ...


class RealGame:
    """BalatroBot over HTTP, as a jackdaw backend."""

    simulator = False  # the shadow gives the game time to finish its events
    # `start` fails while the main menu is being built (HANDOFF.md, gotcha 2)
    START_TRIES = 40

    def __init__(self, client: Client, pause: float = 1.0) -> None:
        self.client, self.pause = client, pause
        self.url = f"http://{client.host}:{client.port}"
        self._answered = 0.0

    def handle(self, method: str, params: dict[str, Any] | None) -> Any:
        if method == "cash_out":
            # `play` can answer before the round's total is set, and an immediate cash_out pays
            # the last round's (BB-CASHOUT-RACE in jackdaw's catalogue)
            time.sleep(max(0.0, self._answered + self.pause - time.monotonic()))
        tries = self.START_TRIES if method == "start" else 1
        while True:
            tries -= 1
            try:
                return self.client.call(method, params)
            except BalatroError as e:
                if not tries:
                    raise RPCError(e.code or 0, e.message, {"name": e.name}) from e
                time.sleep(self.pause)
            finally:
                self._answered = time.monotonic()


@dataclass
class LiveGame:
    """How one game in the real game went."""

    record: GameRecord
    # "won", "lost", "step limit", or why it stopped: "divergence", "stuck", "error"
    outcome: str
    detail: str = ""
    bundle: str | None = None
    # known differences between the engines that came up, by their id in jackdaw's catalogue
    explained: Counter[str] = field(default_factory=Counter)
    # moves the policy wanted and a known difference kept out of the game
    vetoed: Counter[str] = field(default_factory=Counter)

    @property
    def finished(self) -> bool:
        return self.outcome in ("won", "lost", "step limit")

    def to_json(self) -> dict[str, Any]:
        return {
            **self.record.to_json(),
            "outcome": self.outcome,
            "detail": self.detail,
            "bundle": self.bundle,
            "explained": dict(self.explained),
            "vetoed": dict(self.vetoed),
        }


@dataclass(frozen=True)
class Decision:
    """One choice, for whoever is watching."""

    label: str
    probability: float
    choices: int
    is_strategy: bool
    view: dict[str, Any]


class Player:
    """Plays whole runs through a backend with one policy."""

    def __init__(
        self,
        policy: EntityPolicy,
        rules: RulesSpec,
        backend: Backend,
        *,
        device: torch.device | str = "cpu",
        bundles: Path | None = None,
        on_decision: Callable[[Decision], None] | None = None,
    ) -> None:
        self.policy, self.device, self.on_decision = policy.eval(), device, on_decision
        self.max_steps = rules.max_steps
        self.adapter = LiveAdapter(
            backend, bundle_dir=bundles, catalog=DEVIATIONS, label="balatro-rl"
        )
        # Forced steps have requests too, so none are skipped here.
        spec = {**to_plain(rules), "legality": "balatrobot", "skip_forced": False}
        spec["max_steps"] = 1_000_000  # counted here, without the forced steps
        spec |= {
            "decks": ["b_red"],
            "stakes": [1],
            "reward": RewardSpec(win=1.0).engine(),
        }
        self.env = VecEnv(1, json.dumps(spec), threads=1, auto_reset=False)
        self.engine = (
            REAL if getattr(backend, "simulator", None) is False else SIMULATOR
        )

    def _look(self, new_run: bool) -> None:
        """Give the policy the shadow run as it stands now."""
        snapshot = json.dumps(self.adapter.game.to_dict())
        self.env.restore(0, snapshot, same_run=not new_run)
        self.env.observe()

    @torch.inference_mode()
    def _choose(self, banned: set[int]) -> int | None:
        logits = self.policy(self.env.obs.tensors(self.device)).logits[0]
        allowed = torch.from_numpy(self.env.obs.mask[0]).bool()
        if banned:
            allowed[list(banned)] = False
        if not allowed.any():
            return None
        logits = logits.masked_fill(~allowed.to(logits.device), float("-inf"))
        best = int(logits.argmax())
        if self.on_decision is not None:
            view = Decision(
                label=move_label(best),
                probability=float(logits.softmax(-1)[best]),
                choices=int(allowed.sum()),
                is_strategy=bool(self.env.obs.is_strategy[0]),
                view=self.adapter.shadow_view,
            )
            self.on_decision(view)
        return best

    def play(
        self,
        deck: Deck,
        stake: Stake,
        seed: str,
        stop: Callable[[], bool] = lambda: False,
    ) -> LiveGame:
        """One run, to its end or to the first unexplained difference between the engines."""
        a = self.adapter
        steps, outcome, detail, bundle = 0, "", "", None
        try:
            a.start(deck.value, stake.value, seed)
            self._look(new_run=True)
            banned: set[int] = set()
            while not outcome:
                if stop():
                    outcome = "stopped"
                    break
                move = self._choose(banned)
                if move is None:
                    outcome = "stuck"
                    break
                request = self.env.bot_request(0, move)
                if request is not None:
                    try:
                        a.request(request[0], request[1])
                    except VetoedActionError as e:
                        banned.add(move)
                        detail = str(e)
                        continue
                if a.explained["BB-CASHOUT-RACE"]:
                    outcome = "divergence"
                    detail = "cash_out paid the last round's total: this game is worth nothing"
                    break
                banned.clear()
                # a step with one legal move is no decision: in training it isn't even asked
                steps += int(self.env.obs.mask[0].sum() > 1)
                self.env.step(np.array([move]))  # keeps the counters the policy sees
                if a.won:
                    outcome = "won"
                elif a.done:
                    outcome = "lost"
                elif steps >= self.max_steps:
                    outcome = "step limit"
                elif request is not None:
                    self._look(new_run=False)
        except DivergenceError as e:
            # no answer at all says nothing about the engines: the game or the connection is gone
            outcome = "error" if e.kind == "live-error" else "divergence"
            detail = f"{e.kind} at request {e.step}: {e}"
            bundle = None if e.bundle_path is None else str(e.bundle_path)
        except (RPCError, ConnectionError, RuntimeError, ValueError) as e:
            outcome, detail = "error", f"{type(e).__name__}: {e}"
        if outcome in ("won", "lost", "step limit"):
            detail = ""
        started = a.started
        record = GameRecord(
            seed=seed,
            deck=deck.value,
            stake=stake.value,
            engine=self.engine,
            won=outcome == "won",
            ante=int(a.game.ante) if started else 0,
            blinds=int(self.env.obs.passed[0]) if started else 0,
            decisions=steps,
            reason="" if outcome in ("won", "lost") else outcome,
        )
        explained, vetoed = Counter(a.explained), Counter(a.vetoed)
        return LiveGame(record, outcome, detail, bundle, explained, vetoed)


class Seat(Protocol):
    """One game instance and the policy playing on it."""

    def play(self, seed: str) -> LiveGame: ...

    def restart(self) -> None: ...


def play_all(
    seeds: Sequence[str],
    seats: Sequence[Seat],
    on_game: Callable[[LiveGame, int], None] = lambda game, done: None,
    *,
    tries: int = 3,
) -> tuple[list[LiveGame], list[str]]:
    """One game on each seed, in the order of `seeds`, and what went wrong on the way.

    A game whose connection broke says nothing about the policy: its instance is restarted and the seed
    is played again. A game that breaks at every try counts as it is, not won: a request that the API
    never answers can be the policy's own choice. RuntimeError if a game can't even be started."""
    todo: queue.SimpleQueue[tuple[int, int]] = queue.SimpleQueue()
    for i in range(len(seeds)):
        todo.put((i, tries))
    games: dict[int, LiveGame] = {}
    broken: list[str] = []
    given_up = threading.Event()
    lock = threading.Lock()

    def work(seat: Seat) -> None:
        while len(games) < len(seeds) and not given_up.is_set():
            try:
                i, left = todo.get(timeout=0.2)
            except queue.Empty:
                continue  # another seat's game may still come back
            try:
                game = seat.play(seeds[i])
                problem = game.detail if game.outcome == "error" else None
            except Exception as e:  # noqa: BLE001 - the seed must go back, whatever it was
                game, problem = None, f"{type(e).__name__}: {e}"
            if game is None or problem is not None:
                with lock:
                    broken.append(f"{seeds[i]}: {problem}")
                    if left == 1 and game is not None and game.record.decisions:
                        games[i] = game
                        on_game(game, len(games))
                    elif left == 1:
                        given_up.set()
                if left > 1:
                    todo.put((i, left - 1))
                if given_up.is_set():  # no instance may start once the caller has left
                    return
                try:
                    seat.restart()
                except Exception as e:  # noqa: BLE001 - this seat is out; the others play on
                    with lock:
                        broken.append(f"an instance did not come back: {e}")
                    return
                continue
            with lock:
                games[i] = game
                on_game(game, len(games))

    threads = [threading.Thread(target=work, args=(s,), daemon=True) for s in seats]
    for t in threads:
        t.start()
    try:
        for t in threads:
            t.join()
    finally:
        given_up.set()
    if len(games) < len(seeds):
        why = "; ".join(broken[-3:]) or "a worker crashed"
        raise RuntimeError(
            f"only {len(games)} of {len(seeds)} games were played ({why})"
        )
    return [games[i] for i in range(len(seeds))], broken
