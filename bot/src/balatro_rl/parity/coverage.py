"""Moves the game allows and BalatroBot's API can't make, counted over games in jackdaw.

A bot can only be as good as the moves it can send. This plays many runs in jackdaw, looks at every
decision for moves that vanilla allows and the API refuses or has no request for, and ranks them by how
many decisions they were missing from.
"""

from __future__ import annotations

import random
import re
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

from jackdaw.bridge.lockstep import RandomPolicy
from jackdaw.core import Game, IllegalActionError, Legality
from jackdaw.engine.actions import SkipPack

from balatro_rl.engines import legal_actions, refusal, skip_without_hand
from balatro_rl.seeds import random_seed
from balatro_rl.templates import Deck, Stake


@dataclass(frozen=True)
class Gap:
    """One kind of move the API can't make, and why."""

    move: str
    phase: str
    reason: str


@dataclass
class Coverage:
    games: int = 0
    decisions: int = 0
    antes: Counter[int] = field(default_factory=Counter)
    # decisions in which at least one move of this kind was out of reach
    gaps: Counter[Gap] = field(default_factory=Counter)
    # an example of each, to look at
    examples: dict[Gap, dict[str, Any]] = field(default_factory=dict)

    def ranked(self) -> list[tuple[Gap, int, float]]:
        n = max(1, self.decisions)
        return [(g, k, k / n) for g, k in self.gaps.most_common()]

    def to_json(self) -> dict[str, Any]:
        return {
            "games": self.games,
            "decisions": self.decisions,
            "deepest_ante": max(self.antes, default=0),
            "gaps": [
                {
                    "move": g.move,
                    "phase": g.phase,
                    "reason": g.reason,
                    "decisions": k,
                    "share": round(share, 5),
                    "example": self.examples[g],
                }
                for g, k, share in self.ranked()
            ],
        }


def _kind(action: Any) -> str:
    name = type(action).__name__
    area = getattr(action, "area", None)
    return f"{name}:{area}" if isinstance(area, str) else name


def missing(game: Game) -> dict[Gap, dict[str, Any]]:
    """The moves the game allows here that the API can't make, with an example of each kind."""
    out: dict[Gap, dict[str, Any]] = {}
    known = set(game.legal_actions(Legality.BALATROBOT))
    for action in game.legal_actions(Legality.VANILLA):
        why = None if action in known else refusal(game, action)
        if why is None:
            continue
        # one reason, whatever the card or number in it
        why = re.sub(r"'[^']*'", "...", re.sub(r"-?\d+", "N", why))
        gap = Gap(_kind(action), game.phase.name, why)
        out.setdefault(gap, {"action": repr(action)})
    return out


def probe(
    setups: Iterable[tuple[Deck, Stake]],
    games: int,
    *,
    max_steps: int = 400,
    seed: int = 0,
) -> Coverage:
    """Play `games` semi-random runs (half of the hands are the best found) and count."""
    rng = random.Random(seed)
    driver = RandomPolicy(hand_skill=0.9)
    cov = Coverage()
    combos = list(setups)
    for i in range(games):
        deck, stake = combos[i % len(combos)]
        game = Game.new(deck.key, stake.level, random_seed(), None)
        cov.games += 1
        for _ in range(max_steps):
            if game.phase.name == "GAME_OVER":
                break
            cov.decisions += 1
            for gap, example in missing(game).items():
                cov.gaps[gap] += 1
                cov.examples.setdefault(gap, example)
            legal = legal_actions(game)
            if not legal:
                break
            try:
                action = driver.choose(game, legal, rng)
                if not (action == SkipPack() and skip_without_hand(game)):
                    game.step(action)
            except IllegalActionError:
                continue  # a random selection the rules refuse
        cov.antes[int(game.ante)] += 1
    return cov
