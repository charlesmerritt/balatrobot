"""Short scripted runs, one for each request that random games seldom make.

A case is a list of requests on a fixed seed. On jackdaw they only show that the script is right; played in
Balatro, they check each request this repository added to BalatroBot, and each bug it fixed there.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from jackdaw.bridge.backend import RPCError
from jackdaw.bridge.live import DivergenceError
from jackdaw.core import IllegalActionError

from balatro_rl.engines import Backend, Lockstep

Request = tuple[str, dict[str, Any]]


@dataclass(frozen=True)
class Case:
    name: str
    seed: str
    requests: tuple[Request, ...]
    deck: str = "RED"
    stake: str = "WHITE"


@dataclass
class CaseResult:
    case: Case
    # "agreed", "divergence", "unanswered" (Balatro never replied), "refused" (by jackdaw: the script is
    # wrong) or "error" (the connection)
    outcome: str
    detail: str = ""
    bundle: str | None = None
    # requests answered before the game had settled, which were read again until both agreed
    early: Counter[str] = field(default_factory=Counter)

    def to_json(self) -> dict[str, Any]:
        return {
            "case": self.case.name,
            "outcome": self.outcome,
            "detail": self.detail,
            "bundle": self.bundle,
            "early": dict(self.early),
        }


def _add(*keys: str) -> tuple[Request, ...]:
    return tuple(("add", {"key": k}) for k in keys)


_BEAT_BLIND: tuple[Request, ...] = (
    ("select", {}),
    ("set", {"chips": 1000}),
    ("play", {"cards": [0]}),
)
_TO_SHOP: tuple[Request, ...] = (*_BEAT_BLIND, ("cash_out", {}))
_INVENTORY = _add("j_joker", "j_greedy_joker", "c_hermit", "c_pluto")
_USE_INVENTORY: tuple[Request, ...] = (
    ("rearrange", {"jokers": [1, 0]}),
    ("sell", {"joker": 0}),
    ("use", {"consumable": 0}),
    ("sell", {"consumable": 0}),
)
_RICH: Request = ("set", {"money": 100})

# The seeds were searched for in jackdaw: each has what its case needs in its first shop.
CASES: tuple[Case, ...] = (
    # `play` used to answer before the second round's total was set, and `cash_out` paid the first's
    Case(
        "cash out three rounds without waiting",
        "TEST123",
        (*_TO_SHOP, ("next_round", {}), *_TO_SHOP, ("next_round", {}), *_TO_SHOP),
    ),
    # the copy keeps the number of jokers as it was, and `sell` used to wait for it to go down
    Case(
        "sell a ready Invisible Joker",
        "TEST123",
        (
            *_TO_SHOP,
            *_add("j_invisible", "j_joker"),
            ("next_round", {}),
            *_TO_SHOP,
            ("next_round", {}),
            *_TO_SHOP,
            ("sell", {"joker": 0}),
        ),
    ),
    Case(
        "use the inventory at blind select",
        "TEST123",
        (*_TO_SHOP, *_INVENTORY, ("next_round", {}), *_USE_INVENTORY, ("select", {})),
    ),
    Case(
        "use the inventory after a round",
        "TEST123",
        (*_BEAT_BLIND, *_INVENTORY, *_USE_INVENTORY, ("cash_out", {})),
    ),
    Case(
        "use the inventory in a pack",
        "8YYQ4G32",
        (
            *_TO_SHOP,
            _RICH,
            *_INVENTORY,
            ("buy", {"pack": 1}),
            *_USE_INVENTORY,
            ("pack", {"skip": True}),
        ),
    ),
    Case(
        "use a Tarot card on the hand a pack deals",
        "8YYQ4G32",
        (
            *_TO_SHOP,
            _RICH,
            *_add("c_magician"),
            ("buy", {"pack": 1}),
            ("use", {"consumable": 0, "cards": [0, 1]}),
            ("pack", {"skip": True}),
        ),
    ),
    Case(
        "use Aura",
        "TEST123",
        (("select", {}), *_add("c_aura"), ("use", {"consumable": 0, "cards": [2]})),
    ),
    Case(
        "buy a consumable and use it",
        "5XPL5QQU",
        # the consumable slots are full, so keeping it is no option
        (
            *_TO_SHOP,
            _RICH,
            *_add("c_hermit", "c_hermit"),
            ("buy", {"card": 0, "use": True}),
        ),
    ),
    Case(
        "reroll the boss",
        "1YUNGXIW",
        (*_TO_SHOP, _RICH, ("buy", {"voucher": 0}), ("next_round", {}), ("reroll", {})),
    ),
    Case(
        "buy a Negative joker with full slots",
        "AP6W9RDC",
        (*_TO_SHOP, _RICH, *_add(*["j_joker"] * 5), ("buy", {"card": 0})),
    ),
    Case(
        "pick a Negative joker with full slots",
        "H6GNS9PN",
        (
            *_TO_SHOP,
            _RICH,
            *_add(*["j_joker"] * 5),
            ("buy", {"pack": 0}),
            ("pack", {"card": 0}),
        ),
    ),
    # `skip` used to wait for blind select while the tag's pack was open
    Case(
        "skip for a tag that opens a pack",
        "6L6LKJJF",
        (("skip", {}), ("pack", {"skip": True}), ("select", {})),
    ),
    # and with a tag that opens none, `skip` answers once the inventory can be used
    Case(
        "skip a blind and use a consumable at once",
        "TEST123",
        (
            *_TO_SHOP,
            *_add("c_hermit"),
            ("next_round", {}),
            ("skip", {}),
            ("use", {"consumable": 0}),
        ),
    ),
)


def play(
    case: Case,
    backend: Backend,
    bundles: Path | None = None,
    agreed: Counter[tuple[str, str]] | None = None,
) -> CaseResult:
    """The case in one engine, compared with jackdaw after every request. `agreed` counts the requests that agreed."""
    game = Lockstep(backend, bundle_dir=bundles, label="case")
    if agreed is not None:
        game.agreed = agreed
    done = 0
    try:
        game.start(case.deck, case.stake, case.seed)
        for method, params in case.requests:
            game.request(method, params)
            done += 1
    except DivergenceError as e:
        outcome = "unanswered" if e.kind == "live-error" else "divergence"
        path = None if e.bundle_path is None else str(e.bundle_path)
        return CaseResult(case, outcome, str(e), path, Counter(game.rechecked))
    except (RPCError, IllegalActionError) as e:
        return CaseResult(case, "refused", f"{case.requests[done]}: {e}")
    except (ConnectionError, RuntimeError, ValueError, OSError) as e:
        return CaseResult(case, "error", f"{type(e).__name__}: {e}")
    return CaseResult(case, "agreed", early=Counter(game.rechecked))
