"""Decision-point types shared by the runner, the expert and (later) RL.

Every decision point is a `Decision`: the phase, a compact state summary and
an explicit list of candidate `Action`s. Each Action carries the API calls
that execute it and a feature dict that always includes the expert's own
value estimate (`features["value"]`, comparable within one decision only).
A policy returns the index of the chosen candidate.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

from balatro_rl.state import PlayingCard, Run


@dataclass
class Action:
    kind: str  # play discard use sell buy swap reroll leave pack skip_pack select skip cash_out rearrange
    calls: list[tuple[str, dict]]  # API calls executed in order
    label: str
    features: dict = field(default_factory=dict)

    @property
    def value(self) -> float:
        return float(self.features.get("value", 0.0))

    def to_json(self) -> dict:
        return {
            "kind": self.kind,
            "calls": [[m, p] for m, p in self.calls],
            "label": self.label,
            "f": self.features,
        }


@dataclass
class Decision:
    phase: str
    run: Run
    candidates: list[Action]
    summary: dict = field(default_factory=dict)
    info: dict = field(default_factory=dict)  # planner / valuer diagnostics


class Policy(Protocol):
    name: str

    def choose(self, decision: Decision, /) -> int: ...


class ExpertPolicy:
    """Argmax of the expert's own value estimate, over its scored candidates
    (a wide candidate set also holds legal moves the expert never rated)."""

    name = "expert"

    def choose(self, decision: Decision) -> int:
        best, bi = None, 0
        for i, a in enumerate(decision.candidates):
            if not a.features.get("scored", True):
                continue
            v = a.value
            if best is None or v > best:
                best, bi = v, i
        return bi


def card_str(c: PlayingCard) -> str:
    if not c.known:
        return "??"
    s = f"{c.rank}{c.suit}"
    if c.enhancement:
        s += "+" + c.enhancement
    if c.edition:
        s += "~" + c.edition
    if c.seal:
        s += "#" + c.seal
    if c.debuff:
        s += "!"
    return s


def summarize(run: Run) -> dict:
    """Compact, fair state summary for decision logs (no seed, deck as counts)."""
    deck = {}
    for c in run.unseen_cards:
        k = card_str(c)
        deck[k] = deck.get(k, 0) + 1
    blind = run.current_blind
    return {
        "state": run.state,
        "ante": run.ante,
        "round": run.round_num,
        "money": run.money,
        "deck_name": run.deck_name,
        "blind": (
            {
                "type": blind.type,
                "name": blind.name,
                "score": blind.score,
                "effect": blind.effect,
            }
            if blind
            else None
        ),
        "blinds": {
            k: {"name": b.name, "score": b.score, "status": b.status, "tag": b.tag_name}
            for k, b in run.blinds.items()
        },
        "hands_left": run.round.hands_left,
        "discards_left": run.round.discards_left,
        "chips": run.round.chips,
        "reroll_cost": run.round.reroll_cost,
        "hand": [card_str(c) for c in run.hand],
        "hand_limit": run.hand_limit,
        "jokers": [
            {
                "key": j.key,
                "effect": j.effect,
                "edition": j.edition,
                "sell": j.sell,
                "eternal": j.eternal,
                "debuff": j.debuff,
            }
            for j in run.jokers
        ],
        "joker_limit": run.joker_limit,
        "consumables": [{"key": c.key, "set": c.set} for c in run.consumables],
        "consumable_limit": run.consumable_limit,
        "levels": {
            k: [v.level, v.chips, v.mult, v.played, v.played_this_round]
            for k, v in run.hands.items()
        },
        "vouchers": sorted(run.used_vouchers),
        "unseen": deck,
        "shop": [
            {"key": it.key, "set": it.set, "cost": it.cost, "edition": it.edition}
            for it in run.shop
        ],
        "shop_vouchers": [{"key": it.key, "cost": it.cost} for it in run.vouchers],
        "shop_packs": [{"key": it.key, "cost": it.cost} for it in run.packs],
        "pack": [
            {"key": it.key, "set": it.set, "edition": it.edition, "label": it.label}
            for it in run.pack
        ],
    }
