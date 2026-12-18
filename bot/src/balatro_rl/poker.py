"""Exact port of the poker-hand evaluator as it runs in-game.

Steamodded replaces the vanilla functions (game `functions/misc_functions.lua`)
with its own versions, so the reference is the *patched* code:

- `evaluate_poker_hand`, `get_straight`   smods/src/overrides.lua (1780, 624)
- `get_flush`, `get_X_same(or_more)`,     lovely/dump/functions/misc_functions.lua
  `get_highest`, `Card:get_nominal`
- PokerHandParts + per-hand `evaluate`    smods/src/game_object.lua (~3011)
- final scoring hand (Splash, Stone)      G.FUNCS.evaluate_play

Everything works on indices into the list of played cards, in play order.
Hidden (masked) cards must not be passed in.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations

from balatro_rl.state import HAND_NAMES, PlayingCard

# SMODS.Suit.obj_buffer registration order (get_flush iterates it).
_FLUSH_SUIT_ORDER = ("D", "C", "H", "S")
_SUIT_NOMINAL = {"D": 0.01, "C": 0.02, "H": 0.03, "S": 0.04}
_FACE_NOMINAL = {"J": 0.1, "Q": 0.2, "K": 0.3, "A": 0.4}
_RED = frozenset("HD")


@dataclass(frozen=True)
class HandRules:
    """Jokers that change hand evaluation (only non-debuffed ones count)."""

    four_fingers: bool = False
    shortcut: bool = False
    smeared: bool = False
    splash: bool = False

    @staticmethod
    def from_joker_keys(keys) -> HandRules:
        keys = set(keys)
        return HandRules(
            four_fingers="j_four_fingers" in keys,
            shortcut="j_shortcut" in keys,
            smeared="j_smeared" in keys,
            splash="j_splash" in keys,
        )


def card_id(c: PlayingCard) -> int:
    """Card:get_id(). Stone cards have no rank (game: random negative id)."""
    if c.is_stone:
        return -1
    return c.rank_id


def is_suit(c: PlayingCard, suit: str, smeared: bool, flush_calc: bool = False) -> bool:
    """Card:is_suit(suit, bypass_debuff=nil, flush_calc)."""
    if not flush_calc and c.debuff:
        return False
    if c.is_stone:  # no_suit
        return False
    if c.is_wild and (flush_calc is False or not c.debuff):
        # flush_calc requires can_calculate() (not debuffed) for any_suit
        return True
    if smeared and c.suit is not None and (c.suit in _RED) == (suit in _RED):
        return True
    return c.suit == suit


def nominal_key(c: PlayingCard) -> float:
    """Card:get_nominal() without the unique_val tiebreak (not exposed)."""
    nominal = c.nominal
    face = _FACE_NOMINAL.get(c.rank or "", 0.0)
    suit_nom = _SUIT_NOMINAL.get(c.suit or "", 0.0)
    mult, rank_mult = 1.0, 1.0
    no_suit = no_rank = c.is_stone
    if no_suit and no_rank:
        mult = -10000.0
    elif no_suit:
        mult = 0.0
    elif no_rank:
        rank_mult = 0.0
    return (
        10 * nominal * rank_mult
        + suit_nom * mult
        + suit_nom * 0.0001 * mult
        + 10 * face * rank_mult
    )


# --------------------------------------------------------------------------
# Hand parts
# --------------------------------------------------------------------------


def get_x_same(num: int, cards: list[PlayingCard]) -> list[list[int]]:
    """get_X_same(num, hand, or_more=true): groups of >= num same-id cards,
    highest id first."""
    vals: dict[int, list[int]] = {}
    ids = [card_id(c) for c in cards]
    for i in range(len(cards) - 1, -1, -1):
        if ids[i] <= 0:
            continue  # stone: its random id never matches another card
        curr = [i] + [j for j in range(len(cards)) if j != i and ids[j] == ids[i]]
        if len(curr) >= num:
            vals[ids[i]] = curr
    return [vals[k] for k in sorted(vals, reverse=True)]


def get_flush(cards: list[PlayingCard], rules: HandRules) -> list[list[int]]:
    need = 4 if rules.four_fingers else 5
    if len(cards) < need:
        return []
    for suit in _FLUSH_SUIT_ORDER:
        t = [
            i
            for i, c in enumerate(cards)
            if is_suit(c, suit, rules.smeared, flush_calc=True)
        ]
        if len(t) >= need:
            return [t]
    return []


def get_straight(cards: list[PlayingCard], rules: HandRules) -> list[list[int]]:
    """SMODS get_straight(hand, min_length, skip=Shortcut, wrap=false)."""
    min_length = 4 if rules.four_fingers else 5
    skip = rules.shortcut
    if len(cards) < min_length:
        return []
    ranks: dict[int, list[int]] = {}
    for i, c in enumerate(cards):
        rid = card_id(c)
        if rid > 0:
            ranks.setdefault(rid, []).append(i)

    def nxt(r: int) -> list[int]:
        return [2] if r == 14 else [r + 1]

    def next_ranks(r: int, start: bool) -> list[int]:
        if not start and r == 14:  # Ace is a straight_edge; no wrap
            return []
        ret = []
        for v in nxt(r):
            ret.append(v)
            if skip and v != 14:
                ret.extend(nxt(v))
        return ret

    tuples = [[r] for r in range(2, 15) if r in ranks]
    ret: list[list[int]] = []
    n = len(cards)
    for i in range(2, n + 2):
        new_tuples = []
        for t in tuples:
            any_tuple = False
            if i != n + 1:
                for nr in next_ranks(t[-1], i == 2):
                    if nr in ranks:
                        new_tuples.append(t + [nr])
                        any_tuple = True
            if i > min_length and not any_tuple:
                ret.append([idx for r in t for idx in ranks[r]])
        tuples = new_tuples
    ret.sort(key=len, reverse=True)
    return ret


def get_highest(cards: list[PlayingCard]) -> list[list[int]]:
    if not cards:
        return []
    best = 0
    for i in range(1, len(cards)):
        if nominal_key(cards[i]) > nominal_key(cards[best]):
            best = i
    return [[best]]


def _merge(*lists_of_lists: list[list[int]]) -> list[int]:
    """SMODS.merge_lists: flatten, keep first occurrence order."""
    seen: set[int] = set()
    out: list[int] = []
    for lol in lists_of_lists:
        for li in lol:
            for v in li:
                if v not in seen:
                    seen.add(v)
                    out.append(v)
    return out


# --------------------------------------------------------------------------
# Evaluation
# --------------------------------------------------------------------------


@dataclass
class HandEval:
    name: str  # scoring hand type (G.GAME.hands key)
    scoring: list[int]  # final scoring hand: indices into played cards, play order
    contains: dict[str, bool] = field(default_factory=dict)  # next(poker_hands[X])
    base_scoring: list[int] = field(default_factory=list)  # before Splash/Stone

    def __contains__(self, hand_name: str) -> bool:
        return self.contains.get(hand_name, False)


_EVAL_MEMO: dict[tuple, HandEval] = {}


def evaluate(cards: list[PlayingCard], rules: HandRules = HandRules()) -> HandEval:
    """G.FUNCS.get_poker_hand_info + the final_scoring_hand step of evaluate_play.

    Memoised: cards and rules are frozen dataclasses, so the key holds every
    input. The shop's build rollouts evaluate the same hands many times over.
    Callers must not mutate the returned HandEval (none do)."""
    key = (tuple(cards), rules)
    ev = _EVAL_MEMO.get(key)
    if ev is None:
        if len(_EVAL_MEMO) >= 50_000:
            _EVAL_MEMO.clear()
        ev = _EVAL_MEMO[key] = _evaluate(cards, rules)
    return ev


def _evaluate(cards: list[PlayingCard], rules: HandRules) -> HandEval:
    p2 = get_x_same(2, cards)
    p3 = get_x_same(3, cards)
    p4 = get_x_same(4, cards)
    p5 = get_x_same(5, cards)
    flush = get_flush(cards, rules)
    straight = get_straight(cards, rules)
    highest = get_highest(cards)
    all_pairs = [_merge(p2)] if p2 else []

    results: dict[str, list[list[int]]] = {
        "Flush Five": [_merge(p5, flush)] if p5 and flush else [],
        "Flush House": [_merge(all_pairs, flush)]
        if p3 and len(p2) >= 2 and flush
        else [],
        "Five of a Kind": p5,
        "Straight Flush": [_merge(straight, flush)] if straight and flush else [],
        "Four of a Kind": p4,
        "Full House": all_pairs if p3 and len(p2) >= 2 else [],
        "Flush": flush,
        "Straight": straight,
        "Three of a Kind": p3,
        "Two Pair": all_pairs if len(p2) >= 2 else [],
        "Pair": p2,
        "High Card": highest,
    }
    name = "NULL"
    base: list[int] = []
    for h in HAND_NAMES:
        if results[h]:
            name = h
            base = results[h][0]
            break
    in_base = set(base)
    scoring = [
        i for i, c in enumerate(cards) if c.is_stone or rules.splash or i in in_base
    ]
    return HandEval(
        name=name,
        scoring=scoring,
        contains={h: bool(v) for h, v in results.items()},
        base_scoring=sorted(in_base),
    )


def all_subsets(n: int, max_size: int = 5):
    """All index subsets of size 1..max_size (play candidates), as tuples."""
    for k in range(1, min(max_size, n) + 1):
        yield from combinations(range(n), k)
