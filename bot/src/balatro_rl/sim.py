"""Fast hand evaluation and round simulation on top of the scoring engine.

Used by the play planner (Monte Carlo over the unseen multiset) and by the
shop's build-strength estimate. Everything here is a *model* of the game:

- `Ctx` fixes the scoring context of one decision (jokers, hand levels,
  boss, money, ...) and caches engine results by the multiset of played and
  held cards (held cards only when something held can score).
- `fast_plays` generates a pruned list of play candidates (made hands,
  flushes, straights, high card + useful padding) instead of all 218 subsets.
- `keep_options` proposes keep-sets for a discard (flush / straight draws,
  rank groups, top cards) with a cheap hypergeometric value estimate.
- `rollout` plays out the rest of a round with a simple policy on one
  sampled draw order (our own shuffle of the unordered unseen multiset).

Fairness: draw orders are sampled by us from `unseen` (a multiset); nothing
here looks at the game's real deck order.
"""

from __future__ import annotations

import math
import random
from collections import Counter
from dataclasses import dataclass, field, replace
from itertools import combinations

from balatro_rl.poker import HandRules, is_suit
from balatro_rl.scoring import ScoreInput, score_play
from balatro_rl.state import RANK_ID, Consumable, HandLevel, Joker, PlayingCard

SUITS = ("H", "D", "C", "S")
RANK_OF_ID = {v: k for k, v in RANK_ID.items()}

# Jokers whose score depends on cards held in hand.
HELD_JOKERS = frozenset(
    ["j_baron", "j_shoot_the_moon", "j_raised_fist", "j_blackboard", "j_mime"]
)
# Jokers whose score depends on round context.
HANDS_LEFT_JOKERS = frozenset(["j_acrobat", "j_dusk"])
DISCARDS_LEFT_JOKERS = frozenset(["j_banner", "j_mystic_summit"])
DECK_SIZE_JOKERS = frozenset(["j_blue_joker"])
ROUND_TYPE_JOKERS = frozenset(["j_card_sharp"])


def card_key(c: PlayingCard) -> tuple:
    """Hashable, sortable identity of a card for caching (no id/order)."""
    return (
        c.rank or "",
        c.suit or "",
        c.enhancement or "",
        c.edition or "",
        c.seal or "",
        c.extra_chips,
        c.debuff,
    )


def cval(c: PlayingCard) -> float:
    """Static desirability of a card as part of a played hand (for ordering)."""
    if not c.known:
        return -1.0
    if c.debuff:
        return 0.5
    v = float(c.nominal + c.extra_chips)
    e = c.enhancement
    if e == "MULT":
        v += 14
    elif e == "GLASS":
        v += 30
    elif e == "LUCKY":
        v += 8
    elif e == "STONE":
        v -= 20  # good padding, poor for hand-making
    ed = c.edition
    if ed == "FOIL":
        v += 15
    elif ed == "HOLO":
        v += 20
    elif ed == "POLYCHROME":
        v += 35
    if c.seal == "RED":
        v += 10
    elif c.seal == "GOLD":
        v += 4
    return v


def hold_value(c: PlayingCard) -> float:
    """Value of keeping a card *in hand* (Steel, Gold) — higher = keep."""
    v = 0.0
    if c.enhancement == "STEEL":
        v += 30
    if c.enhancement == "GOLD":
        v += 6
    if c.seal == "BLUE":
        v += 4
    return v


@dataclass
class PlayOut:
    score: float
    idx: tuple[int, ...]
    hand_name: str
    debuffed: bool = False
    exact: bool = True


@dataclass
class Ctx:
    """Scoring context of one decision. Mutable caches; not thread-safe."""

    jokers: list[Joker]
    hands: dict[str, HandLevel]
    joker_limit: int = 5
    consumables: list[Consumable] = field(default_factory=list)
    used_vouchers: frozenset[str] = frozenset()
    boss: str | None = None
    money: int = 0
    deck_name: str | None = None
    hand_size: int = 8
    held_steel_possible: bool = True  # any Steel card in the deck/hand

    def __post_init__(self) -> None:
        keys = {j.key for j in self.jokers if not j.debuff}
        self.keys = keys
        self.rules = HandRules.from_joker_keys(keys)
        self.held_sensitive = bool(keys & HELD_JOKERS) or self.held_steel_possible
        self.use_hl = bool(keys & HANDS_LEFT_JOKERS)
        self.use_dl = bool(keys & DISCARDS_LEFT_JOKERS)
        self.use_ds = bool(keys & DECK_SIZE_JOKERS)
        self.use_ptr = bool(keys & ROUND_TYPE_JOKERS) or self.boss in (
            "The Eye",
            "The Mouth",
        )
        self.splash = "j_splash" in keys
        self.square = "j_square" in keys
        self.half = "j_half" in keys
        self.blackboard = "j_blackboard" in keys
        self.psychic = self.boss == "The Psychic"
        self.base_ptr = frozenset(
            h for h, v in self.hands.items() if v.played_this_round > 0
        )
        self._hands_by_ptr: dict[frozenset, dict[str, HandLevel]] = {}
        self.cache: dict = {}
        self.calls = 0
        self.hits = 0
        self._type_values: dict | None = None

    # ---- engine with cache -------------------------------------------------
    def held_key(self, held: list[PlayingCard]):
        """The part of the held cards that can change the score: Steel cards,
        Queens (Shoot the Moon), Kings (Baron), the card Raised Fist picks,
        Blackboard's all-black test, faces for Reserved Parking money (Bull /
        Bootstraps). Everything else held scores nothing."""
        if not self.held_sensitive:
            return None
        k = self.keys
        moon = "j_shoot_the_moon" in k
        baron = "j_baron" in k
        parking = "j_reserved_parking" in k and ("j_bull" in k or "j_bootstraps" in k)
        parts = []
        for c in held:
            if c.debuff:
                continue
            r = c.rank
            if (
                c.enhancement == "STEEL"
                or (moon and r == "Q" and not c.is_stone)
                or (baron and r == "K" and not c.is_stone)
                or (parking and (r in ("J", "Q", "K") or "j_pareidolia" in k))
            ):
                parts.append(card_key(c))
        parts.sort()
        fist = None
        if "j_raised_fist" in k:
            best_id = 15
            for c in held:  # last minimal non-stone card, like the game
                if c.is_stone:
                    continue
                if best_id >= c.rank_id:
                    best_id = c.rank_id
                    fist = card_key(c)
        bb = None
        if self.blackboard:
            bb = all(
                is_suit(c, "C", self.rules.smeared, flush_calc=True)
                or is_suit(c, "S", self.rules.smeared, flush_calc=True)
                for c in held
            )
        return (tuple(parts), fist, bb)

    def hands_for(self, ptr: frozenset) -> dict[str, HandLevel]:
        if ptr == self.base_ptr or not self.use_ptr:
            return self.hands
        h = self._hands_by_ptr.get(ptr)
        if h is None:
            h = {
                k: (
                    replace(v, played_this_round=max(v.played_this_round, 1))
                    if k in ptr
                    else v
                )
                for k, v in self.hands.items()
            }
            self._hands_by_ptr[ptr] = h
        return h

    def score(
        self,
        played: list[PlayingCard],
        held: list[PlayingCard],
        hands_left: int = 1,
        discards_left: int = 0,
        deck_size: int = 40,
        ptr: frozenset | None = None,
        hook_discard: list[PlayingCard] | None = None,
        exact_hook: bool = False,
    ) -> tuple[float, str, bool, bool]:
        """(expected score, hand name, debuffed, exact)."""
        ptr = self.base_ptr if ptr is None else ptr
        key = (
            tuple(card_key(c) for c in played),
            self.held_key(held),
            hands_left if self.use_hl else 0,
            discards_left if self.use_dl else 0,
            deck_size if self.use_ds else 0,
            ptr if self.use_ptr else None,
            tuple(card_key(c) for c in hook_discard) if hook_discard else None,
            exact_hook,
        )
        r = self.cache.get(key)
        if r is not None:
            self.hits += 1
            return r
        self.calls += 1
        boss = self.boss
        if boss == "The Hook" and hook_discard is None and not exact_hook:
            hook_discard = []  # skip the pair enumeration (approximation)
        inp = ScoreInput(
            played=played,
            held=held,
            jokers=self.jokers,
            hands=self.hands_for(ptr),
            joker_limit=self.joker_limit,
            consumables=self.consumables,
            used_vouchers=self.used_vouchers,
            boss=boss,
            money=self.money,
            hands_left=hands_left,
            discards_left=discards_left,
            deck_size=deck_size,
            deck_name=self.deck_name,
            hook_discard=hook_discard,
        )
        res = score_play(inp)
        out = (float(res.exp), res.hand_name, res.debuffed, res.exact)
        self.cache[key] = out
        return out

    # ---- best play ----------------------------------------------------------
    def best_fast(
        self,
        cards: list[PlayingCard],
        hands_left: int = 1,
        discards_left: int = 0,
        deck_size: int = 40,
        ptr: frozenset | None = None,
        exclude_types: frozenset = frozenset(),
    ) -> PlayOut:
        best: PlayOut | None = None
        for idx in fast_plays(cards, self):
            played = [cards[i] for i in idx]
            sel = set(idx)
            held = [c for i, c in enumerate(cards) if i not in sel]
            s, name, deb, ex = self.score(
                played, held, hands_left, discards_left, deck_size, ptr
            )
            if name in exclude_types:
                continue
            if best is None or s > best.score:
                best = PlayOut(s, idx, name, deb, ex)
        if best is None:
            best = PlayOut(0.0, (0,) if cards else (), "High Card", True)
        return best

    # ---- typical score by hand type (for keep heuristics) -----------------------
    def type_values(self, main_suit: str = "H") -> dict:
        """Engine score of a canonical example of each hand type."""
        tv = self._type_values
        if tv is not None and tv.get("_suit") == main_suit:
            return tv
        s = main_suit
        o = [x for x in SUITS if x != s]

        def mk(specs):
            return [
                PlayingCard(id=i, rank=r, suit=su) for i, (r, su) in enumerate(specs)
            ]

        ex = {
            "High Card": mk([("A", s)]),
            "Pair": mk([("Q", s), ("Q", o[0])]),
            "Two Pair": mk([("Q", s), ("Q", o[0]), ("8", o[1]), ("8", s)]),
            "Three of a Kind": mk([("9", s), ("9", o[0]), ("9", o[1])]),
            "Straight": mk([("6", s), ("7", o[0]), ("8", o[1]), ("9", s), ("T", o[2])]),
            "Flush": mk([("K", s), ("J", s), ("9", s), ("7", s), ("4", s)]),
            "Full House": mk(
                [("J", s), ("J", o[0]), ("J", o[1]), ("6", s), ("6", o[2])]
            ),
            "Four of a Kind": mk([("8", s), ("8", o[0]), ("8", o[1]), ("8", o[2])]),
            "Straight Flush": mk([("6", s), ("7", s), ("8", s), ("9", s), ("T", s)]),
        }
        tv = {"_suit": main_suit}
        saved = self.boss
        self.boss = None  # canonical values ignore the boss
        try:
            for name, cards in ex.items():
                sc, _, _, _ = self.score(cards, [], 2, 1, 40, frozenset())
                tv[name] = max(sc, 1.0)
        finally:
            self.boss = saved
        self._type_values = tv
        return tv


# --------------------------------------------------------------------------
# Pruned play generation
# --------------------------------------------------------------------------


def _straight_seqs(ranks: set[int], length: int, shortcut: bool) -> list[list[int]]:
    """Rank sequences (ids, Ace may start low as 1) forming a straight."""
    rs = set(ranks)
    if 14 in rs:
        rs.add(1)
    out = []
    steps = (1, 2) if shortcut else (1,)

    def dfs(seq):
        if len(seq) == length:
            out.append(list(seq))
            return
        last = seq[-1]
        if last == 14:
            return
        for st in steps:
            nx = last + st
            if nx in rs and not (nx == 14 and seq[0] == 1 and False):
                seq.append(nx)
                dfs(seq)
                seq.pop()

    for start in sorted(rs):
        if start == 14:
            continue
        dfs([start])
    return out


def fast_plays(cards: list[PlayingCard], ctx: Ctx) -> list[tuple[int, ...]]:
    """Pruned play candidates (index tuples, sorted)."""
    n = len(cards)
    rules = ctx.rules
    known = [i for i in range(n) if cards[i].known]
    vals = [cval(c) for c in cards]
    order = sorted(known, key=lambda i: -vals[i])
    stones = [i for i in order if cards[i].is_stone]
    by_rank: dict[int, list[int]] = {}
    for i in order:
        c = cards[i]
        if c.is_stone:
            continue
        by_rank.setdefault(c.rank_id, []).append(i)
    bases: set[tuple[int, ...]] = set()
    nonstone = [i for i in order if not cards[i].is_stone]
    if nonstone:
        bases.add((nonstone[0],))
        if (
            len(nonstone) > 1
            and cards[nonstone[1]].rank_id != cards[nonstone[0]].rank_id
        ):
            bases.add((nonstone[1],))
    elif stones:
        bases.add((stones[0],))
    groups = sorted(by_rank.items(), key=lambda kv: -kv[0])
    pairs = []
    trips = []
    for r, ix in groups:
        k = len(ix)
        if k >= 2:
            bases.add(tuple(sorted(ix[:2])))
            pairs.append(ix)
        if k >= 3:
            bases.add(tuple(sorted(ix[:3])))
            trips.append(ix)
        if k >= 4:
            bases.add(tuple(sorted(ix[:4])))
        if k >= 5:
            bases.add(tuple(sorted(ix[:5])))
    for a, b in combinations(pairs[:4], 2):
        bases.add(tuple(sorted(a[:2] + b[:2])))
    for t in trips:
        for p in pairs:
            if p is not t:
                bases.add(tuple(sorted(t[:3] + p[:2])))
    need = 4 if rules.four_fingers else 5
    suit_members: dict[str, list[int]] = {}
    for s in SUITS:
        mem = [
            i for i in nonstone if is_suit(cards[i], s, rules.smeared, flush_calc=True)
        ]
        suit_members[s] = mem
        if len(mem) >= need:
            bases.add(tuple(sorted(mem[:5])))
            if len(mem) > 5:
                # prefer a flush that keeps pairs together (Flush House) or
                # the lowest-value alternative to keep high cards in hand
                bases.add(tuple(sorted(mem[-5:])))
    ranks = set(by_rank)
    length = 4 if rules.four_fingers else 5
    if len(ranks) >= length:
        for seq in _straight_seqs(ranks, length, rules.shortcut):
            pick = []
            for r in seq:
                rid = 14 if r == 1 else r
                pick.append(by_rank[rid][0])
            bases.add(tuple(sorted(pick)))
            # straight flush attempts
            for s in SUITS:
                mem = set(suit_members[s])
                alt = []
                for r in seq:
                    rid = 14 if r == 1 else r
                    m = [i for i in by_rank[rid] if i in mem]
                    if not m:
                        break
                    alt.append(m[0])
                else:
                    bases.add(tuple(sorted(alt)))
            if rules.four_fingers or len(seq) < 5:
                pass
    if not bases and order:
        bases.add((order[0],))
    out: set[tuple[int, ...]] = set()
    lim = 5
    for b in bases:
        if ctx.psychic:
            out.add(_pad(b, cards, vals, lim, low=True, need=5))
            continue
        out.add(b)
        if stones and len(b) < lim:
            extra = [i for i in stones if i not in b][: lim - len(b)]
            if extra:
                out.add(tuple(sorted(b + tuple(extra))))
        if ctx.splash and len(b) < lim:
            out.add(_pad(b, cards, vals, lim, low=False, need=lim))
        if ctx.square and len(b) < 4:
            out.add(_pad(b, cards, vals, 4, low=True, need=4))
        if ctx.blackboard and len(b) < lim:
            reds = [
                i
                for i in range(n)
                if i not in b
                and cards[i].known
                and cards[i].suit in ("H", "D")
                and not cards[i].is_wild
            ]
            if reds:
                out.add(tuple(sorted(b + tuple(reds[: lim - len(b)]))))
    return sorted(out)


def _pad(base, cards, vals, size, low, need):
    rest = [i for i in range(len(cards)) if i not in base]
    rest.sort(key=lambda i: vals[i] if low else -vals[i])
    add = rest[: max(0, need - len(base))]
    return tuple(sorted(tuple(base) + tuple(add)))


# --------------------------------------------------------------------------
# Draw odds and keep-sets
# --------------------------------------------------------------------------


def p_at_least(total: int, good: int, draws: int, need: int) -> float:
    """Hypergeometric P(X >= need), X = good cards among `draws` from `total`."""
    if need <= 0:
        return 1.0
    if draws <= 0 or good <= 0 or total <= 0:
        return 0.0
    draws = min(draws, total)
    good = min(good, total)  # callers may sum overlapping counts past the total
    if need > draws or need > good:
        return 0.0
    denom = math.comb(total, draws)
    p = 0.0
    for k in range(need, min(good, draws) + 1):
        p += math.comb(good, k) * math.comb(total - good, draws - k)
    return p / denom


def p_all_ranks(total: int, outs: list[int], draws: int) -> float:
    """P(at least one card of each listed rank group) via inclusion-exclusion."""
    if not outs:
        return 1.0
    if any(o <= 0 for o in outs) or draws < len(outs):
        return 0.0
    m = len(outs)
    denom = math.comb(total, draws) if total >= draws else 1
    p = 0.0
    for mask in range(1 << m):
        miss = sum(outs[i] for i in range(m) if mask >> i & 1)
        sign = -1 if bin(mask).count("1") % 2 else 1
        rem = total - miss
        p += sign * (math.comb(rem, draws) if rem >= draws else 0)
    return max(0.0, p / denom)


@dataclass
class UnseenStats:
    total: int
    suit: dict  # suit -> count (wild cards counted in every suit)
    rank: dict  # rank id -> count

    @staticmethod
    def of(cards) -> UnseenStats:
        suit = Counter()
        rank = Counter()
        n = 0
        for c in cards:
            n += 1
            if not c.known:
                continue
            if c.is_stone:
                continue
            rank[c.rank_id] += 1
            if c.is_wild:
                for s in SUITS:
                    suit[s] += 1
            else:
                suit[c.suit] += 1
        return UnseenStats(n, suit, rank)


@dataclass
class KeepOption:
    keep: tuple[int, ...]
    ev: float
    label: str


def keep_options(
    cards: list[PlayingCard],
    ctx: Ctx,
    us: UnseenStats,
    discards_left: int,
    main_suit: str | None = None,
    max_discard: int = 5,
    made_score: float = 0.0,
    exhaustive: bool = False,
) -> list[KeepOption]:
    """Candidate keep-sets for a discard, each with a rough EV of the
    best hand after drawing (single draw; repeated discards add a bonus)."""
    n = len(cards)
    rules = ctx.rules
    tv = ctx.type_values(main_suit or "H")
    known = [i for i in range(n) if cards[i].known]
    vals = [cval(c) for c in cards]
    order = sorted(known, key=lambda i: -vals[i])
    min_keep = max(0, n - max_discard)
    opts: list[KeepOption] = []
    tries = max(1, discards_left)

    def finish(keep, ev, label):
        keep = set(keep)
        # must keep at least n - max_discard cards: add best remaining
        if len(keep) < min_keep:
            rest = [i for i in order if i not in keep]
            rest += [i for i in range(n) if i not in keep and i not in rest]
            # prefer keeping held-value cards (steel) and high cards
            rest.sort(key=lambda i: -(hold_value(cards[i]) + vals[i]))
            keep |= set(rest[: min_keep - len(keep)])
        # Steel cards are worth holding when nothing better needs the slot
        opts.append(KeepOption(tuple(sorted(keep)), ev, label))

    nonstone = [i for i in order if not cards[i].is_stone]
    # ---- flush draws -------------------------------------------------------
    need = 4 if rules.four_fingers else 5
    for s in SUITS:
        mem = [
            i for i in nonstone if is_suit(cards[i], s, rules.smeared, flush_calc=True)
        ]
        if len(mem) < 2:
            continue
        mem = mem[:5]
        missing = need - len(mem)
        if missing <= 0:
            continue  # made flush: a play, not a discard
        draws = min(max_discard, n - len(mem))
        good = us.suit.get(s, 0)
        if rules.smeared:
            pair = {"H": "D", "D": "H", "C": "S", "S": "C"}[s]
            good += us.suit.get(pair, 0)
        p1 = p_at_least(us.total, good, draws, missing)
        p = 1 - (1 - p1) ** min(tries, 3) if tries > 1 else p1
        ev = p * tv.get("Flush", 1) + (1 - p) * max(made_score * 0.6, tv["High Card"])
        finish(mem, ev, f"flush_{s}{len(mem)}")
    # ---- straight draws ---------------------------------------------------------
    by_rank: dict[int, list[int]] = {}
    for i in nonstone:
        by_rank.setdefault(cards[i].rank_id, []).append(i)
    ranks = set(by_rank)
    length = 4 if rules.four_fingers else 5
    seen_w = set()
    for lo in range(1, 15 - length + 1):
        window = list(range(lo, lo + length))
        have = [r for r in window if (14 if r == 1 else r) in ranks]
        if len(have) < length - 2 or len(have) == length:
            continue
        miss = [
            14 if r == 1 else r for r in window if (14 if r == 1 else r) not in ranks
        ]
        keep = tuple(sorted(by_rank[14 if r == 1 else r][0] for r in have))
        if keep in seen_w:
            continue
        seen_w.add(keep)
        draws = min(max_discard, n - len(keep))
        p1 = p_all_ranks(us.total, [us.rank.get(r, 0) for r in miss], draws)
        p = 1 - (1 - p1) ** min(tries, 3) if tries > 1 else p1
        ev = p * tv.get("Straight", 1) + (1 - p) * max(
            made_score * 0.6, tv["High Card"]
        )
        finish(keep, ev, f"straight_{lo}")
    # ---- rank groups ---------------------------------------------------------
    groups = sorted(by_rank.items(), key=lambda kv: (-len(kv[1]), -kv[0]))
    multi = [ix for r, ix in groups if len(ix) >= 2]
    if multi:
        keep = [i for ix in multi[:2] for i in ix[:4]]
        draws = min(max_discard, n - len(keep))
        top = multi[0]
        k = len(top)
        r_top = cards[top[0]].rank_id
        outs = us.rank.get(r_top, 0)
        p_up = p_at_least(us.total, outs, draws, 1)
        p_up = 1 - (1 - p_up) ** min(tries, 3) if tries > 1 else p_up
        if len(multi) >= 2 and k == 2:
            now = tv["Two Pair"]
            up = tv["Full House"]
        elif k == 2:
            now = tv["Pair"]
            up = max(tv["Three of a Kind"], tv["Two Pair"])
            # chance of a second pair from the draws
            p2 = min(0.9, draws * 3 * 3 / max(us.total, 1))
            p_up = 1 - (1 - p_up) * (1 - p2)
        elif k == 3:
            now = tv["Three of a Kind"]
            up = max(tv["Four of a Kind"], tv["Full House"])
            p2 = min(0.9, draws * 3 / max(us.total, 1) * 2)
            p_up = 1 - (1 - p_up) * (1 - p2)
        else:
            now = tv["Four of a Kind"]
            up = now
        ev = max(now, made_score) + p_up * max(0.0, up - now)
        finish(keep, ev, f"ranks{k}")
        if len(multi) >= 2:
            keep1 = multi[0][:4]
            finish(
                keep1,
                max(now, made_score) * 0.9 + p_up * max(0.0, up - now),
                "ranks_top",
            )
    # ---- high cards (nothing made) ----------------------------------------------
    if nonstone:
        keep = nonstone[:2]
        p_pair = p_at_least(
            us.total,
            sum(us.rank.get(cards[i].rank_id, 0) for i in keep),
            min(max_discard, n - 2),
            1,
        )
        ev = tv["High Card"] + p_pair * (tv["Pair"] - tv["High Card"])
        finish(keep, ev, "high")
    if exhaustive:
        # discard-all-junk variant: keep only special cards (steel / glass ...)
        special = [
            i
            for i in range(n)
            if cards[i].enhancement in ("STEEL", "GLASS") or cards[i].edition
        ]
        finish(special, 0.0, "special")
    # dedupe
    seen = {}
    for o in opts:
        if o.keep not in seen or seen[o.keep].ev < o.ev:
            seen[o.keep] = o
    return sorted(seen.values(), key=lambda o: -o.ev)


def main_suit_of(cards) -> str:
    cnt = Counter()
    for c in cards:
        if c.known and not c.is_stone:
            if c.is_wild:
                continue
            cnt[c.suit] += 1
    return cnt.most_common(1)[0][0] if cnt else "H"


# --------------------------------------------------------------------------
# Round rollout
# --------------------------------------------------------------------------


@dataclass
class RoundState:
    hand: list[PlayingCard]
    pile: list[PlayingCard]  # sampled draw order (our own shuffle)
    hands_left: int
    discards_left: int
    need: float
    ptr: frozenset = frozenset()
    hand_size: int = 8


def draw(st: RoundState, k: int) -> None:
    if k <= 0:
        return
    take = st.pile[:k]
    del st.pile[:k]
    st.hand.extend(take)


def rollout(
    ctx: Ctx,
    st: RoundState,
    rng: random.Random,
    main_suit: str,
    serpent: bool = False,
    hook: bool = False,
    max_steps: int = 24,
    total_mode: bool = False,
    log: list | None = None,
) -> tuple[bool, int, float]:
    """Play out the round greedily. Returns (cleared, hands left after the
    clearing play, total scored). In `total_mode` play every hand (need is
    ignored) and use one discard before each play when available."""
    total = 0.0
    steps = 0
    mouth = ctx.boss == "The Mouth"
    eye = ctx.boss == "The Eye"
    while steps < max_steps:
        steps += 1
        if st.hands_left <= 0:
            return False, 0, total
        if not st.hand:
            return False, st.hands_left, total
        excl = frozenset()
        if eye:
            excl = st.ptr
        best = ctx.best_fast(
            st.hand, st.hands_left, st.discards_left, len(st.pile), st.ptr, excl
        )
        if mouth and st.ptr and best.hand_name not in st.ptr:
            best = PlayOut(0.0, best.idx, best.hand_name, True)
        if not total_mode and best.score >= st.need:
            return True, st.hands_left - 1, total + best.score
        want_discard = False
        if st.discards_left > 0 and st.pile:
            if total_mode or st.hands_left == 1 or best.score * st.hands_left < st.need:
                want_discard = True
        if want_discard:
            us = UnseenStats.of(st.pile)
            opts = keep_options(
                st.hand, ctx, us, st.discards_left, main_suit, made_score=best.score
            )
            if opts and (not total_mode or opts[0].ev > best.score * 1.15):
                keep = set(opts[0].keep)
                disc = rollout_discard(st.hand, keep)
                if disc:
                    kept = [c for i, c in enumerate(st.hand) if i not in set(disc)]
                    st.hand = kept
                    st.discards_left -= 1
                    draw(st, 3 if serpent else len(disc))
                    if len(st.hand) > st.hand_size + 2:
                        pass
                    continue
        # play
        sel = set(best.idx)
        played = [c for i, c in enumerate(st.hand) if i in sel]
        rest = [c for i, c in enumerate(st.hand) if i not in sel]
        score = best.score
        if hook and len(rest) >= 1:
            k = min(2, len(rest))
            gone = rng.sample(range(len(rest)), k)
            gs = set(gone)
            rest = [c for i, c in enumerate(rest) if i not in gs]
            removed = len(played) + k
        else:
            removed = len(played)
        total += score
        if log is not None:
            # enough to re-score this exact play under another build
            log.append(
                (
                    best.hand_name,
                    score,
                    played,
                    rest,
                    st.hands_left,
                    st.discards_left,
                    len(st.pile),
                    st.ptr,
                )
            )
        st.need -= score
        st.hands_left -= 1
        st.ptr = st.ptr | {best.hand_name}
        st.hand = rest
        if not total_mode and st.need <= 0:
            return True, st.hands_left, total
        if st.hands_left <= 0:
            return (st.need <= 0 and not total_mode), 0, total
        draw(st, 3 if serpent else removed)
    return False, st.hands_left, total


def rollout_discard(
    hand: list[PlayingCard], keep: set[int], limit: int = 5
) -> list[int]:
    """Up to `limit` non-kept cards, worst first (face-down, low, no Steel)."""
    rest = [i for i in range(len(hand)) if i not in keep]
    rest.sort(key=lambda i: (hand[i].known, cval(hand[i]) + hold_value(hand[i])))
    return sorted(rest[:limit])


def default_action(
    ctx: Ctx,
    hand: list[PlayingCard],
    pile_cards: list[PlayingCard],
    hands_left: int,
    discards_left: int,
    need: float,
    main_suit: str,
    deck_size: int,
    ptr=None,
):
    """The rollout policy's own choice in this state: ('play', idx) or
    ('discard', idx). The planner gives it a prior bonus so that it only
    deviates on clear Monte Carlo evidence."""
    best = ctx.best_fast(hand, hands_left, discards_left, deck_size, ptr)
    if best.score >= need or discards_left <= 0 or not pile_cards:
        return "play", tuple(best.idx)
    if hands_left == 1 or best.score * hands_left < need:
        us = UnseenStats.of(pile_cards)
        opts = keep_options(
            hand, ctx, us, discards_left, main_suit, made_score=best.score
        )
        if opts:
            disc = rollout_discard(hand, set(opts[0].keep))
            if disc:
                return "discard", tuple(disc)
    return "play", tuple(best.idx)


def sample_pile(unseen: list[PlayingCard], rng: random.Random) -> list[PlayingCard]:
    pile = list(unseen)
    rng.shuffle(pile)
    return pile
