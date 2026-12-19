"""Shop / pack valuation: build strength measured with the scoring engine.

Build strength = statistics of simulated round totals (`sim.rollout` in
`total_mode`: every hand played, discards used to chase the best draw) on
sampled hands from the current deck (a multiset; we shuffle it ourselves).
The same sampled draw orders are reused for every build compared in one shop
visit (common random numbers), so differences are low-noise.

    V(build) = sum_k w_k * P_soft(round total >= Q_k)   (next blinds)
             + LAMBDA * E[log(round total)]               (long-run growth)

A purchase is worth V(after) - V(before) + money_value(after) -
money_value(before) (+ economy / utility value for jokers whose worth is not
score). Scaling jokers are valued at a projected value, not their fresh one.
"""

from __future__ import annotations

import math
import random
from collections import Counter, defaultdict
from dataclasses import dataclass, field, replace

from balatro_rl.jokerdata import JOKERS
from balatro_rl.scoring import HAND_BASE, PLANET_HAND
from balatro_rl.sim import Ctx, RoundState, main_suit_of, rollout
from balatro_rl.state import HandLevel, Joker, PlayingCard, Run

ANTE_BASE = [300, 800, 2000, 5000, 11000, 20000, 35000, 50000, 110000, 560000]
BOSS_MULT = {"The Wall": 4.0, "Violet Vessel": 6.0, "The Needle": 1.0}

LAMBDA = 0.5

# Valuer cfg switches (all off = the v3/v4 expert). Calibrated on ~900 logged
# expert games (Phase 4 diagnosis): a logistic regression of the outcome on
# the build at the start of each ante found that, beyond the simulated
# strength E[log total], each xMult joker is worth ~+0.2, each scaling joker
# ~+0.1 and each level of the main hand ~+0.12 log-units of strength (less
# late), while money after ante 6 is worth ~1/3 of what money_value says.
#   xb          bonus (log units) per xMult joker gained / lost
#   scb         bonus (log units) per scaling joker gained / lost
#   mlb         bonus (log units) per level of the main hand (replaces the
#               flat +0.02); faded late (ante 7: x0.5, ante 8: x0.33)
#   flush_main  on a flushy deck (>= 40% one suit) Flush counts as a main hand
#   late_money  money / interest worth scaled by the shops still to come
#   showdown    the ante-8 boss target is a mixture (Violet Vessel x6: 1/5)
X_JOKERS = frozenset(
    [
        "j_duo",
        "j_trio",
        "j_family",
        "j_order",
        "j_tribe",
        "j_constellation",
        "j_madness",
        "j_vampire",
        "j_hologram",
        "j_obelisk",
        "j_lucky_cat",
        "j_campfire",
        "j_glass",
        "j_throwback",
        "j_hit_the_road",
        "j_ramen",
        "j_yorick",
        "j_stencil",
        "j_steel_joker",
        "j_caino",
        "j_cavendish",
        "j_card_sharp",
        "j_loyalty_card",
        "j_flower_pot",
        "j_seeing_double",
        "j_blackboard",
        "j_acrobat",
        "j_drivers_license",
        "j_baseball",
        "j_ancient",
        "j_idol",
        "j_photograph",
        "j_triboulet",
        "j_bloodstone",
        "j_baron",
    ]
)
SCALING = frozenset(
    [
        "j_green_joker",
        "j_ride_the_bus",
        "j_runner",
        "j_square",
        "j_wee",
        "j_constellation",
        "j_hologram",
        "j_vampire",
        "j_obelisk",
        "j_lucky_cat",
        "j_campfire",
        "j_yorick",
        "j_flash",
        "j_red_card",
        "j_fortune_teller",
        "j_trousers",
        "j_madness",
        "j_castle",
        "j_hiker",
        "j_glass",
        "j_throwback",
        "j_caino",
    ]
)

DECK_HANDS = {"BLUE": 1, "BLACK": -1}
DECK_DISCARDS = {"RED": 1}

# --------------------------------------------------------------------------
# joker tables
# --------------------------------------------------------------------------

# $ per round (rough) for jokers whose value is money
ECON_PER_ROUND = {
    "j_golden": 4.0,
    "j_rocket": 3.5,
    "j_egg": 2.5,
    "j_cloud_9": 3.5,
    "j_to_the_moon": 3.0,
    "j_delayed_grat": 1.0,
    "j_business": 2.0,
    "j_faceless": 1.0,
    "j_mail": 2.5,
    "j_ticket": 1.0,
    "j_rough_gem": 2.0,
    "j_satellite": 2.5,
    "j_matador": 1.5,
    "j_trading": 1.0,
    "j_reserved_parking": 1.5,
    "j_todo_list": 1.5,
    "j_gift": 2.0,
    "j_astronomer": 2.0,
    "j_chaos": 2.0,
    "j_midas_mask": 1.5,
    "j_credit_card": -0.5,
}
# flat utility (same units as V) for jokers whose worth is neither score nor $
UTILITY = {
    "j_mr_bones": 0.10,
    "j_chicot": 0.08,
    "j_luchador": 0.03,
    "j_certificate": 0.03,
    "j_cartomancer": 0.04,
    "j_8_ball": 0.02,
    "j_hallucination": 0.02,
    "j_superposition": 0.01,
    "j_seance": 0.01,
    "j_sixth_sense": 0.0,
    "j_dna": 0.02,
    "j_riff_raff": 0.04,
    "j_perkeo": 0.08,
    "j_burnt": 0.06,
    "j_vagabond": 0.01,
    "j_hiker": 0.04,
    "j_marble": 0.0,
    "j_invisible": -0.05,  # selling it hangs the API (gotcha 7)
    "j_diet_cola": 0.0,
    "j_madness": -0.15,  # destroys a random joker every blind
    "j_ceremonial": -0.05,  # destroys the joker to its right
    "j_ring_master": 0.0,
    "j_oops": 0.0,
}
# per-round build modifiers: (hand_size, hands, discards)
STRUCT = {
    "j_juggler": (1, 0, 0),
    "j_troubadour": (2, -1, 0),
    "j_drunkard": (0, 0, 1),
    "j_merry_andy": (-1, 0, 3),
    "j_stuntman": (-2, 0, 0),
    "j_burglar": (0, 3, -99),
}


# bosses whose rules the build simulation can apply (cfg boss_aware)
BOSS_DEBUFF_SUIT = {
    "The Goad": "S",
    "The Head": "H",
    "The Club": "C",
    "The Window": "D",
}
SIM_BOSSES = frozenset(
    list(BOSS_DEBUFF_SUIT)
    + [
        "The Plant",
        "The Water",
        "The Manacle",
        "The Psychic",
        "The Eye",
        "The Mouth",
        "The Flint",
        "The Arm",
        "The Serpent",
        "The Hook",
    ]
)
_FACES = frozenset("JQK")


def _xj(v: float) -> Joker:
    return Joker(
        id=-1, key="j_hologram", label="proj", effect=f"(Currently X{v:.2f} Mult)"
    )


def _mj(v: float) -> Joker:
    return Joker(
        id=-1, key="j_ceremonial", label="proj", effect=f"(Currently +{int(v)} Mult)"
    )


def _cj(v: float) -> Joker:
    return Joker(
        id=-1, key="j_stone", label="proj", effect=f"(Currently +{int(v)} Chips)"
    )


def _cur(j: Joker, kind: str, default: float) -> float:
    from balatro_rl.scoring import parse_joker_value

    v = parse_joker_value(j.key, j.effect)
    return float(v.get(kind, default))


def project(j: Joker, ante: int, deck: list[PlayingCard] | None = None) -> Joker:
    """Joker used for valuation: scaling jokers get a projected live value
    (what they will be worth over the next few antes), keeping edition."""
    k = j.key
    grow = max(1.0, min(4.0, 9 - ante)) / 4  # fraction of future left
    proj: Joker | None = None
    if k == "j_green_joker":
        proj = _mj(_cur(j, "mult", 0) + 4 * grow + 2)
    elif k == "j_ride_the_bus":
        proj = _mj(_cur(j, "mult", 0) + 4)
    elif k == "j_runner":
        proj = _cj(_cur(j, "chips", 0) + 45 * grow)
    elif k == "j_square":
        proj = _cj(_cur(j, "chips", 0) + 12 * grow)
    elif k == "j_wee":
        proj = _cj(_cur(j, "chips", 0) + 30 * grow)
    elif k == "j_constellation":
        proj = _xj(_cur(j, "x", 1.0) + 0.5 * grow)
    elif k == "j_hologram":
        proj = _xj(_cur(j, "x", 1.0) + 0.4 * grow)
    elif k == "j_vampire":
        enh = sum(1 for c in deck or [] if c.enhancement)
        proj = _xj(_cur(j, "x", 1.0) + min(0.6, 0.05 * enh) * grow)
    elif k == "j_obelisk":
        proj = _xj(_cur(j, "x", 1.0) + 0.2)
    elif k == "j_lucky_cat":
        lucky = sum(1 for c in deck or [] if c.enhancement == "LUCKY")
        proj = _xj(_cur(j, "x", 1.0) + min(1.0, 0.15 * lucky) * grow)
    elif k == "j_campfire":
        proj = _xj(max(_cur(j, "x", 1.0), 1.25))
    elif k == "j_yorick":
        proj = _xj(_cur(j, "x", 1.0) + 1.0 * grow)
    elif k == "j_hit_the_road":
        proj = _xj(1.5)
    elif k == "j_flash":
        proj = _mj(_cur(j, "mult", 0) + 4 * grow)
    elif k == "j_red_card":
        proj = _mj(_cur(j, "mult", 0) + 6 * grow)
    elif k == "j_fortune_teller":
        proj = _mj(_cur(j, "mult", 0) + 5 * grow)
    elif k == "j_trousers":
        proj = _mj(_cur(j, "mult", 0) + 6 * grow)
    elif k == "j_loyalty_card":
        proj = _xj(1.5)
    elif k == "j_madness":
        proj = _xj(_cur(j, "x", 1.0) + 0.5)
    elif k == "j_throwback" or k == "j_glass" or k == "j_caino":
        proj = _xj(max(1.0, _cur(j, "x", 1.0)))
    elif k == "j_popcorn":
        proj = _mj(max(0.0, _cur(j, "mult", 20) - 8))
    elif k == "j_ice_cream":
        proj = _cj(max(0.0, _cur(j, "chips", 100) - 25))
    elif k == "j_ramen":
        proj = _xj(max(1.0, _cur(j, "x", 2.0) - 0.15))
    elif k == "j_selzer":
        proj = Joker(id=-1, key="j_selzer", label="proj", effect=j.effect)
    elif k == "j_gros_michel":
        proj = _mj(15 * 0.8)
    if proj is None:
        return j
    return replace(proj, edition=j.edition, id=j.id, debuff=j.debuff)


# --------------------------------------------------------------------------
# Build + evaluation
# --------------------------------------------------------------------------


@dataclass
class Build:
    jokers: list[Joker]
    hands: dict[str, HandLevel]
    deck: list[PlayingCard]
    hand_size: int
    n_hands: int
    n_discards: int
    joker_limit: int = 5
    vouchers: frozenset = frozenset()
    deck_name: str | None = None
    money: int = 0
    boss: str | None = None  # simulate this boss's rules (cfg boss_aware)

    def key(self) -> tuple:
        return (
            tuple((j.key, j.effect, j.edition) for j in self.jokers),
            tuple(sorted((k, v.level, v.chips, v.mult) for k, v in self.hands.items())),
            id(self.deck),
            self.hand_size,
            self.n_hands,
            self.n_discards,
            self.boss,
        )


@dataclass
class Stats:
    totals: list[float]
    types: dict[str, float] = field(default_factory=lambda: defaultdict(float))
    best: list[float] = field(default_factory=list)  # best single hand per sample
    plays: list = field(default_factory=list, repr=False)  # rollout play logs

    @property
    def mlog(self) -> float:
        return sum(math.log(1 + t) for t in self.totals) / max(1, len(self.totals))

    def p(self, q: float, width: float = 0.18, single: bool = False) -> float:
        lq = math.log(max(q, 1.0))
        s = 0.0
        for t in self.best if single else self.totals:
            z = (math.log(1 + t) - lq) / width
            s += 1 / (1 + math.exp(-max(-30, min(30, z))))
        return s / max(1, len(self.totals))

    @property
    def main_type(self) -> str:
        return (
            max(self.types, key=self.types.__getitem__) if self.types else "High Card"
        )


def round_struct(run: Run) -> tuple[int, int, int]:
    """(hand size, hands, discards) per round from deck, vouchers, jokers."""
    hands = 4 + DECK_HANDS.get(run.deck_name or "", 0)
    disc = 3 + DECK_DISCARDS.get(run.deck_name or "", 0)
    uv = run.used_vouchers
    hands += ("v_grabber" in uv) + ("v_nacho_tong" in uv)
    disc += ("v_wasteful" in uv) + ("v_recyclomancy" in uv)
    keys = [j.key for j in run.jokers if not j.debuff]
    burglar = False
    for k in keys:
        if k in STRUCT:
            _, h, d = STRUCT[k]
            hands += h
            if d == -99:
                burglar = True
            else:
                disc += d
    if burglar:
        disc = 0
    return run.hand_limit, max(1, hands), max(0, disc)


def struct_mods(keys) -> tuple[int, int, int, bool]:
    hs = h = d = 0
    burg = False
    for k in keys:
        if k in STRUCT:
            a, b, c = STRUCT[k]
            hs += a
            h += b
            if c == -99:
                burg = True
            else:
                d += c
    return hs, h, d, burg


class BuildEval:
    """Round-total statistics of builds on fixed sampled draw orders."""

    def __init__(self, deck: list[PlayingCard], n: int = 24, seed: int = 0):
        self.rng = random.Random(seed)
        self.deck = deck
        self.n = n
        self.piles = []
        for _ in range(n):
            p = list(deck)
            self.rng.shuffle(p)
            self.piles.append(p)
        self.cache: dict = {}
        self.evals = 0

    def stats(self, b: Build) -> Stats:
        key = b.key()
        st = self.cache.get(key)
        if st is not None:
            return st
        self.evals += 1
        piles = self.piles if b.deck is self.deck else self._piles_for(b.deck)
        if b.boss:
            piles = self._boss_piles(piles, b.boss)
        steel = any(c.enhancement == "STEEL" for c in b.deck)
        ctx = Ctx(
            jokers=b.jokers,
            hands=b.hands,
            joker_limit=b.joker_limit,
            used_vouchers=b.vouchers,
            money=b.money,
            deck_name=b.deck_name,
            hand_size=b.hand_size,
            held_steel_possible=steel,
            boss=b.boss,
        )
        ms = main_suit_of(b.deck)
        totals = []
        best: list[float] = []
        plays: list = []
        types: defaultdict[str, float] = defaultdict(float)
        rng = random.Random(7)
        for pile in piles:
            hs = b.hand_size
            log: list = []
            rs = RoundState(
                hand=list(pile[:hs]),
                pile=list(pile[hs:]),
                hands_left=b.n_hands,
                discards_left=b.n_discards,
                need=1e18,
                hand_size=hs,
            )
            _, _, tot = rollout(
                ctx,
                rs,
                rng,
                ms,
                total_mode=True,
                log=log,
                serpent=b.boss == "The Serpent",
                hook=b.boss == "The Hook",
            )
            totals.append(tot)
            best.append(max((e[1] for e in log), default=0.0))
            for e in log:
                types[e[0]] += e[1]
            plays.append(log)
        st = Stats(totals, types, best, plays)
        self.cache[key] = st
        return st

    def rescore(self, b: Build, base: Build) -> Stats:
        """Stats of build `b` by re-scoring the plays the base build's rollouts
        made (same decisions). Cheap first-order estimate for changes that
        don't alter which hands get played much (planet levels)."""
        key = ("rescore",) + b.key()
        st = self.cache.get(key)
        if st is not None:
            return st
        bs = self.stats(base)
        steel = any(c.enhancement == "STEEL" for c in b.deck)
        ctx = Ctx(
            jokers=b.jokers,
            hands=b.hands,
            joker_limit=b.joker_limit,
            used_vouchers=b.vouchers,
            money=b.money,
            deck_name=b.deck_name,
            hand_size=b.hand_size,
            held_steel_possible=steel,
            boss=b.boss,
        )
        totals, best = [], []
        types: defaultdict[str, float] = defaultdict(float)
        for log in bs.plays:
            tot = 0.0
            bst = 0.0
            for name, _sc, played, held, hl, dl, ds, ptr in log:
                sc, nm, _, _ = ctx.score(played, held, hl, dl, ds, ptr)
                tot += sc
                bst = max(bst, sc)
                types[nm] += sc
            totals.append(tot)
            best.append(bst)
        st = Stats(totals, types, best, [])
        self.cache[key] = st
        return st

    def _boss_piles(
        self, piles: list[list[PlayingCard]], boss: str
    ) -> list[list[PlayingCard]]:
        """The same draw orders with the boss's card debuffs applied (CRN)."""
        suit = BOSS_DEBUFF_SUIT.get(boss)
        if suit is None and boss != "The Plant":
            return piles
        key = ("boss_piles", id(piles), boss)
        out = self.cache.get(key)
        if out is None:

            def hit(c: PlayingCard) -> bool:
                if not c.known or c.is_stone:
                    return False
                if suit is not None:
                    return c.suit == suit and not c.is_wild
                return c.rank in _FACES

            out = [[replace(c, debuff=True) if hit(c) else c for c in p] for p in piles]
            self.cache[key] = out
        return out

    def _piles_for(self, deck: list[PlayingCard]) -> list[list[PlayingCard]]:
        rng = random.Random(11)
        out = []
        for _ in range(self.n):
            p = list(deck)
            rng.shuffle(p)
            out.append(p)
        return out


# --------------------------------------------------------------------------
# Targets and money
# --------------------------------------------------------------------------


def blind_targets(run: Run, showdown: bool = False) -> list[tuple[float, float, float]]:
    """(required score, weight, log-width) for upcoming blinds: the next
    blind, this ante's boss, and the bosses of the next two antes (wider
    sigmoids further out: the build will still grow before then)."""
    a = max(1, run.ante)
    pending = []
    boss = None
    needle = False
    for k in ("small", "big", "boss"):
        b = run.blinds.get(k)
        if b is None:
            continue
        if b.status in ("SELECT", "UPCOMING", "CURRENT"):
            pending.append(b.score)
            if k == "boss":
                boss = b.score
                needle = b.name == "The Needle" and not run.has_joker("j_chicot")
    out: list[tuple[float, float, float]] = []
    if pending:
        w0 = 0.3
        if needle and len(pending) == 1:
            out.append((float(pending[0]), w0, -0.18))  # negative width: single hand
        else:
            out.append((float(pending[0]), w0, 0.18))
    if boss is not None and (not pending or boss != pending[0]):
        out.append((float(boss), 0.25, -0.25 if needle else 0.25))
    for k, (w, width) in enumerate(((0.25, 0.45), (0.2, 0.7))):
        na = a + 1 + k
        if na <= 8:
            if showdown and na == 8:
                # finisher bosses: Violet Vessel (x6 base) 1 in 5, the others x2
                out.append((ANTE_BASE[7] * 2.0, 0.8 * w, width))
                out.append((ANTE_BASE[7] * 6.0, 0.2 * w, width))
            else:
                out.append((ANTE_BASE[na - 1] * 2.0, w, width))
    if not out:
        out = [(ANTE_BASE[min(7, a - 1)] * 2.0, 1.0, 0.18)]
    tot = sum(w for _, w, _ in out)
    return [(q, w / tot, wd) for q, w, wd in out]


def interest_cap(run: Run) -> int:
    if "v_money_tree" in run.used_vouchers:
        return 20
    if "v_seed_money" in run.used_vouchers:
        return 10
    return 5


def shops_left(run: Run) -> int:
    """Shops still to come after the current one (the last one follows the
    ante-8 big blind, round 23)."""
    return max(0, 23 - max(0, run.round_num))


def money_value(m: float, run: Run, late: bool = False) -> float:
    if late:
        # money only buys things in the shops still to come (none after the
        # last one): scale by min(1, shops_left / 6)
        in_shop = run.state in ("SHOP", "SMODS_BOOSTER_OPENED")
        f = min(1.0, (shops_left(run) + (0 if in_shop else 1)) / 6.0)
        return f * money_value(m, run)
    a = run.ante
    if a <= 1:
        c, ci = 0.006, 0.006
    elif a == 2:
        c, ci = 0.007, 0.012
    else:
        c, ci = 0.008, 0.022
    cap = interest_cap(run)
    if run.has_joker("j_to_the_moon"):
        ci *= 1.5
    # money beyond the interest cap (+ a reserve) is worth much less: it
    # should be turned into rerolls / upgrades, not hoarded
    knee = 5 * cap + 10
    lin = c * min(m, knee) + 0.3 * c * max(0.0, m - knee)
    return lin + ci * min(max(0, int(m) // 5), cap)


def build_value(
    st: Stats, targets, st_boss: Stats | None = None, boss_idx: frozenset = frozenset()
) -> float:
    # a negative width marks a single-hand target (The Needle); targets in
    # boss_idx (this ante's boss) are scored on st_boss when given
    v = LAMBDA * st.mlog
    for i, (q, w, wd) in enumerate(targets):
        s = st_boss if (st_boss is not None and i in boss_idx) else st
        v += w * s.p(q, abs(wd), single=wd < 0)
    return v


_X_ORDER = frozenset(
    [
        "j_duo",
        "j_trio",
        "j_family",
        "j_order",
        "j_tribe",
        "j_constellation",
        "j_madness",
        "j_vampire",
        "j_hologram",
        "j_obelisk",
        "j_lucky_cat",
        "j_campfire",
        "j_glass",
        "j_throwback",
        "j_hit_the_road",
        "j_ramen",
        "j_yorick",
        "j_stencil",
        "j_steel_joker",
        "j_caino",
        "j_cavendish",
        "j_card_sharp",
        "j_loyalty_card",
        "j_flower_pot",
        "j_seeing_double",
        "j_blackboard",
        "j_acrobat",
        "j_drivers_license",
    ]
)


def heuristic_order(jokers: list[Joker]) -> list[Joker]:
    """+chips/+mult jokers first, xMult after (polychrome editions count as
    x), Blueprint right before the last xMult joker. Used for valuation; the
    real order is optimized by permutation search after buying."""
    bp = [j for j in jokers if j.key == "j_blueprint"]
    rest = [j for j in jokers if j.key != "j_blueprint"]

    def is_x(j: Joker) -> int:
        return 1 if (j.key in _X_ORDER or j.edition == "POLYCHROME") else 0

    rest.sort(key=is_x)
    if bp:
        xs = [i for i, j in enumerate(rest) if is_x(j)]
        pos = xs[-1] if xs else max(0, len(rest) - 1)
        rest = rest[:pos] + bp + rest[pos:]
    return rest


# --------------------------------------------------------------------------
# Valuer: everything the shop / pack logic asks
# --------------------------------------------------------------------------

PLANET_LEVEL = {k: v for k, v in PLANET_HAND.items()}

VOUCHER_FLAT = {
    "v_clearance_sale": 0.10,
    "v_liquidation": 0.08,
    "v_overstock_norm": 0.12,
    "v_overstock_plus": 0.08,
    "v_reroll_surplus": 0.05,
    "v_reroll_glut": 0.04,
    "v_seed_money": 0.06,
    "v_money_tree": 0.05,
    "v_telescope": 0.09,
    "v_observatory": 0.03,
    "v_crystal_ball": 0.04,
    "v_omen_globe": 0.02,
    "v_hone": 0.03,
    "v_glow_up": 0.03,
    "v_tarot_merchant": 0.02,
    "v_tarot_tycoon": 0.02,
    "v_planet_merchant": 0.04,
    "v_planet_tycoon": 0.03,
    "v_magic_trick": 0.0,
    "v_illusion": 0.0,
    "v_blank": 0.01,
    "v_antimatter": 0.16,
    "v_directors_cut": 0.01,
    "v_retcon": 0.0,
    "v_hieroglyph": -1.0,
    "v_petroglyph": -1.0,
}


class Valuer:
    """Valuation for one decision (cached per shop visit by the expert)."""

    def __init__(self, run: Run, ev: BuildEval, cfg: dict | None = None):
        self.run = run
        self.ev = ev
        self.cfg = cfg or {}
        self.targets = blind_targets(run, showdown=bool(self.cfg.get("showdown")))
        # this ante's (known, not yet beaten) boss, if the simulation models it
        self.sim_boss: str | None = None
        self.boss_idx: frozenset = frozenset()
        bb = run.blinds.get("boss")
        if (
            self.cfg.get("boss_aware")
            and bb is not None
            and bb.status in ("SELECT", "UPCOMING", "CURRENT")
            and bb.name in SIM_BOSSES
            and not run.has_joker("j_chicot")
        ):
            self.sim_boss = bb.name
            self.boss_idx = frozenset(
                i for i, (q, _, _) in enumerate(self.targets) if q == float(bb.score)
            )
        hs, h, d = round_struct(run)
        mods = struct_mods([j.key for j in run.jokers if not j.debuff])
        self.base_hs = hs - mods[0]
        self.base_h = h - mods[1]
        self.base_d = (
            d - mods[2]
            if not mods[3]
            else 3 + DECK_DISCARDS.get(run.deck_name or "", 0)
        )
        self.base_d = max(0, self.base_d)
        self.deck = ev.deck
        self._base: float | None = None

    # ---- builds ----------------------------------------------------------
    def build(
        self,
        jokers: list[Joker] | None = None,
        hands: dict | None = None,
        deck: list[PlayingCard] | None = None,
        dhs: int = 0,
        dh: int = 0,
        dd: int = 0,
        joker_limit: int | None = None,
    ) -> Build:
        run = self.run
        jk = list(run.jokers if jokers is None else jokers)
        keys = [j.key for j in jk if not j.debuff]
        hs_m, h_m, d_m, burg = struct_mods(keys)
        ante = run.ante
        dk = self.deck if deck is None else deck
        proj = heuristic_order([project(j, ante, dk) for j in jk])
        n_disc = 0 if burg else max(0, self.base_d + d_m + dd)
        return Build(
            jokers=proj,
            hands=run.hands if hands is None else hands,
            deck=dk,
            hand_size=max(1, self.base_hs + hs_m + dhs),
            n_hands=max(1, self.base_h + h_m + dh),
            n_discards=n_disc,
            joker_limit=run.joker_limit if joker_limit is None else joker_limit,
            vouchers=run.used_vouchers,
            deck_name=run.deck_name,
            money=run.money,
        )

    def boss_build(self, b: Build) -> Build:
        boss = self.sim_boss
        return replace(
            b,
            boss=boss,
            n_discards=0 if boss == "The Water" else b.n_discards,
            hand_size=max(1, b.hand_size - 1) if boss == "The Manacle" else b.hand_size,
        )

    def value(self, b: Build) -> float:
        st = self.ev.stats(b)
        if self.sim_boss and self.boss_idx:
            return build_value(
                st, self.targets, self.ev.stats(self.boss_build(b)), self.boss_idx
            )
        return build_value(st, self.targets)

    @property
    def base(self) -> float:
        if self._base is None:
            self._base = self.value(self.build())
        return self._base

    def base_stats(self) -> Stats:
        return self.ev.stats(self.build())

    def main_type(self) -> str:
        return self.base_stats().main_type

    # ---- money ---------------------------------------------------------------
    def dmoney(self, delta: float) -> float:
        m = self.run.money
        late = bool(self.cfg.get("late_money"))
        return money_value(m + delta, self.run, late) - money_value(m, self.run, late)

    def jbonus(self, j: Joker) -> float:
        """Structural value of owning joker j beyond its simulated strength
        (cfg xb / scb, log units -> V units via LAMBDA)."""
        cfg = self.cfg
        b = 0.0
        if cfg.get("xb") and (j.key in X_JOKERS or j.edition == "POLYCHROME"):
            b += float(cfg["xb"])
        if cfg.get("scb") and j.key in SCALING:
            b += float(cfg["scb"])
        return LAMBDA * b

    def main_hands(self) -> set[str]:
        out = {self.main_type()}
        if self.cfg.get("flush_main"):
            cnt = Counter(
                c.suit
                for c in self.deck
                if c.known and not c.is_stone and not c.is_wild
            )
            n = sum(cnt.values())
            if n and max(cnt.values()) / n >= 0.4:
                out.add("Flush")
        return out

    def econ(self, key: str) -> float:
        per = ECON_PER_ROUND.get(key, 0.0)
        if not per:
            return 0.0
        rounds_left = max(1, (8 - self.run.ante) * 3 + 2)
        c = 0.008 if self.run.ante >= 3 else 0.011  # early money buys growth
        rich = max(
            0.25, 1 - max(0, self.run.money - 30) / 60
        )  # money is plenty already
        return per * min(rounds_left, 10) * c * 0.5 * rich

    # ---- jokers ------------------------------------------------------------------
    def joker_options(
        self, j: Joker, price: int, max_swaps: int = 2
    ) -> list[tuple[float, int | None, dict]]:
        """[(value, sell_index or None, features)] for acquiring joker j."""
        run = self.run
        base = self.base
        out = []
        util = UTILITY.get(j.key, 0.0) + self.econ(j.key) + self.jbonus(j)
        negative = j.edition == "NEGATIVE"
        # the buy/pack endpoints refuse a joker when slots are full, even a
        # Negative one; Negative only adds a slot once owned
        free = len(run.jokers) < run.joker_limit
        if free:
            v = self.value(
                self.build(
                    jokers=run.jokers + [j], joker_limit=run.joker_limit + negative
                )
            )
            dv = v - base + util
            out.append(
                (
                    dv + self.dmoney(-price),
                    None,
                    {"dv": round(dv, 4), "util": round(util, 4)},
                )
            )
        else:
            # only consider replacing the weakest owned jokers (cost control)
            contrib = self.joker_contrib()
            sellable = [
                k
                for k, o in enumerate(run.jokers)
                if not o.eternal and o.key != "j_invisible"
            ]
            sellable.sort(key=lambda k: contrib[k])
            for k in sellable[: max_swaps + (1 if len(run.jokers) >= 6 else 0)]:
                old = run.jokers[k]
                jk = run.jokers[:k] + run.jokers[k + 1 :] + [j]
                v = self.value(self.build(jokers=jk))
                lost = UTILITY.get(old.key, 0.0) + self.econ(old.key) + self.jbonus(old)
                dv = v - base + util - lost
                out.append(
                    (
                        dv + self.dmoney(old.sell - price),
                        k,
                        {"dv": round(dv, 4), "util": round(util, 4), "sell": old.key},
                    )
                )
        return out

    def joker_contrib(self) -> list[float]:
        """Value lost by removing each owned joker (for selling decisions)."""
        run = self.run
        sig = (
            "contrib",
            tuple((j.key, j.effect, j.edition) for j in run.jokers),
            run.money // 10,
        )
        c = self.ev.cache.get(sig)
        if c is not None:
            return c
        base = self.base
        out = []
        for k, old in enumerate(run.jokers):
            jk = run.jokers[:k] + run.jokers[k + 1 :]
            v = self.value(self.build(jokers=jk))
            out.append(
                base
                - v
                + UTILITY.get(old.key, 0.0)
                + self.econ(old.key)
                + self.jbonus(old)
            )
        self.ev.cache[sig] = out
        return out

    # ---- planets -----------------------------------------------------------------
    def planet_value(self, key: str, n_levels: int = 1) -> float:
        hand = PLANET_HAND.get(key)
        if key == "c_black_hole":
            return (
                sum(
                    self.planet_value(k)
                    for k in PLANET_HAND
                    if PLANET_HAND[k] in self.run.hands
                )
                * 0.8
            )
        if hand is None or hand not in self.run.hands:
            return 0.0
        hl = self.run.hands[hand]
        _, _, l_c, l_m = HAND_BASE[hand]
        hands = dict(self.run.hands)
        hands[hand] = replace(
            hl,
            level=hl.level + n_levels,
            chips=hl.chips + l_c * n_levels,
            mult=hl.mult + l_m * n_levels,
        )
        base_b = self.build()
        st = self.ev.rescore(self.build(hands=hands), base_b)
        st0 = self.ev.rescore(base_b, base_b)
        if self.sim_boss and self.boss_idx:
            bb = self.boss_build(base_b)
            sb = self.ev.rescore(self.boss_build(self.build(hands=hands)), bb)
            sb0 = self.ev.rescore(bb, bb)
            dv = build_value(st, self.targets, sb, self.boss_idx) - build_value(
                st0, self.targets, sb0, self.boss_idx
            )
        else:
            dv = build_value(st, self.targets) - build_value(st0, self.targets)
        # long-run: a level keeps paying; small bonus for the main hand type
        mlb = self.cfg.get("mlb")
        if mlb:
            if hand in self.main_hands():
                a = self.run.ante
                fade = 1.0 if a <= 6 else (0.5 if a == 7 else 0.33)
                dv += LAMBDA * float(mlb) * fade * n_levels
        elif hand == self.main_type():
            dv += 0.02
        if self.run.has_joker("j_constellation"):
            dv += 0.03
        return dv

    # ---- vouchers ----------------------------------------------------------------
    def voucher_value(self, key: str) -> float:
        run = self.run
        if key in ("v_grabber", "v_nacho_tong"):
            return self.value(self.build(dh=1)) - self.base + 0.02
        if key in ("v_wasteful", "v_recyclomancy"):
            return self.value(self.build(dd=1)) - self.base + 0.01
        if key in ("v_paint_brush", "v_palette"):
            return self.value(self.build(dhs=1)) - self.base + 0.01
        v = VOUCHER_FLAT.get(key, 0.02)
        if key == "v_antimatter" and len(run.jokers) >= run.joker_limit:
            v += 0.12
        if key in ("v_seed_money", "v_money_tree") and run.money < 20:
            v *= 0.5
        if key == "v_telescope":
            v += 0.0
        late = max(
            0.4, 1.0 - 0.08 * max(0, run.ante - 3)
        )  # long-run vouchers fade late
        return v * late

    # ---- packs (simulated: same scale as joker / planet values) --------------------
    def random_jokers(self, k: int = 8) -> list[tuple[float, int]]:
        """(value, base price) of k random shop-pool jokers (rarity-weighted;
        value = joker_options at price 0: added to a free slot, or replacing
        the weakest owned joker when full). Cached per joker set."""
        run = self.run
        sig = (
            "rj",
            tuple((j.key, j.effect, j.edition) for j in run.jokers),
            run.ante,
            run.money // 10,
        )
        c = self.ev.cache.get(sig)
        if c is not None:
            return c
        rng = random.Random(len(self.ev.piles) * 131 + run.ante)
        owned = {j.key for j in run.jokers}
        pool = [
            (key, info.rarity)
            for key, info in JOKERS.items()
            if info.rarity < 4 and key not in owned
        ]
        by_r: dict[int, list[str]] = {}
        for key, r in pool:
            by_r.setdefault(r, []).append(key)
        full = len(run.jokers) >= run.joker_limit
        out = []
        for _ in range(k):
            x = rng.random()
            r = 1 if x < 0.70 else 2 if x < 0.95 else 3
            key = rng.choice(by_r.get(r) or by_r[1])
            j = Joker(id=-3, key=key, label=key, effect="")
            opts = (
                self.joker_options(j, 0, max_swaps=1)
                if full
                else self.joker_options(j, 0)
            )
            out.append((max((o[0] for o in opts), default=0.0), JOKERS[key].cost))
        self.ev.cache[sig] = out
        return out

    def random_joker_values(self, k: int = 8) -> list[float]:
        """Values of random jokers that could be *added* (free slot only)."""
        if len(self.run.jokers) >= self.run.joker_limit:
            return []
        return [v for v, _ in self.random_jokers(k)]

    def reroll_value(self, slots: int = 2, budget: float | None = None) -> float:
        """E[best purchase among the rerolled shop cards] (each slot is a
        joker with p≈0.71), net of its price, counting only jokers we could
        still afford after paying the reroll; the reroll cost is separate."""
        budget = self.run.money if budget is None else budget
        vals = [
            v + self.dmoney(-price) if price <= budget else 0.0
            for v, price in self.random_jokers()
        ]
        if not vals:
            return 0.0
        mix = vals + [0.0] * max(1, round(len(vals) * 0.29 / 0.71))
        return 0.85 * _expected_top(mix, slots, 1, with_replacement=True)

    def planet_values(self) -> dict[str, float]:
        sig = (
            "pv",
            tuple(sorted((h, v.level) for h, v in self.run.hands.items())),
            tuple((j.key, j.effect) for j in self.run.jokers),
        )
        c = self.ev.cache.get(sig)
        if c is not None:
            return c
        out = {}
        for key, hand in PLANET_HAND.items():
            hl = self.run.hands.get(hand)
            if hl is None:
                continue
            if key in ("c_planet_x", "c_ceres", "c_eris") and hl.played == 0:
                continue  # secret planets only appear once their hand was played
            out[key] = self.planet_value(key)
        self.ev.cache[sig] = out
        return out

    def pack_value(self, key: str) -> float:
        run = self.run
        size = "mega" if "mega" in key else "jumbo" if "jumbo" in key else "normal"
        if "buffoon" in key:
            vals = self.random_joker_values()
            if not vals:
                return 0.0
            n = 2 if size == "normal" else 4
            picks = (
                2 if size == "mega" and run.joker_limit - len(run.jokers) >= 2 else 1
            )
            return _expected_top(vals, n, picks, with_replacement=True)
        if "celestial" in key:
            pv = self.planet_values()
            if not pv:
                return 0.0
            n = 3 if size == "normal" else 5
            picks = 2 if size == "mega" else 1
            vals = list(pv.values())
            if "v_telescope" in run.used_vouchers:
                best_played = max(run.hands, key=lambda h: run.hands[h].played)
                tk = next((k for k, h in PLANET_HAND.items() if h == best_played), None)
                tv = pv.get(tk, 0.0) if tk else 0.0
                rest = [v for k, v in pv.items() if k != tk]
                e = (
                    _expected_top(rest + [tv] * 0, n - 1, 1, with_replacement=False)
                    if rest
                    else 0.0
                )
                return max(tv, e) + (0.5 * min(tv, e) if picks == 2 else 0.0)
            return _expected_top(vals, n, picks, with_replacement=False)
        if "arcana" in key:
            return {"normal": 0.04, "jumbo": 0.055, "mega": 0.09}[size]
        if "spectral" in key:
            return {"normal": 0.045, "jumbo": 0.06, "mega": 0.085}[size]
        if "standard" in key:
            return {"normal": 0.008, "jumbo": 0.012, "mega": 0.02}[size]
        return 0.0

    # ---- deck changes --------------------------------------------------------------
    def deck_change_value(
        self, remove: list[PlayingCard], add: list[PlayingCard]
    ) -> float:
        deck = list(self.deck)
        for c in remove:
            for i, d in enumerate(deck):
                if d.kind() == c.kind():
                    deck.pop(i)
                    break
        deck.extend(add)
        v = self.value(self.build(deck=deck))
        return v - self.base


def _expected_top(
    vals: list[float], n: int, picks: int, with_replacement: bool
) -> float:
    """E[sum of the best `picks` values among n draws] from the list `vals`
    (exact order statistics; values below 0 count as 0 — we can skip)."""
    v = sorted(max(0.0, x) for x in vals)
    m = len(v)
    if m == 0 or n <= 0:
        return 0.0
    if with_replacement:
        e1 = 0.0
        e2 = 0.0
        for i in range(1, m + 1):
            p_max = (i / m) ** n - ((i - 1) / m) ** n
            e1 += v[i - 1] * p_max
            if picks >= 2 and n >= 2:
                # P(second largest <= v_i) = P(at most one draw above v_i)
                a, b = i / m, (i - 1) / m

                def f2(q: float) -> float:
                    return q**n + n * q ** (n - 1) * (1 - q)

                e2 += v[i - 1] * (f2(a) - f2(b))
        return e1 + (e2 if picks >= 2 else 0.0)
    n = min(n, m)
    tot = math.comb(m, n)
    e1 = sum(v[i - 1] * math.comb(i - 1, n - 1) for i in range(n, m + 1)) / tot
    if picks >= 2 and n >= 2:
        e2 = (
            sum(v[i - 1] * math.comb(i - 1, n - 2) * (m - i) for i in range(n - 1, m))
            / tot
        )
        return e1 + e2
    return e1


def deck_of(run: Run) -> list[PlayingCard]:
    """All playing cards we know of (deck + hand), canonical order."""
    from balatro_rl.state import _canon_key

    cards = list(run.unseen_cards) + [
        replace(c, id=0, forced=False) for c in run.hand if c.known
    ]
    cards.sort(key=_canon_key)
    return cards


def joker_from_item(it) -> Joker:
    return Joker(
        id=-2,
        key=it.key,
        label=it.label,
        effect=it.effect,
        edition=it.edition,
        sell=max(1, it.cost // 2),
        buy=it.cost,
    )


def rarity(key: str) -> int:
    info = JOKERS.get(key)
    return info.rarity if info else 1
