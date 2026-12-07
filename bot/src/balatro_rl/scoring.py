"""Scoring engine: a mirror of G.FUNCS.evaluate_play as patched by Steamodded.

References (read these before changing anything):
- lovely/dump/functions/state_events.lua  G.FUNCS.evaluate_play
- smods/src/utils.lua  SMODS.score_card, calculate_main_scoring,
  calculate_repetitions, calculate_card_areas, calculate_effect,
  Scoring_Parameters (game_object.lua ~3966)
- lovely/dump/card.lua  Card:calculate_joker, eval_card (common_events.lua),
  get_chip_* getters
- lovely/dump/blind.lua  debuff_hand / modify_hand (Flint, Arm, Psychic, Eye,
  Mouth), back.lua Plasma `final_scoring_step`

Pipeline (one `play`):
 1. hand type + scoring cards (poker.evaluate), Splash/Stone join scoring.
 2. blind.debuff_hand: Psychic/Eye/Mouth -> "Not Allowed" (score 0); The Arm
    levels the hand down *before* chips/mult are read.
 3. jokers `before` (left->right): Space Joker level-up, scaling jokers
    (Green, Ride the Bus, Trousers, Runner, Square, Obelisk, Vampire), Midas.
 4. base chips/mult = hand level values; The Flint halves them.
 5. each played card L->R: debuffed -> skip; scoring -> score_card(); then
    each held card: score_card().  score_card = one pass (card chips, mult,
    x_mult, $, edition, seal; then every joker's `individual` effect) and, if
    anything was calculated, one more pass per repetition (Red Seal, Hack,
    Hanging Chad, Sock and Buskin, Dusk, Seltzer; Mime for held cards).
 6. for each joker, then consumable, then voucher: edition foil/holo ->
    `joker_main` -> other_joker effects (Baseball Card, Observatory) ->
    polychrome.
 7. Plasma deck balance; score = floor(chips * mult).

Arithmetic mirrors Lua doubles: +x adds, xX does `mult = mult + mult*(X-1)`.

Random effects (Lucky, Misprint, Bloodstone, Space Joker, Business Card,
Reserved Parking, Lucky Cat growth) are evaluated three times: `min` (all
fail), `max` (all succeed) and `exp` (each effect weighted by its
probability: a certainty-equivalent approximation of the expectation).
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field, replace
from functools import lru_cache

from balatro_rl.jokerdata import JOKERS
from balatro_rl.poker import HandEval, HandRules, card_id, evaluate, is_suit
from balatro_rl.state import (
    HAND_NAMES,
    RANK_ID,
    RANK_NOMINAL,
    Consumable,
    HandLevel,
    Joker,
    PlayingCard,
    Run,
)

# Base values and per-level increments (game.lua init_game_object hands).
HAND_BASE = {
    "Flush Five": (160, 16, 50, 3),
    "Flush House": (140, 14, 40, 4),
    "Five of a Kind": (120, 12, 35, 3),
    "Straight Flush": (100, 8, 40, 4),
    "Four of a Kind": (60, 7, 30, 3),
    "Full House": (40, 4, 25, 2),
    "Flush": (35, 4, 15, 2),
    "Straight": (30, 4, 30, 3),
    "Three of a Kind": (30, 3, 20, 2),
    "Two Pair": (20, 2, 20, 1),
    "Pair": (10, 2, 15, 1),
    "High Card": (5, 1, 10, 1),
}  # (s_chips, s_mult, l_chips, l_mult)

PLANET_HAND = {
    "c_mercury": "Pair",
    "c_venus": "Three of a Kind",
    "c_earth": "Full House",
    "c_mars": "Four of a Kind",
    "c_jupiter": "Flush",
    "c_saturn": "Straight",
    "c_uranus": "Two Pair",
    "c_neptune": "Straight Flush",
    "c_pluto": "High Card",
    "c_planet_x": "Five of a Kind",
    "c_ceres": "Flush House",
    "c_eris": "Flush Five",
}

SUIT_WORD = {"Heart": "H", "Diamond": "D", "Club": "C", "Spade": "S"}
RANK_WORD = {
    "2": "2",
    "3": "3",
    "4": "4",
    "5": "5",
    "6": "6",
    "7": "7",
    "8": "8",
    "9": "9",
    "10": "T",
    "Jack": "J",
    "Queen": "Q",
    "King": "K",
    "Ace": "A",
}

# Jokers that never change the score of the hand being played (economy,
# hand size, shop, end-of-round...). Listed so they don't raise warnings.
NO_SCORE_EFFECT = frozenset(
    [
        "j_credit_card",
        "j_marble",
        "j_8_ball",
        "j_chaos",
        "j_delayed_grat",
        "j_egg",
        "j_burglar",
        "j_sixth_sense",
        "j_faceless",
        "j_superposition",
        "j_riff_raff",
        "j_cloud_9",
        "j_rocket",
        "j_luchador",
        "j_gift",
        "j_turtle_bean",
        "j_to_the_moon",
        "j_hallucination",
        "j_juggler",
        "j_drunkard",
        "j_golden",
        "j_mail",
        "j_diet_cola",
        "j_trading",
        "j_mr_bones",
        "j_troubadour",
        "j_certificate",
        "j_ring_master",
        "j_merry_andy",
        "j_satellite",
        "j_cartomancer",
        "j_astronomer",
        "j_burnt",
        "j_invisible",
        "j_chicot",
        "j_perkeo",
        "j_seance",
        "j_vagabond",
        "j_dna",
        "j_todo_list",
        "j_matador",
        "j_ticket",
        "j_rough_gem",
        "j_business",
        "j_reserved_parking",
        "j_four_fingers",
        "j_shortcut",
        "j_smeared",
        "j_splash",
        "j_pareidolia",
        "j_oops",
        "j_hiker",
        "j_midas_mask",
    ]
)


# --------------------------------------------------------------------------
# Effect-text parsing (scaling jokers expose their live value only there)
# --------------------------------------------------------------------------

_NUM = r"(-?\d+(?:\.\d+)?)"
_RE_CUR_X = re.compile(r"Currently\s*X\s*" + _NUM)
_RE_CUR_MULT = re.compile(r"Currently\s*\+?\s*" + _NUM + r"\s*Mult")
_RE_CUR_CHIPS = re.compile(r"Currently\s*\+?\s*" + _NUM + r"\s*Chips?")
_RE_CUR_PLUS = re.compile(r"Currently\s*\+\s*" + _NUM)
_RE_CUR_ANY = re.compile(r"Currently\s*[X+$]?\s*" + _NUM)
_RE_SUIT = re.compile(r"\b(Heart|Diamond|Club|Spade)s?\b")
_RE_IDOL = re.compile(
    r"\b(2|3|4|5|6|7|8|9|10|Jack|Queen|King|Ace) of (Heart|Diamond|Club|Spade)s?\b"
)


def _f(m: re.Match | None) -> float | None:
    return float(m.group(1)) if m else None


# The tooltip rounds, but the game accumulates floats step by step
# (Constellation: 1 + 0.1 + 0.1 = 1.2000000000000002), and floor(chips*mult)
# can depend on the last bit. Rebuild the exact double: (start, step).
X_ACCUMULATE = {
    "j_constellation": (1.0, 0.1),
    "j_vampire": (1.0, 0.1),
    "j_obelisk": (1.0, 0.2),
    "j_ramen": (2.0, -0.01),
}


def _rebuild(x: float, start: float, step: float) -> float:
    n = round((x - start) / step)
    if n < 0 or n > 10000:
        return x
    v = start
    for _ in range(n):
        v = v + step
    return v


@lru_cache(maxsize=8192)
def _parse_joker_value_cached(key: str, effect: str) -> tuple:
    return tuple(_parse_joker_value(key, effect).items())


def parse_joker_value(key: str, effect: str) -> dict:
    """Live state of a joker parsed from its tooltip text. Missing -> {}.
    (A fresh dict each call: the scorer mutates it during `before`.)"""
    return dict(_parse_joker_value_cached(key, effect or ""))


def _parse_joker_value(key: str, effect: str) -> dict:
    e = effect or ""
    out: dict = {}
    if key in FIRST_NUMBER_JOKERS:
        # value is the first number: "X1.57 Mult, loses ..." / "+12 Mult -4 ..."
        m = re.search(r"[X+]\s*" + _NUM, e)
        if m:
            out[FIRST_NUMBER_JOKERS[key]] = float(m.group(1))
    elif key in X_TEXT_JOKERS:
        v = _f(_RE_CUR_X.search(e))
        if v is None:
            v = _f(_RE_CUR_ANY.search(e))
        if v is not None:
            out["x"] = v
    elif key in MULT_TEXT_JOKERS:
        v = _f(_RE_CUR_MULT.search(e))
        if v is None:
            v = _f(_RE_CUR_PLUS.search(e))
        if v is not None:
            out["mult"] = v
    elif key in CHIPS_TEXT_JOKERS:
        v = _f(_RE_CUR_CHIPS.search(e))
        if v is None:
            v = _f(_RE_CUR_PLUS.search(e))
        if v is None:
            v = _f(_RE_CUR_ANY.search(e))
        if v is not None:
            out["chips"] = v
    elif key == "j_ancient":
        m = _RE_SUIT.search(e)
        if m:
            out["suit"] = SUIT_WORD[m.group(1)]
    elif key == "j_idol":
        m = _RE_IDOL.search(e)
        if m:
            out["rank"] = RANK_WORD[m.group(1)]
            out["suit"] = SUIT_WORD[m.group(2)]
    elif key == "j_loyalty_card":
        if "Active" in e:
            out["active"] = True
        else:
            m = re.search(r"(\d+)\s*remaining", e)
            out["active"] = False
            if m:
                out["remaining"] = int(m.group(1))
    elif key == "j_yorick":
        m = re.search(r"\[(\d+)\]", e)
        if m:
            out["remaining"] = int(m.group(1))
    if key == "j_castle":
        m = _RE_SUIT.search(e)
        if m:
            out["suit"] = SUIT_WORD[m.group(1)]
    elif key == "j_drivers_license":
        v = _f(_RE_CUR_ANY.search(e))
        if v is not None:
            out["tally"] = v
    if "x" in out:
        if key in X_ACCUMULATE:
            out["x"] = _rebuild(out["x"], *X_ACCUMULATE[key])
        elif key == "j_steel_joker":  # 1 + 0.2 * steel_tally, computed fresh
            out["x"] = 1 + 0.2 * round((out["x"] - 1) / 0.2)
    return out


FIRST_NUMBER_JOKERS = {"j_ramen": "x", "j_popcorn": "mult", "j_ice_cream": "chips"}
X_TEXT_JOKERS = frozenset(
    [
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
    ]
)
MULT_TEXT_JOKERS = frozenset(
    [
        "j_ceremonial",
        "j_ride_the_bus",
        "j_trousers",
        "j_green_joker",
        "j_red_card",
        "j_flash",
        "j_popcorn",
        "j_swashbuckler",
        "j_fortune_teller",
        "j_erosion",
    ]
)
CHIPS_TEXT_JOKERS = frozenset(
    ["j_runner", "j_square", "j_wee", "j_ice_cream", "j_castle", "j_stone"]
)
# Defaults when text parsing fails (initial config values).
_TEXT_DEFAULTS = {
    "j_popcorn": {"mult": 20},
    "j_ice_cream": {"chips": 100},
    "j_ramen": {"x": 2.0},
}


# --------------------------------------------------------------------------
# Runtime objects
# --------------------------------------------------------------------------


@dataclass
class CardRT:
    """Mutable copy of a playing card for one scoring run."""

    idx: int  # index in played list (play) or held list (hand)
    rank: str | None
    suit: str | None
    enhancement: str | None
    edition: str | None
    seal: str | None
    debuff: bool
    extra_chips: float
    vampired: bool = False
    lucky_trigger: float = 0.0  # weight of a lucky trigger this pass

    @staticmethod
    def of(i: int, c: PlayingCard) -> CardRT:
        return CardRT(
            i, c.rank, c.suit, c.enhancement, c.edition, c.seal, c.debuff, c.extra_chips
        )

    def as_card(self) -> PlayingCard:
        return PlayingCard(
            id=self.idx,
            rank=self.rank,
            suit=self.suit,
            enhancement=self.enhancement,
            edition=self.edition,
            seal=self.seal,
            debuff=self.debuff,
            extra_chips=int(self.extra_chips),
        )

    @property
    def is_stone(self) -> bool:
        return self.enhancement == "STONE"

    @property
    def rid(self) -> int:
        if self.is_stone:
            return -1
        return RANK_ID.get(self.rank, 0) if self.rank else 0

    @property
    def nominal(self) -> int:
        return RANK_NOMINAL.get(self.rank, 0) if self.rank else 0


@dataclass
class JokerRT:
    pos: int
    key: str
    edition: str | None
    debuff: bool
    sell: int
    v: dict  # parsed live values, mutated by `before`
    rarity: int
    blueprint_compat: bool


@dataclass
class ScoreResult:
    hand_name: str
    scoring: list[int]  # indices into played list
    exp: float
    min: int
    max: int
    exact: bool  # deterministic and fully modelled
    debuffed: bool = False  # "Not Allowed" (Psychic/Eye/Mouth)
    chips: float = 0.0  # final chips/mult of the `exp` run
    mult: float = 0.0
    random: bool = False
    warnings: list[str] = field(default_factory=list)

    @property
    def value(self) -> int:
        """The exact score when `exact`, else floor(expected)."""
        return self.min if self.exact else int(self.exp)


@dataclass
class ScoreInput:
    played: list[PlayingCard]
    held: list[PlayingCard]
    jokers: list[Joker]
    hands: dict[str, HandLevel]
    joker_limit: int = 5
    consumables: list[Consumable] = field(default_factory=list)
    used_vouchers: frozenset[str] = frozenset()
    boss: str | None = None  # active (not disabled) boss blind name
    money: int = 0
    hands_left: int = 1  # BEFORE this play (the game decrements first)
    discards_left: int = 0
    deck_size: int = 0  # cards remaining in G.deck
    deck_name: str | None = None
    hook_discard: list[PlayingCard] | None = None  # The Hook's 2 discarded cards

    @staticmethod
    def from_run(run: Run, played_idx: list[int]) -> ScoreInput:
        sel = set(played_idx)
        boss = run.boss_name
        if boss is not None and run.has_joker("j_chicot"):
            boss = None
        return ScoreInput(
            played=[run.hand[i] for i in sorted(sel)],
            held=[c for i, c in enumerate(run.hand) if i not in sel],
            jokers=list(run.jokers),
            hands=run.hands,
            joker_limit=run.joker_limit,
            consumables=list(run.consumables),
            used_vouchers=run.used_vouchers,
            boss=boss,
            money=run.money,
            hands_left=run.round.hands_left,
            discards_left=run.round.discards_left,
            deck_size=run.deck_size,
            deck_name=run.deck_name,
        )


# --------------------------------------------------------------------------
# The scorer
# --------------------------------------------------------------------------


class _Scorer:
    def __init__(self, inp: ScoreInput, mode: str):
        self.inp = inp
        self.mode = mode  # 'min' | 'max' | 'exp'
        self.random = False
        self.warnings: list[str] = []
        self.chips = 0.0
        self.mult = 0.0
        self.dollar_buffer = 0.0
        active = [j for j in inp.jokers if not j.debuff]
        keys = [j.key for j in active]
        self.rules = HandRules.from_joker_keys(keys)
        self.pareidolia = "j_pareidolia" in keys
        self.n_oops = keys.count("j_oops")
        self.jokers: list[JokerRT] = []
        for i, j in enumerate(inp.jokers):
            info = JOKERS.get(j.key)
            v = parse_joker_value(j.key, j.effect)
            if not v and j.key in _TEXT_DEFAULTS:
                v = dict(_TEXT_DEFAULTS[j.key])
            self.jokers.append(
                JokerRT(
                    pos=i,
                    key=j.key,
                    edition=j.edition,
                    debuff=j.debuff,
                    sell=j.sell,
                    v=v,
                    rarity=info.rarity if info else 0,
                    blueprint_compat=info.blueprint_compat if info else False,
                )
            )

    # ---- randomness ---------------------------------------------------
    def chance(self, num: float, den: float) -> float:
        """Weight of a probabilistic trigger (SMODS.pseudorandom_probability)."""
        p = min(1.0, num * (2**self.n_oops) / den)
        if p >= 1.0:
            return 1.0
        self.random = True
        if self.mode == "min":
            return 0.0
        if self.mode == "max":
            return 1.0
        return p

    # ---- effect application (SMODS.calculate_effect key order) ---------
    def apply(self, eff: dict | None, w: float = 1.0) -> bool:
        if not eff:
            return False
        calculated = False
        if "chips" in eff:
            self.chips = self.chips + eff["chips"] * w
            calculated = True
        if "mult" in eff:
            self.mult = self.mult + eff["mult"] * w
            calculated = True
        if "xchips" in eff:
            x = 1 + (eff["xchips"] - 1) * w
            if x != 1:
                self.chips = self.chips + self.chips * (x - 1)
            calculated = True
        if "xmult" in eff:
            x = 1 + (eff["xmult"] - 1) * w
            if x != 1:
                self.mult = self.mult + self.mult * (x - 1)
            calculated = True
        if "dollars" in eff:
            self.dollar_buffer += eff["dollars"] * w
            calculated = True
        if "msg" in eff:
            calculated = True
        return calculated

    # ---- joker helpers -------------------------------------------------
    def resolve(self, jr: JokerRT, depth: int = 0) -> tuple[JokerRT, bool] | None:
        """Follow Blueprint/Brainstorm to the joker whose ability is used.
        Returns (effective joker, via_blueprint) or None."""
        if jr.key not in ("j_blueprint", "j_brainstorm"):
            return jr, depth > 0
        if depth + 1 > len(self.jokers):
            return None
        if jr.key == "j_blueprint":
            tgt = self.jokers[jr.pos + 1] if jr.pos + 1 < len(self.jokers) else None
        else:
            tgt = self.jokers[0] if self.jokers else None
        if tgt is None or tgt is jr or tgt.debuff or not tgt.blueprint_compat:
            return None
        return self.resolve(tgt, depth + 1)

    def active_jokers(self):
        """(position joker, effective joker, via_blueprint) for non-debuffed
        jokers. Positions never change during a play, so resolve once."""
        act = getattr(self, "_active", None)
        if act is None:
            act = []
            for jr in self.jokers:
                if jr.debuff:
                    continue
                r = self.resolve(jr)
                if r is not None:
                    act.append((jr, r[0], r[1]))
            self._active = act
        return act

    def is_face(self, c: CardRT) -> bool:
        if c.debuff:
            return False
        if self.pareidolia:
            return True
        return c.rid > 0 and c.rank in ("J", "Q", "K")

    def suit_is(self, c: CardRT, suit: str) -> bool:
        """Card:is_suit(suit) (not flush_calc): debuffed cards have no suit."""
        if c.debuff or c.enhancement == "STONE":
            return False
        if c.enhancement == "WILD":
            return True
        if (
            self.rules.smeared
            and c.suit is not None
            and (c.suit in "HD") == (suit in "HD")
        ):
            return True
        return c.suit == suit

    # ---- main ----------------------------------------------------------
    def run(self) -> ScoreResult:
        inp = self.inp
        played = [CardRT.of(i, c) for i, c in enumerate(inp.played)]
        held = [CardRT.of(i, c) for i, c in enumerate(inp.held)]
        ev = evaluate(inp.played, self.rules)
        name = ev.name
        scoring = [played[i] for i in ev.scoring]
        self.ev = ev
        self.scoring = scoring
        self.played = played
        self.held = held
        self.hands_left = inp.hands_left - 1  # ease_hands_played(-1) already ran
        hl = inp.hands.get(name)
        if hl is None:
            s_c, s_m, _, _ = HAND_BASE[name]
            hl = HandLevel(s_c, s_m, 1, 0, 0)
        hand_chips, hand_mult = float(hl.chips), float(hl.mult)
        played_count = hl.played + 1  # incremented at the top of evaluate_play
        played_round = hl.played_this_round + 1

        for jr in self.jokers:
            if jr.key not in JOKER_KNOWN and not jr.debuff:
                self.warnings.append(f"unknown joker {jr.key}")

        # --- 2. blind.debuff_hand ---
        boss = inp.boss
        debuffed = False
        if (
            boss == "The Psychic"
            and len(played) < 5
            or boss == "The Eye"
            and hl.played_this_round > 0
        ):
            debuffed = True
        elif boss == "The Mouth":
            other = [
                h for h, v in inp.hands.items() if v.played_this_round > 0 and h != name
            ]
            if other:
                debuffed = True
        elif boss == "The Arm" and hl.level > 1:
            _, _, l_c, l_m = HAND_BASE[name]
            hand_chips -= l_c
            hand_mult -= l_m
        money = float(inp.money)
        if boss == "The Tooth":
            money -= len(played)
        if debuffed:
            return self._result(name, ev, debuffed=True)

        # --- 2b. The Hook discarded 2 held cards before scoring ---
        if inp.hook_discard:
            self.hook_effects(inp.hook_discard)

        # --- 3. before ---
        self.money = money
        self.played_count = played_count
        self.played_round = played_round
        self.name = name
        for jr, eff, bp in self.active_jokers():
            fn = BEFORE.get(eff.key)
            if fn is None:
                continue
            lvl = fn(self, eff, bp)
            if lvl:  # Space Joker: weight of a level-up
                _, _, l_c, l_m = HAND_BASE[name]
                hand_chips += l_c * lvl
                hand_mult += l_m * lvl

        # --- 4. base + Flint ---
        self.chips, self.mult = hand_chips, hand_mult
        if boss == "The Flint":
            self.mult = max(math.floor(self.mult * 0.5 + 0.5), 1)
            self.chips = max(math.floor(self.chips * 0.5 + 0.5), 0)

        # --- 5. played cards, then held cards ---
        scoring_set = {c.idx for c in scoring}
        for c in played:
            if c.idx not in scoring_set:
                continue  # 'unscored': nothing in vanilla reacts
            if c.debuff:
                continue
            self.score_card(c, "play")
        for c in held:
            if c.debuff:
                continue  # eval_card returns {} -> only "debuffed" messages
            self.score_card(c, "hand")

        # --- 6. jokers, consumables, vouchers ---
        for jr in self.jokers:
            if not jr.debuff:
                if jr.edition == "FOIL":
                    self.apply({"chips": 50})
                elif jr.edition == "HOLO":
                    self.apply({"mult": 10})
                r = self.resolve(jr)
                if r is not None:
                    fn = MAIN.get(r[0].key)
                    if fn is not None:
                        self.apply(fn(self, r[0], r[1]))
            # other_joker: evaluated even when `jr` itself is debuffed
            if jr.rarity == 2:
                for other, eff, _bp in self.active_jokers():
                    if eff.key == "j_baseball" and other is not jr:
                        self.apply({"xmult": 1.5})
            if not jr.debuff and jr.edition == "POLYCHROME":
                self.apply({"xmult": 1.5})
        if "v_observatory" in inp.used_vouchers:
            for cons in inp.consumables:
                if cons.set == "PLANET" and PLANET_HAND.get(cons.key) == name:
                    self.apply({"xmult": 1.5})

        # --- 7. deck final step ---
        if inp.deck_name == "PLASMA":
            tot = self.chips + self.mult
            self.chips = math.floor(tot / 2)
            self.mult = math.floor(tot / 2)
        return self._result(name, ev)

    def hook_effects(self, cards: list[PlayingCard]) -> None:
        """context.discard / pre_discard joker updates (card.lua ~3155)."""
        for jr in self.jokers:
            if jr.debuff:
                continue
            for c in cards:
                live = not c.debuff
                if jr.key == "j_ramen":
                    jr.v["x"] = jr.v.get("x", 2.0) - 0.01
                elif (
                    jr.key == "j_castle"
                    and live
                    and is_suit(c, jr.v.get("suit", "?"), self.rules.smeared)
                ):
                    jr.v["chips"] = jr.v.get("chips", 0) + 3
                elif jr.key == "j_hit_the_road" and live and card_id(c) == 11:
                    jr.v["x"] = jr.v.get("x", 1.0) + 0.5
                elif jr.key == "j_yorick" and "remaining" in jr.v:
                    jr.v["remaining"] -= 1
                    if jr.v["remaining"] <= 0:
                        jr.v["remaining"] = 23
                        jr.v["x"] = jr.v.get("x", 1.0) + 1
            if jr.key == "j_green_joker" and cards:
                jr.v["mult"] = max(0, jr.v.get("mult", 0) - 1)

    def _result(self, name: str, ev: HandEval, debuffed: bool = False) -> ScoreResult:
        score = 0 if debuffed else math.floor(self.chips * self.mult)
        return ScoreResult(
            hand_name=name,
            scoring=list(ev.scoring),
            exp=score,
            min=score,
            max=score,
            exact=not self.random and not self.warnings,
            debuffed=debuffed,
            chips=self.chips,
            mult=self.mult,
            random=self.random,
            warnings=self.warnings,
        )

    # ---- per card (SMODS.score_card) ------------------------------------
    def card_pass(self, c: CardRT, area: str) -> bool:
        calc = False
        c.lucky_trigger = 0.0
        if area == "play":
            # playing_card table: chips, mult, x_mult, p_dollars
            chips = c.extra_chips if c.is_stone else c.nominal + c.extra_chips
            eff: dict = {}
            if chips != 0:
                eff["chips"] = chips
            if c.enhancement == "MULT":
                eff["mult"] = 4
            if c.enhancement == "GLASS":
                eff["xmult"] = 2
            calc |= self.apply(eff)
            if c.enhancement == "LUCKY":
                w = self.chance(1, 5)
                if w > 0:
                    self.apply({"mult": 20}, w)
                w2 = self.chance(1, 15)
                if w2 > 0:
                    self.apply({"dollars": 20}, w2)
                c.lucky_trigger = 1 - (1 - w) * (1 - w2)
            if c.seal == "GOLD":
                calc |= self.apply({"dollars": 3})
            if c.edition == "FOIL":
                calc |= self.apply({"chips": 50})
            elif c.edition == "HOLO":
                calc |= self.apply({"mult": 10})
            elif c.edition == "POLYCHROME":
                calc |= self.apply({"xmult": 1.5})
        else:
            if c.enhancement == "STEEL":
                calc |= self.apply({"xmult": 1.5})
        for jr, eff, bp in self.active_jokers():
            fn = INDIVIDUAL.get(eff.key)
            if fn is None:
                continue
            r = fn(self, eff, c, area, bp)
            if r:
                w = r.pop("_w", 1.0)
                calc |= self.apply(r, w)
        return calc

    def reps(self, c: CardRT, area: str) -> int:
        n = 1 if c.seal == "RED" else 0
        for jr, eff, bp in self.active_jokers():
            fn = REPETITION.get(eff.key)
            if fn is not None:
                n += fn(self, eff, c, area, bp)
        return n

    def score_card(self, c: CardRT, area: str) -> None:
        if not self.card_pass(c, area):
            return
        for _ in range(self.reps(c, area)):
            self.card_pass(c, area)


# --------------------------------------------------------------------------
# Joker tables. Signature conventions:
#   BEFORE[key](sc, j, bp) -> level-up weight (Space Joker) or None
#   INDIVIDUAL[key](sc, j, card, area, bp) -> effect dict (optional "_w")
#   REPETITION[key](sc, j, card, area, bp) -> int
#   MAIN[key](sc, j, bp) -> effect dict
# `j` is the joker whose ability runs (after Blueprint resolution); `bp` is
# True when it runs as a copy (scaling branches check `not context.blueprint`).
# --------------------------------------------------------------------------

BEFORE: dict = {}
INDIVIDUAL: dict = {}
REPETITION: dict = {}
MAIN: dict = {}


def _before(key):
    def deco(fn):
        BEFORE[key] = fn
        return fn

    return deco


def _indiv(*keys):
    def deco(fn):
        for k in keys:
            INDIVIDUAL[k] = fn
        return fn

    return deco


def _rep(key):
    def deco(fn):
        REPETITION[key] = fn
        return fn

    return deco


def _main(*keys):
    def deco(fn):
        for k in keys:
            MAIN[k] = fn
        return fn

    return deco


# ---- before ----------------------------------------------------------------


@_before("j_space")
def _b_space(sc, j, bp):
    return sc.chance(1, 4)


@_before("j_trousers")
def _b_trousers(sc, j, bp):
    if not bp and ("Two Pair" in sc.ev or "Full House" in sc.ev):
        j.v["mult"] = j.v.get("mult", 0) + 2


@_before("j_square")
def _b_square(sc, j, bp):
    if not bp and len(sc.played) == 4:
        j.v["chips"] = j.v.get("chips", 0) + 4


@_before("j_runner")
def _b_runner(sc, j, bp):
    if not bp and "Straight" in sc.ev:
        j.v["chips"] = j.v.get("chips", 0) + 15


@_before("j_midas_mask")
def _b_midas(sc, j, bp):
    if bp:
        return
    for c in sc.scoring:
        if sc.is_face(c):
            # set_ability(m_gold): drops the old enhancement's bonus chips
            if c.enhancement == "BONUS":
                c.extra_chips -= 30
            elif c.enhancement == "STONE":
                c.extra_chips -= 50
            c.enhancement = "GOLD"


@_before("j_vampire")
def _b_vampire(sc, j, bp):
    if bp:
        return
    n = 0
    for c in sc.scoring:
        if c.enhancement is not None and not c.debuff and not c.vampired:
            c.vampired = True
            if c.enhancement == "BONUS":
                c.extra_chips -= 30
            elif c.enhancement == "STONE":
                c.extra_chips -= 50
            c.enhancement = None
            n += 1
    if n:
        j.v["x"] = j.v.get("x", 1.0) + 0.1 * n


@_before("j_ride_the_bus")
def _b_bus(sc, j, bp):
    if bp:
        return
    if any(sc.is_face(c) for c in sc.scoring):
        j.v["mult"] = 0
    else:
        j.v["mult"] = j.v.get("mult", 0) + 1


@_before("j_obelisk")
def _b_obelisk(sc, j, bp):
    if bp:
        return
    reset = True
    for h, v in sc.inp.hands.items():
        if h != sc.name and v.played >= sc.played_count:
            reset = False
    if reset:
        j.v["x"] = 1.0
    else:
        j.v["x"] = j.v.get("x", 1.0) + 0.2


@_before("j_green_joker")
def _b_green(sc, j, bp):
    if not bp:
        j.v["mult"] = j.v.get("mult", 0) + 1


@_before("j_todo_list")
def _b_todo(sc, j, bp):
    m = re.search(r"poker hand is a ([A-Za-z ]+?)(?:,|$)", sc.inp.jokers[j.pos].effect)
    if m and m.group(1).strip() == sc.name:
        sc.dollar_buffer += 4


# ---- individual (per scored / held card) ------------------------------------


_SUIT_MULT = {
    "j_greedy_joker": "D",
    "j_lusty_joker": "H",
    "j_wrathful_joker": "S",
    "j_gluttenous_joker": "C",
}


@_indiv(*_SUIT_MULT)
def _i_suit_mult(sc, j, c, area, bp):
    if area == "play" and sc.suit_is(c, _SUIT_MULT[j.key]):
        return {"mult": 3}


@_indiv("j_scary_face")
def _i_scary(sc, j, c, area, bp):
    if area == "play" and sc.is_face(c):
        return {"chips": 30}


@_indiv("j_smiley")
def _i_smiley(sc, j, c, area, bp):
    if area == "play" and sc.is_face(c):
        return {"mult": 5}


@_indiv("j_scholar")
def _i_scholar(sc, j, c, area, bp):
    if area == "play" and c.rid == 14:
        return {"chips": 20, "mult": 4}


@_indiv("j_walkie_talkie")
def _i_walkie(sc, j, c, area, bp):
    if area == "play" and c.rid in (10, 4):
        return {"chips": 10, "mult": 4}


@_indiv("j_fibonacci")
def _i_fib(sc, j, c, area, bp):
    if area == "play" and c.rid in (2, 3, 5, 8, 14):
        return {"mult": 8}


@_indiv("j_even_steven")
def _i_even(sc, j, c, area, bp):
    if area == "play" and 0 <= c.rid <= 10 and c.rid % 2 == 0:
        return {"mult": 4}


@_indiv("j_odd_todd")
def _i_odd(sc, j, c, area, bp):
    if area == "play" and ((0 <= c.rid <= 10 and c.rid % 2 == 1) or c.rid == 14):
        return {"chips": 31}


@_indiv("j_onyx_agate")
def _i_onyx(sc, j, c, area, bp):
    if area == "play" and sc.suit_is(c, "C"):
        return {"mult": 7}


@_indiv("j_arrowhead")
def _i_arrow(sc, j, c, area, bp):
    if area == "play" and sc.suit_is(c, "S"):
        return {"chips": 50}


@_indiv("j_rough_gem")
def _i_gem(sc, j, c, area, bp):
    if area == "play" and sc.suit_is(c, "D"):
        return {"dollars": 1}


@_indiv("j_bloodstone")
def _i_blood(sc, j, c, area, bp):
    if area == "play" and sc.suit_is(c, "H"):
        w = sc.chance(1, 2)
        if w > 0:
            return {"xmult": 1.5, "_w": w}


@_indiv("j_ancient")
def _i_ancient(sc, j, c, area, bp):
    s = j.v.get("suit")
    if s is None:
        sc.warnings.append("ancient suit unparsed")
        return None
    if area == "play" and sc.suit_is(c, s):
        return {"xmult": 1.5}


@_indiv("j_idol")
def _i_idol(sc, j, c, area, bp):
    r, s = j.v.get("rank"), j.v.get("suit")
    if r is None:
        sc.warnings.append("idol card unparsed")
        return None
    from balatro_rl.state import RANK_ID

    if area == "play" and c.rid == RANK_ID[r] and sc.suit_is(c, s):
        return {"xmult": 2}


@_indiv("j_triboulet")
def _i_tribou(sc, j, c, area, bp):
    if area == "play" and c.rid in (12, 13):
        return {"xmult": 2}


@_indiv("j_photograph")
def _i_photo(sc, j, c, area, bp):
    if area != "play":
        return None
    first = next((x for x in sc.scoring if sc.is_face(x)), None)
    if first is c:
        return {"xmult": 2}


@_indiv("j_hiker")
def _i_hiker(sc, j, c, area, bp):
    if area == "play":
        c.extra_chips += 5  # perma_bonus: counts on this card's retriggers
        return {"msg": True}


@_indiv("j_wee")
def _i_wee(sc, j, c, area, bp):
    if area == "play" and c.rid == 2 and not bp:
        j.v["chips"] = j.v.get("chips", 0) + 8
        return {"msg": True}


@_indiv("j_lucky_cat")
def _i_lucky_cat(sc, j, c, area, bp):
    if area == "play" and c.lucky_trigger > 0 and not bp:
        j.v["x"] = j.v.get("x", 1.0) + 0.25 * c.lucky_trigger
        return {"msg": True}


@_indiv("j_ticket")
def _i_ticket(sc, j, c, area, bp):
    if area == "play" and c.enhancement == "GOLD":
        return {"dollars": 4}


@_indiv("j_business")
def _i_business(sc, j, c, area, bp):
    if area == "play" and sc.is_face(c):
        w = sc.chance(1, 2)
        if w > 0:
            return {"dollars": 2, "_w": w}


@_indiv("j_8_ball")
def _i_8ball(sc, j, c, area, bp):
    return None  # creates a tarot; no score effect


@_indiv("j_shoot_the_moon")
def _i_moon(sc, j, c, area, bp):
    if area == "hand" and c.rid == 12:
        return {"mult": 13}


@_indiv("j_baron")
def _i_baron(sc, j, c, area, bp):
    if area == "hand" and c.rid == 13:
        return {"xmult": 1.5}


@_indiv("j_reserved_parking")
def _i_parking(sc, j, c, area, bp):
    if area == "hand" and sc.is_face(c):
        w = sc.chance(1, 2)
        if w > 0:
            return {"dollars": 1, "_w": w}


@_indiv("j_raised_fist")
def _i_fist(sc, j, c, area, bp):
    if area != "hand":
        return None
    temp_mult, temp_id, chosen = 15, 15, None
    for x in sc.held:
        if x.is_stone:
            continue
        bid = x.rid
        if temp_id >= bid:
            temp_mult, temp_id, chosen = x.nominal, bid, x
    if chosen is c:
        return {"mult": 2 * temp_mult}


# ---- repetitions ---------------------------------------------------------------


@_rep("j_sock_and_buskin")
def _r_sock(sc, j, c, area, bp):
    return 1 if area == "play" and sc.is_face(c) else 0


@_rep("j_hanging_chad")
def _r_chad(sc, j, c, area, bp):
    return 2 if area == "play" and sc.scoring and sc.scoring[0] is c else 0


@_rep("j_dusk")
def _r_dusk(sc, j, c, area, bp):
    return 1 if area == "play" and sc.hands_left == 0 else 0


@_rep("j_selzer")
def _r_seltzer(sc, j, c, area, bp):
    return 1 if area == "play" else 0


@_rep("j_hack")
def _r_hack(sc, j, c, area, bp):
    return 1 if area == "play" and c.rid in (2, 3, 4, 5) else 0


@_rep("j_mime")
def _r_mime(sc, j, c, area, bp):
    return 1 if area == "hand" else 0


# ---- joker_main -----------------------------------------------------------------

_TYPE_MULT = {
    "j_jolly": ("Pair", 8),
    "j_zany": ("Three of a Kind", 12),
    "j_mad": ("Two Pair", 10),
    "j_crazy": ("Straight", 12),
    "j_droll": ("Flush", 10),
}
_TYPE_CHIPS = {
    "j_sly": ("Pair", 50),
    "j_wily": ("Three of a Kind", 100),
    "j_clever": ("Two Pair", 80),
    "j_devious": ("Straight", 100),
    "j_crafty": ("Flush", 80),
}
_TYPE_X = {
    "j_duo": ("Pair", 2),
    "j_trio": ("Three of a Kind", 3),
    "j_family": ("Four of a Kind", 4),
    "j_order": ("Straight", 3),
    "j_tribe": ("Flush", 2),
}


@_main(*_TYPE_MULT)
def _m_type_mult(sc, j, bp):
    h, m = _TYPE_MULT[j.key]
    if h in sc.ev:
        return {"mult": m}


@_main(*_TYPE_CHIPS)
def _m_type_chips(sc, j, bp):
    h, m = _TYPE_CHIPS[j.key]
    if h in sc.ev:
        return {"chips": m}


@_main(*_TYPE_X)
def _m_type_x(sc, j, bp):
    h, x = _TYPE_X[j.key]
    if h in sc.ev:
        return {"xmult": x}


@_main(*X_TEXT_JOKERS, "j_ramen")
def _m_text_x(sc, j, bp):
    x = j.v.get("x")
    if x is None:
        sc.warnings.append(f"{j.key} value unparsed")
        return None
    if j.key == "j_steel_joker" or j.key == "j_stencil":
        return {"xmult": x} if x != 1 else None
    if x > 1:
        return {"xmult": x}


@_main(*MULT_TEXT_JOKERS, "j_popcorn")
def _m_text_mult(sc, j, bp):
    m = j.v.get("mult")
    if m is None:
        sc.warnings.append(f"{j.key} value unparsed")
        return None
    if m > 0:
        return {"mult": m}


@_main(*CHIPS_TEXT_JOKERS, "j_ice_cream")
def _m_text_chips(sc, j, bp):
    ch = j.v.get("chips")
    if ch is None:
        sc.warnings.append(f"{j.key} value unparsed")
        return None
    if j.key in ("j_wee", "j_square", "j_runner", "j_ice_cream"):
        return {"chips": ch}  # these return even when 0
    if ch > 0:
        return {"chips": ch}


@_main("j_joker")
def _m_joker(sc, j, bp):
    return {"mult": 4}


@_main("j_half")
def _m_half(sc, j, bp):
    if len(sc.played) <= 3:
        return {"mult": 20}


@_main("j_abstract")
def _m_abstract(sc, j, bp):
    return {"mult": 3 * len(sc.jokers)}


@_main("j_acrobat")
def _m_acrobat(sc, j, bp):
    if sc.hands_left == 0:
        return {"xmult": 3}


@_main("j_mystic_summit")
def _m_summit(sc, j, bp):
    if sc.inp.discards_left == 0:
        return {"mult": 15}


@_main("j_misprint")
def _m_misprint(sc, j, bp):
    sc.random = True
    v = {"min": 0, "max": 23, "exp": 11.5}[sc.mode]
    return {"mult": v}


@_main("j_banner")
def _m_banner(sc, j, bp):
    if sc.inp.discards_left > 0:
        return {"chips": 30 * sc.inp.discards_left}


@_main("j_stuntman")
def _m_stuntman(sc, j, bp):
    return {"chips": 250}


@_main("j_supernova")
def _m_supernova(sc, j, bp):
    return {"mult": sc.played_count}


@_main("j_blue_joker")
def _m_blue(sc, j, bp):
    if sc.inp.deck_size > 0:
        return {"chips": 2 * sc.inp.deck_size}


@_main("j_bull")
def _m_bull(sc, j, bp):
    d = sc.money + sc.dollar_buffer
    if d > 0:
        return {"chips": 2 * max(0, d)}


@_main("j_bootstraps")
def _m_bootstraps(sc, j, bp):
    n = math.floor((sc.money + sc.dollar_buffer) / 5)
    if n >= 1:
        return {"mult": 2 * n}


@_main("j_drivers_license")
def _m_drivers(sc, j, bp):
    t = j.v.get("tally")
    if t is None:
        sc.warnings.append("drivers license unparsed")
        return None
    if t >= 16:
        return {"xmult": 3}


@_main("j_blackboard")
def _m_blackboard(sc, j, bp):
    ok = all(
        is_suit(c.as_card(), "C", sc.rules.smeared, flush_calc=True)
        or is_suit(c.as_card(), "S", sc.rules.smeared, flush_calc=True)
        for c in sc.held
    )
    if ok:
        return {"xmult": 3}


@_main("j_gros_michel")
def _m_gros(sc, j, bp):
    return {"mult": 15}


@_main("j_cavendish")
def _m_cavendish(sc, j, bp):
    return {"xmult": 3}


@_main("j_card_sharp")
def _m_sharp(sc, j, bp):
    if sc.played_round > 1:
        return {"xmult": 3}


@_main("j_loyalty_card")
def _m_loyalty(sc, j, bp):
    if j.v.get("active"):
        return {"xmult": 4}


@_main("j_flower_pot")
def _m_flower(sc, j, bp):
    suits = {"H": 0, "D": 0, "S": 0, "C": 0}
    cards = [c.as_card() for c in sc.scoring]
    sm = sc.rules.smeared
    for c in cards:
        if not c.is_wild:
            for s in ("H", "D", "S", "C"):
                if is_suit(c, s, sm, flush_calc=True) and suits[s] == 0:
                    suits[s] += 1
                    break
    for c in cards:
        if c.is_wild:
            for s in ("H", "D", "S", "C"):
                if is_suit(c, s, sm) and suits[s] == 0:
                    suits[s] += 1
                    break
    if all(v > 0 for v in suits.values()):
        return {"xmult": 3}


@_main("j_seeing_double")
def _m_seeing_double(sc, j, bp):
    if seeing_double_check([c.as_card() for c in sc.scoring], "C", sc.rules.smeared):
        return {"xmult": 2}


def seeing_double_check(hand: list[PlayingCard], suit: str, smeared: bool) -> bool:
    """SMODS.seeing_double_check (utils.lua 2807)."""
    tally = {s: 0 for s in ("S", "H", "C", "D")}
    for c in hand:
        if not (c.is_wild):
            for s in tally:
                if is_suit(c, s, smeared):
                    tally[s] += 1
    for c in hand:
        if c.is_wild:
            if is_suit(c, suit, smeared) and tally[suit] == 0:
                tally[suit] = 1
            else:
                for s in tally:
                    if is_suit(c, s, smeared) and tally[s] == 0:
                        tally[s] = 1
    return tally[suit] > 0 and any(v > 0 for s, v in tally.items() if s != suit)


JOKER_KNOWN = (
    frozenset(MAIN)
    | frozenset(INDIVIDUAL)
    | frozenset(REPETITION)
    | frozenset(BEFORE)
    | NO_SCORE_EFFECT
    | {"j_blueprint", "j_brainstorm", "j_baseball"}
)


# --------------------------------------------------------------------------
# Public API
# --------------------------------------------------------------------------


_HOOK_SENSITIVE = frozenset(
    [
        "j_baron",
        "j_shoot_the_moon",
        "j_raised_fist",
        "j_blackboard",
        "j_reserved_parking",
        "j_ramen",
        "j_castle",
        "j_hit_the_road",
        "j_green_joker",
        "j_yorick",
        "j_mime",
    ]
)


def score_play(inp: ScoreInput) -> ScoreResult:
    """Score one play. Returns exact score (min==max) for deterministic hands.

    The Hook discards 2 random held cards before scoring: if anything held
    matters, every pair is enumerated (uniformly likely) and aggregated."""
    if inp.boss == "The Hook" and inp.held and inp.hook_discard is None:
        keys = {j.key for j in inp.jokers if not j.debuff}
        steel = any(c.enhancement == "STEEL" for c in inp.held)
        if steel or keys & _HOOK_SENSITIVE:
            from itertools import combinations

            k = min(2, len(inp.held))
            outs = []
            for combo in combinations(range(len(inp.held)), k):
                gone = [inp.held[i] for i in combo]
                rest = [c for i, c in enumerate(inp.held) if i not in combo]
                outs.append(score_play(replace(inp, held=rest, hook_discard=gone)))
            lo_, hi_ = min(o.min for o in outs), max(o.max for o in outs)
            ex = sum(o.exp for o in outs) / len(outs)
            r0 = outs[0]
            same = lo_ == hi_ and all(o.exact for o in outs)
            return replace(
                r0,
                exp=ex,
                min=lo_,
                max=hi_,
                exact=same,
                random=not same,
            )
    lo = _Scorer(inp, "min").run()
    if not lo.random:
        return lo
    hi = _Scorer(inp, "max").run()
    ex = _Scorer(inp, "exp").run()
    return replace(
        ex,
        min=lo.min,
        max=hi.max,
        exact=False,
        random=True,
        warnings=lo.warnings,
    )


def score_run(run: Run, played_idx: list[int]) -> ScoreResult:
    return score_play(ScoreInput.from_run(run, played_idx))


def best_play(
    run: Run, max_size: int | None = None, key: str = "exp"
) -> tuple[tuple[int, ...], ScoreResult]:
    """Brute-force the best-scoring subset of the hand (by `key`)."""
    from balatro_rl.poker import all_subsets

    known = [i for i, c in enumerate(run.hand) if c.known]
    forced = [i for i, c in enumerate(run.hand) if c.forced]
    best: tuple[tuple[int, ...], ScoreResult] | None = None
    limit = max_size or run.highlighted_limit
    for sub in all_subsets(len(known), limit):
        idx = tuple(sorted({known[i] for i in sub} | set(forced)))
        if len(idx) > limit:
            continue
        r = score_run(run, list(idx))
        val = getattr(r, key)
        if best is None or val > getattr(best[1], key):
            best = (idx, r)
    if best is None:  # every card hidden: play the first card
        idx = (0,)
        best = (idx, score_run(run, list(idx)))
    return best


__all__ = [
    "HAND_NAMES",
    "ScoreInput",
    "ScoreResult",
    "best_play",
    "card_id",
    "parse_joker_value",
    "score_play",
    "score_run",
]
