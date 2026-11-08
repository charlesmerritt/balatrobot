"""Tarot / Spectral / Planet use rules: whether to use a consumable, on which
hand cards, and a heuristic value (same units as shop.Valuer values).

Targets are hand indices (0-based). Rules (standard white-stake play):
- enhancement tarots on cards likely to be *played* (main suit / high rank)
  for Mult/Glass/Lucky/Bonus, on cards likely *held* for Steel/Gold;
- suit converters only toward the main (flush) suit, on off-suit cards;
- Hanged Man thins the deck of off-suit low cards; Death copies the best
  card onto the worst one (the rightmost selected card is the template);
- destructive Spectrals (Hex, Ankh, Ouija, Ectoplasm, Wraith, Immolate) only
  when their cost is small.
"""

from __future__ import annotations

from balatro_rl.sim import cval
from balatro_rl.state import PlayingCard, Run

ENHANCE = {
    "c_magician": ("LUCKY", 2),
    "c_empress": ("MULT", 2),
    "c_heirophant": ("BONUS", 2),
    "c_lovers": ("WILD", 1),
    "c_chariot": ("STEEL", 1),
    "c_justice": ("GLASS", 1),
    "c_devil": ("GOLD", 1),
    "c_tower": ("STONE", 1),
}
ENH_VALUE = {
    "LUCKY": 0.025,
    "MULT": 0.035,
    "BONUS": 0.018,
    "WILD": 0.03,
    "STEEL": 0.05,
    "GLASS": 0.06,
    "GOLD": 0.03,
    "STONE": 0.0,
}
SUITCONV = {"c_star": "D", "c_moon": "C", "c_sun": "H", "c_world": "S"}
SEALS = {
    "c_talisman": "GOLD",
    "c_deja_vu": "RED",
    "c_trance": "BLUE",
    "c_medium": "PURPLE",
}
NEEDS_HAND = frozenset(
    list(ENHANCE)
    + list(SUITCONV)
    + list(SEALS)
    + [
        "c_strength",
        "c_hanged_man",
        "c_death",
        "c_cryptid",
        "c_aura",
        "c_familiar",
        "c_grim",
        "c_incantation",
        "c_sigil",
        "c_ouija",
        "c_immolate",
    ]
)
# consumables that need selected hand cards (use endpoint requires SELECTING_HAND)
TARGETED = frozenset(
    list(ENHANCE)
    + list(SUITCONV)
    + list(SEALS)
    + ["c_strength", "c_hanged_man", "c_death", "c_cryptid", "c_aura"]
)


def play_likelihood(c: PlayingCard, msuit: str, flushy: bool) -> float:
    if not c.known or c.is_stone:
        return -10.0
    v = c.nominal + 0.3 * c.rank_id
    if flushy:
        v += 15 if (c.suit == msuit or c.is_wild) else -5
    if c.enhancement in ("MULT", "GLASS", "LUCKY", "BONUS"):
        v += 6
    if c.enhancement in ("STEEL", "GOLD"):
        v -= 8
    return v


def use_plan(
    key: str,
    run: Run,
    msuit: str,
    flushy: bool,
    valuer=None,
    hand: list[PlayingCard] | None = None,
    in_consumables: bool = True,
) -> tuple[list[int] | None, float] | None:
    """(targets or None, value) if using `key` now is sensible, else None."""
    hand = run.hand if hand is None else hand
    idx_known = [i for i, c in enumerate(hand) if c.known and not c.debuff]
    money = run.money
    free_j = run.joker_limit - len(run.jokers)
    room = run.consumable_limit - (len(run.consumables) - (1 if in_consumables else 0))

    def dm(x):
        return valuer.dmoney(x) if valuer is not None else 0.008 * x

    if key.startswith("c_") and valuer is not None and key in _planets():
        return None, valuer.planet_value(key)
    if key == "c_black_hole":
        return None, valuer.planet_value(key) if valuer is not None else 0.3
    if key in ENHANCE:
        enh, k = ENHANCE[key]
        if enh == "STONE" and not (
            run.has_joker("j_stone") or run.has_joker("j_marble")
        ):
            return None
        cands = [
            i for i in idx_known if hand[i].enhancement is None and not hand[i].is_stone
        ]
        if not cands:
            return None
        if enh in ("STEEL", "GOLD"):
            cands.sort(
                key=lambda i: (
                    play_likelihood(hand[i], msuit, flushy)
                    - (8 if hand[i].rank == "K" else 0)
                )
            )
        elif enh == "WILD":
            if flushy:
                off = [i for i in cands if hand[i].suit != msuit]
                cands = sorted(off or cands, key=lambda i: -hand[i].rank_id)
            else:
                cands.sort(key=lambda i: -play_likelihood(hand[i], msuit, flushy))
        else:
            cands.sort(key=lambda i: -play_likelihood(hand[i], msuit, flushy))
        tg = sorted(cands[:k])
        val = ENH_VALUE[enh] * len(tg) * (1.0 if enh != "WILD" or flushy else 0.4)
        return tg, val
    if key in SUITCONV:
        s = SUITCONV[key]
        if s != msuit:
            return None
        off = [
            i
            for i in idx_known
            if hand[i].suit != s and not hand[i].is_wild and not hand[i].is_stone
        ]
        if not off:
            return None
        off.sort(key=lambda i: -(hand[i].rank_id + (5 if hand[i].enhancement else 0)))
        tg = sorted(off[:3])
        return tg, (0.03 if flushy else 0.012) * len(tg)
    if key in SEALS:
        seal = SEALS[key]
        cands = [i for i in idx_known if hand[i].seal is None and not hand[i].is_stone]
        if not cands:
            return None
        if seal in ("BLUE",):
            cands.sort(key=lambda i: play_likelihood(hand[i], msuit, flushy))
            return [cands[0]], 0.03
        if seal == "PURPLE":
            cands.sort(key=lambda i: play_likelihood(hand[i], msuit, flushy))
            return [cands[0]], 0.015
        cands.sort(
            key=lambda i: (
                -(play_likelihood(hand[i], msuit, flushy) + cval(hand[i]) * 0.3)
            )
        )
        return [cands[0]], 0.05 if seal == "RED" else 0.04
    if key == "c_aura":
        cands = [
            i for i in idx_known if hand[i].edition is None and not hand[i].is_stone
        ]
        if not cands:
            return None
        cands.sort(key=lambda i: -play_likelihood(hand[i], msuit, flushy))
        return [cands[0]], 0.06
    if key == "c_cryptid":
        cands = sorted(
            idx_known,
            key=lambda i: (
                -(play_likelihood(hand[i], msuit, flushy) + cval(hand[i]) * 0.5)
            ),
        )
        if not cands:
            return None
        return [cands[0]], 0.04
    if key == "c_strength":
        ranks = {}
        for i in idx_known:
            ranks[hand[i].rank_id] = ranks.get(hand[i].rank_id, 0) + 1
        cands = [i for i in idx_known if hand[i].rank_id < 14 and not hand[i].is_stone]
        if not cands:
            return None
        cands.sort(
            key=lambda i: (-(ranks.get(hand[i].rank_id + 1, 0)), -hand[i].rank_id)
        )
        return sorted(cands[:2]), 0.015
    if key == "c_hanged_man":
        if len(run.unseen_cards) + len(hand) < 34:
            return None
        cands = [
            i
            for i in idx_known
            if hand[i].enhancement is None
            and hand[i].edition is None
            and hand[i].seal is None
        ]
        if flushy:
            cands = [i for i in cands if hand[i].suit != msuit]
        cands.sort(key=lambda i: play_likelihood(hand[i], msuit, flushy))
        tg = sorted(cands[:2])
        if not tg:
            return None
        return tg, (0.022 if flushy else 0.01) * len(tg)
    if key == "c_death":
        if len(idx_known) < 2:
            return None
        best = None
        for b in idx_known:
            for w in idx_known:
                if w >= b:
                    continue
                gain = (play_likelihood(hand[b], msuit, flushy) + cval(hand[b])) - (
                    play_likelihood(hand[w], msuit, flushy) + cval(hand[w])
                )
                if best is None or gain > best[0]:
                    best = (gain, w, b)
        if best is None or best[0] < 8:
            return None
        return [best[1], best[2]], min(0.06, 0.002 * best[0])
    # ---- no-target / random-target ones ----
    if key == "c_hermit":
        if money < 4:
            return None
        return None, dm(min(money, 20))
    if key == "c_temperance":
        tot = sum(j.sell for j in run.jokers)
        if tot <= 0:
            return None
        return None, dm(min(50, tot))
    if key == "c_judgement":
        return (None, 0.12) if free_j > 0 else None
    if key == "c_wheel_of_fortune":
        if any(j.edition is None for j in run.jokers):
            return None, 0.035
        return None
    if key in ("c_high_priestess", "c_emperor"):
        if room < 1:
            return None
        return None, (0.05 if key == "c_high_priestess" else 0.035) * min(room, 2)
    if key == "c_fool":
        return (None, 0.03) if room >= 1 else None
    if key in ("c_familiar", "c_grim", "c_incantation"):
        if not hand:
            return None
        return None, 0.035
    if key == "c_sigil":
        if not hand:
            return None
        return (None, 0.07) if flushy else (None, 0.0)
    if key == "c_immolate":
        if not hand or len(run.unseen_cards) + len(hand) < 30:
            return None
        return None, dm(20) + 0.01
    if key == "c_ankh":
        return (None, 0.1) if len(run.jokers) == 1 and free_j > 0 else None
    if key == "c_hex":
        return (None, 0.08) if len(run.jokers) == 1 else None
    if key == "c_wraith":
        if free_j <= 0:
            return None
        v = 0.2 + dm(-money)
        return (None, v) if v > 0 else None
    if key == "c_soul":
        return (None, 0.5) if free_j > 0 else None
    if key == "c_ectoplasm":
        return None
    if key == "c_ouija":
        return None
    return None


_PLANETS: frozenset | None = None


def _planets() -> frozenset:
    global _PLANETS
    if _PLANETS is None:
        from balatro_rl.scoring import PLANET_HAND

        _PLANETS = frozenset(PLANET_HAND)
    return _PLANETS


def hold_value(key: str, flushy: bool, msuit: str | None = None) -> float:
    """Expected value of holding a consumable for later (buying from shop)."""
    if key in _planets():
        return 0.0  # planets are valued directly
    if key in ENHANCE:
        enh, k = ENHANCE[key]
        if enh == "STONE":
            return 0.0
        return ENH_VALUE[enh] * k * 0.8
    if key in SUITCONV:
        if msuit is not None and SUITCONV[key] != msuit:
            return 0.0
        return 0.06 if flushy else 0.01
    if key in SEALS:
        return 0.03
    return {
        "c_death": 0.035,
        "c_hanged_man": 0.03 if flushy else 0.01,
        "c_strength": 0.01,
        "c_cryptid": 0.035,
        "c_aura": 0.05,
        "c_sigil": 0.06 if flushy else 0.0,
        "c_familiar": 0.02,
        "c_grim": 0.02,
        "c_incantation": 0.02,
        "c_judgement": 0.08,
        "c_soul": 0.4,
        "c_black_hole": 0.3,
        "c_wheel_of_fortune": 0.02,
        "c_high_priestess": 0.04,
        "c_emperor": 0.02,
        "c_hermit": 0.06,
        "c_temperance": 0.04,
    }.get(key, 0.0)
