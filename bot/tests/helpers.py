"""Tiny builders for tests: cards like "KH", "AS+GLASS", "7D+STONE", "QC!" (debuffed),
"5H#RED" (seal), "TS~FOIL" (edition)."""

from balatro_rl.scoring import HAND_BASE
from balatro_rl.state import HandLevel, Joker, PlayingCard


def card(spec: str, i: int = 0) -> PlayingCard:
    s = spec
    debuff = s.endswith("!")
    s = s.rstrip("!")
    enh = ed = seal = None
    if "#" in s:
        s, seal = s.split("#")
    if "~" in s:
        s, ed = s.split("~")
    if "+" in s:
        s, enh = s.split("+")
    extra = {"BONUS": 30, "STONE": 50}.get(enh, 0)
    return PlayingCard(
        id=i,
        rank=s[0],
        suit=s[1],
        enhancement=enh,
        edition=ed,
        seal=seal,
        debuff=debuff,
        extra_chips=extra,
    )


def cards(specs: str) -> list[PlayingCard]:
    return [card(s, i) for i, s in enumerate(specs.split())]


def joker(
    key: str,
    effect: str = "",
    edition: str | None = None,
    debuff: bool = False,
    sell: int = 1,
) -> Joker:
    return Joker(
        id=0,
        key=key,
        label=key,
        effect=effect,
        edition=edition,
        debuff=debuff,
        sell=sell,
    )


def hands(
    levels: dict[str, int] | None = None, played: dict[str, int] | None = None
) -> dict[str, HandLevel]:
    levels = levels or {}
    played = played or {}
    out = {}
    for name, (s_c, s_m, l_c, l_m) in HAND_BASE.items():
        lv = levels.get(name, 1)
        out[name] = HandLevel(
            chips=s_c + l_c * (lv - 1),
            mult=s_m + l_m * (lv - 1),
            level=lv,
            played=played.get(name, 0),
            played_this_round=0,
        )
    return out


def make_run(
    hand_specs: str,
    deck_specs: str = "",
    jokers=(),
    score: int = 300,
    chips: int = 0,
    hands_left: int = 4,
    discards_left: int = 3,
    boss: str | None = None,
    money: int = 10,
    ante: int = 1,
    levels: dict | None = None,
    state: str = "SELECTING_HAND",
):
    """A minimal parsed Run for planner/shop tests."""
    from collections import Counter

    from balatro_rl.state import BlindInfo, RoundInfo, Run

    hand = cards(hand_specs) if hand_specs else []
    deck = cards(deck_specs) if deck_specs else []
    btype = "BOSS" if boss else "SMALL"
    blinds = {
        "small": BlindInfo(
            "SMALL", "Small Blind", "CURRENT" if not boss else "DEFEATED", score, ""
        ),
        "big": BlindInfo(
            "BIG",
            "Big Blind",
            "UPCOMING" if not boss else "DEFEATED",
            int(score * 1.5),
            "",
        ),
        "boss": BlindInfo(
            "BOSS",
            boss or "The Hook",
            "CURRENT" if boss else "UPCOMING",
            score * 2 if not boss else score,
            "",
        ),
    }
    if state != "SELECTING_HAND":
        blinds["small"] = BlindInfo("SMALL", "Small Blind", "DEFEATED", score, "")
        blinds["big"] = BlindInfo("BIG", "Big Blind", "UPCOMING", int(score * 1.5), "")
    _ = btype
    return Run(
        state=state,
        money=money,
        ante=ante,
        round_num=1,
        deck_name="RED",
        stake="WHITE",
        won=False,
        hands=hands(levels),
        round=RoundInfo(
            hands_left=hands_left, discards_left=discards_left, chips=chips
        ),
        blinds=blinds,
        jokers=list(jokers),
        joker_limit=5,
        consumables=[],
        consumable_limit=2,
        hand=hand,
        hand_limit=8,
        highlighted_limit=5,
        deck=Counter(c.kind() for c in deck),
        deck_size=len(deck),
        unseen=Counter(c.kind() for c in deck),
        shop=[],
        vouchers=[],
        packs=[],
        pack=[],
        used_vouchers=frozenset(),
        unseen_cards=deck,
    )


def full_deck_specs(exclude: str = "") -> str:
    ex = set(exclude.split())
    out = []
    for s in "HDCS":
        for r in "23456789TJQKA":
            if r + s not in ex:
                out.append(r + s)
    return " ".join(out)
