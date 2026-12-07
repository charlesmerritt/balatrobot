"""Rebuild a `Run` from a decision-log summary (`actions.summarize`).

For offline tools: re-valuing logged states with a changed `Valuer`, and
adding build-strength info (`Expert.strength_info`) to old decision logs.
The summary is already fair (deck as counts, hidden cards "??", no seed), so
the rebuilt Run is too. Lost in the summary: shop/pack item effect texts,
card ids, extra chips from Hiker, consumable sell values.
"""

from __future__ import annotations

import re
from collections import Counter

from balatro_rl.state import (
    BlindInfo,
    Consumable,
    HandLevel,
    Joker,
    PlayingCard,
    RoundInfo,
    Run,
    ShopItem,
    _canon_key,
)

CARD_RE = re.compile(
    r"^(?P<r>[2-9TJQKA])(?P<s>[HDCS])(?:\+(?P<e>[A-Z]+))?(?:~(?P<ed>[A-Z]+))?(?:#(?P<se>[A-Z]+))?(?P<d>!)?$"
)


def card(s: str, i: int = 0) -> PlayingCard:
    m = CARD_RE.match(s)
    if not m:
        return PlayingCard.unknown(i)
    e = m.group("e")
    return PlayingCard(
        id=i,
        rank=m.group("r"),
        suit=m.group("s"),
        enhancement=e,
        edition=m.group("ed"),
        seal=m.group("se"),
        debuff=bool(m.group("d")),
        extra_chips={"BONUS": 30, "STONE": 50}.get(e, 0),
    )


def run_of(s: dict, phase: str | None = None) -> Run:
    hands = {
        k: HandLevel(
            chips=v[1], mult=v[2], level=v[0], played=v[3], played_this_round=v[4]
        )
        for k, v in (s.get("levels") or {}).items()
    }
    blinds = {}
    for k, b in (s.get("blinds") or {}).items():
        blinds[k] = BlindInfo(
            type=k.upper(),
            name=b.get("name") or "",
            status=b.get("status") or "",
            score=int(b.get("score") or 0),
            effect="",
            tag_name=b.get("tag") or "",
        )
    unseen = []
    for k, n in (s.get("unseen") or {}).items():
        for _ in range(n):
            c = card(k)
            unseen.append(c)
    unseen.sort(key=_canon_key)
    hand = [card(x, i + 1) for i, x in enumerate(s.get("hand") or [])]
    jokers = [
        Joker(
            id=i + 1,
            key=j["key"],
            label=j["key"],
            effect=j.get("effect") or "",
            edition=j.get("edition"),
            debuff=bool(j.get("debuff")),
            eternal=bool(j.get("eternal")),
            sell=int(j.get("sell") or 0),
        )
        for i, j in enumerate(s.get("jokers") or [])
    ]
    cons = [
        Consumable(
            id=i + 1, key=c["key"], set=c.get("set") or "", label=c["key"], effect=""
        )
        for i, c in enumerate(s.get("consumables") or [])
    ]
    shop = [
        ShopItem(
            index=i,
            key=it["key"],
            set=it.get("set") or "",
            label=it["key"],
            effect="",
            cost=int(it.get("cost") or 0),
            edition=it.get("edition"),
        )
        for i, it in enumerate(s.get("shop") or [])
    ]
    vouchers = [
        ShopItem(
            index=i,
            key=it["key"],
            set="VOUCHER",
            label=it["key"],
            effect="",
            cost=int(it.get("cost") or 0),
        )
        for i, it in enumerate(s.get("shop_vouchers") or [])
    ]
    packs = [
        ShopItem(
            index=i,
            key=it["key"],
            set="BOOSTER",
            label=it["key"],
            effect="",
            cost=int(it.get("cost") or 0),
        )
        for i, it in enumerate(s.get("shop_packs") or [])
    ]
    pack = [
        ShopItem(
            index=i,
            key=it["key"],
            set=it.get("set") or "",
            label=it.get("label") or it["key"],
            effect="",
            cost=0,
            edition=it.get("edition"),
        )
        for i, it in enumerate(s.get("pack") or [])
    ]
    return Run(
        state=phase or s.get("state") or "SHOP",
        money=int(s.get("money") or 0),
        ante=int(s.get("ante") or 1),
        round_num=int(s.get("round") or 0),
        deck_name=s.get("deck_name"),
        stake="WHITE",
        won=False,
        hands=hands,
        round=RoundInfo(
            hands_left=int(s.get("hands_left") or 0),
            discards_left=int(s.get("discards_left") or 0),
            chips=int(s.get("chips") or 0),
            reroll_cost=int(s.get("reroll_cost") or 5),
        ),
        blinds=blinds,
        jokers=jokers,
        joker_limit=int(s.get("joker_limit") or 5),
        consumables=cons,
        consumable_limit=int(s.get("consumable_limit") or 2),
        hand=hand,
        hand_limit=int(s.get("hand_limit") or 8),
        highlighted_limit=5,
        deck=Counter(c.kind() for c in unseen),
        deck_size=len(unseen),
        unseen=Counter(c.kind() for c in unseen),
        shop=shop,
        vouchers=vouchers,
        packs=packs,
        pack=pack,
        used_vouchers=frozenset(s.get("vouchers") or []),
        unseen_cards=unseen,
    )
