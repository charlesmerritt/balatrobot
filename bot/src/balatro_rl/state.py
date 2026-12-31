"""Typed view of a BalatroBot gamestate dict, with the fairness rules applied.

Fairness (see HANDOFF.md):
- `gamestate.seed` is never read.
- `gamestate.cards` (G.deck) comes in draw order; we only keep it as an
  unordered multiset (`Run.deck`), which is what the in-game deck view shows.
- Hand cards with `state.hidden` (face-down: The Fish/House/Wheel/Mark) still
  carry rank/suit in the JSON. With `mask_hidden=True` (the default, used by
  every decision-maker) they become `PlayingCard.unknown(...)` and are folded
  into `Run.unseen` (deck + hidden hand cards) so nothing leaks. The scoring
  validator parses with `mask_hidden=False` because it needs the truth.

Empty Lua tables serialize as `[]`, so every sub-object is read defensively.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field, replace
from typing import Any

RANKS = ("2", "3", "4", "5", "6", "7", "8", "9", "T", "J", "Q", "K", "A")
SUITS = ("H", "D", "C", "S")
RANK_ID = {r: i + 2 for i, r in enumerate(RANKS)}  # 2..14 (A=14), like Card:get_id
RANK_NOMINAL = {r: min(i + 2, 10) for i, r in enumerate(RANKS)} | {"A": 11}
SUIT_NAME = {"H": "Hearts", "D": "Diamonds", "C": "Clubs", "S": "Spades"}

HAND_NAMES = (
    "Flush Five",
    "Flush House",
    "Five of a Kind",
    "Straight Flush",
    "Four of a Kind",
    "Full House",
    "Flush",
    "Straight",
    "Three of a Kind",
    "Two Pair",
    "Pair",
    "High Card",
)

_EXTRA_CHIPS_RE = re.compile(r"\+(\d+) extra chips?")


def as_dict(x: Any) -> dict:
    """Lua empty tables arrive as []; treat anything non-dict as {}."""
    return x if isinstance(x, dict) else {}


def area_cards(gs: dict, key: str) -> list[dict]:
    area = as_dict(gs.get(key))
    cards = area.get("cards")
    return cards if isinstance(cards, list) else []


# --------------------------------------------------------------------------
# Cards
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class PlayingCard:
    """A playing card. rank/suit are None when the card is face-down & masked."""

    id: int
    rank: str | None
    suit: str | None
    enhancement: str | None = None  # BONUS MULT WILD GLASS STEEL STONE GOLD LUCKY
    edition: str | None = None  # FOIL HOLO POLYCHROME NEGATIVE
    seal: str | None = None  # RED BLUE GOLD PURPLE
    debuff: bool = False
    hidden: bool = False
    forced: bool = False  # highlighted before we touched it (Cerulean Bell)
    # ability.bonus + perma_bonus as shown in the tooltip ("+N extra chips").
    # Bonus cards (+30), Stone cards (+50) and Hiker upgrades all land here.
    extra_chips: int = 0

    @property
    def known(self) -> bool:
        return self.rank is not None

    @property
    def rank_id(self) -> int:
        return RANK_ID[self.rank] if self.rank else 0

    @property
    def nominal(self) -> int:
        return RANK_NOMINAL[self.rank] if self.rank else 0

    @property
    def is_stone(self) -> bool:
        return self.enhancement == "STONE"

    @property
    def is_wild(self) -> bool:
        return self.enhancement == "WILD"

    def kind(self) -> tuple:
        """Multiset key: what a player can see of a card in the deck view."""
        return (
            self.rank,
            self.suit,
            self.enhancement,
            self.edition,
            self.seal,
            self.extra_chips,
        )

    @staticmethod
    def unknown(card_id: int) -> PlayingCard:
        return PlayingCard(id=card_id, rank=None, suit=None, hidden=True)

    @staticmethod
    def from_json(c: dict, mask_hidden: bool = True) -> PlayingCard:
        value = as_dict(c.get("value"))
        mod = as_dict(c.get("modifier"))
        st = as_dict(c.get("state"))
        hidden = bool(st.get("hidden"))
        if hidden and mask_hidden:
            return PlayingCard.unknown(int(c.get("id", 0)))
        enh = mod.get("enhancement")
        effect = value.get("effect") or ""
        m = _EXTRA_CHIPS_RE.search(effect)
        if m:
            extra = int(m.group(1))
        else:
            extra = {"BONUS": 30, "STONE": 50}.get(enh, 0)
        return PlayingCard(
            id=int(c.get("id", 0)),
            rank=value.get("rank"),
            suit=value.get("suit"),
            enhancement=enh,
            edition=mod.get("edition"),
            seal=mod.get("seal"),
            debuff=bool(st.get("debuff")),
            hidden=hidden,
            forced=bool(st.get("highlight")),
            extra_chips=extra,
        )

    def __str__(self) -> str:
        if not self.known:
            return "??"
        s = f"{self.rank}{self.suit}"
        tags = [
            x[:3].lower()
            for x in (self.enhancement, self.edition, self.seal)
            if x is not None
        ]
        if self.debuff:
            tags.append("dbf")
        return s + (f"[{','.join(tags)}]" if tags else "")


@dataclass(frozen=True)
class Joker:
    id: int
    key: str
    label: str
    effect: str
    edition: str | None = None
    debuff: bool = False
    eternal: bool = False
    perishable: int | None = None
    rental: bool = False
    sell: int = 0
    buy: int = 0

    @staticmethod
    def from_json(c: dict) -> Joker:
        mod = as_dict(c.get("modifier"))
        st = as_dict(c.get("state"))
        cost = as_dict(c.get("cost"))
        return Joker(
            id=int(c.get("id", 0)),
            key=c.get("key", ""),
            label=c.get("label", ""),
            effect=as_dict(c.get("value")).get("effect") or "",
            edition=mod.get("edition"),
            debuff=bool(st.get("debuff")),
            eternal=bool(mod.get("eternal")),
            perishable=mod.get("perishable"),
            rental=bool(mod.get("rental")),
            sell=int(cost.get("sell", 0)),
            buy=int(cost.get("buy", 0)),
        )


@dataclass(frozen=True)
class Consumable:
    id: int
    key: str
    set: str  # TAROT PLANET SPECTRAL
    label: str
    effect: str
    edition: str | None = None
    debuff: bool = False
    sell: int = 0

    @staticmethod
    def from_json(c: dict) -> Consumable:
        mod = as_dict(c.get("modifier"))
        return Consumable(
            id=int(c.get("id", 0)),
            key=c.get("key", ""),
            set=c.get("set", ""),
            label=c.get("label", ""),
            effect=as_dict(c.get("value")).get("effect") or "",
            edition=mod.get("edition"),
            debuff=bool(as_dict(c.get("state")).get("debuff")),
            sell=int(as_dict(c.get("cost")).get("sell", 0)),
        )


@dataclass(frozen=True)
class ShopItem:
    """Anything purchasable: shop card (joker/consumable/playing card), voucher, pack."""

    index: int
    key: str
    set: str
    label: str
    effect: str
    cost: int
    edition: str | None = None
    raw: dict = field(default_factory=dict, repr=False, compare=False)

    @staticmethod
    def from_json(i: int, c: dict) -> ShopItem:
        return ShopItem(
            index=i,
            key=c.get("key", ""),
            set=c.get("set", ""),
            label=c.get("label", ""),
            effect=as_dict(c.get("value")).get("effect") or "",
            cost=int(as_dict(c.get("cost")).get("buy", 0)),
            edition=as_dict(c.get("modifier")).get("edition"),
            raw=c,
        )


# --------------------------------------------------------------------------
# Run-level info
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class HandLevel:
    chips: int
    mult: int
    level: int
    played: int
    played_this_round: int
    order: int = 0


@dataclass(frozen=True)
class BlindInfo:
    type: str  # SMALL BIG BOSS
    name: str
    status: str  # SELECT CURRENT UPCOMING DEFEATED SKIPPED
    score: int
    effect: str
    tag_name: str = ""
    tag_effect: str = ""


@dataclass(frozen=True)
class RoundInfo:
    hands_left: int = 0
    discards_left: int = 0
    discards_used: int = 0
    hands_played: int = 0
    chips: int = 0
    reroll_cost: int = 0


@dataclass
class Run:
    state: str
    money: int
    ante: int
    round_num: int
    deck_name: str | None
    stake: str | None
    won: bool
    hands: dict[str, HandLevel]
    round: RoundInfo
    blinds: dict[str, BlindInfo]
    jokers: list[Joker]
    joker_limit: int
    consumables: list[Consumable]
    consumable_limit: int
    hand: list[PlayingCard]
    hand_limit: int
    highlighted_limit: int
    deck: Counter  # PlayingCard.kind() -> count, cards still in G.deck
    deck_size: int
    unseen: Counter  # deck + masked hand cards (what could be anywhere unseen)
    shop: list[ShopItem]
    vouchers: list[ShopItem]
    packs: list[ShopItem]
    pack: list[ShopItem]  # cards inside an opened booster
    used_vouchers: frozenset[str]
    # Deck + face-down hand cards as concrete cards (with debuff flags), in a
    # canonical sorted order: the multiset `unseen`, never the draw order.
    unseen_cards: list[PlayingCard] = field(default_factory=list)

    @property
    def current_blind(self) -> BlindInfo | None:
        for b in self.blinds.values():
            if b.status == "CURRENT":
                return b
        return None

    @property
    def boss_name(self) -> str | None:
        """Name of the active blind if it is a boss blind, else None."""
        b = self.current_blind
        return b.name if b is not None and b.type == "BOSS" else None

    def joker_keys(self, include_debuffed: bool = False) -> list[str]:
        return [j.key for j in self.jokers if include_debuffed or not j.debuff]

    def has_joker(self, key: str) -> bool:
        return any(j.key == key and not j.debuff for j in self.jokers)


def _canon_key(c: PlayingCard) -> tuple:
    return tuple("" if v is None else str(v) for v in c.kind()) + (str(c.debuff),)


def parse(gs: dict, mask_hidden: bool = True) -> Run:
    """Parse a gamestate dict. Never touches `gs["seed"]`."""
    rnd = as_dict(gs.get("round"))
    hands = {}
    for name, h in as_dict(gs.get("hands")).items():
        h = as_dict(h)
        hands[name] = HandLevel(
            chips=int(h.get("chips", 0)),
            mult=int(h.get("mult", 0)),
            level=int(h.get("level", 1)),
            played=int(h.get("played", 0)),
            played_this_round=int(h.get("played_this_round", 0)),
            order=int(h.get("order", 0)),
        )
    blinds = {}
    for k, b in as_dict(gs.get("blinds")).items():
        b = as_dict(b)
        blinds[k] = BlindInfo(
            type=b.get("type", k.upper()),
            name=b.get("name", ""),
            status=b.get("status", ""),
            score=int(b.get("score", 0)),
            effect=b.get("effect", ""),
            tag_name=b.get("tag_name", ""),
            tag_effect=b.get("tag_effect", ""),
        )
    hand_area = as_dict(gs.get("hand"))
    hand = [PlayingCard.from_json(c, mask_hidden) for c in area_cards(gs, "hand")]
    deck_cards = [
        PlayingCard.from_json(c, mask_hidden=False) for c in area_cards(gs, "cards")
    ]
    deck = Counter(c.kind() for c in deck_cards)
    unseen = Counter(deck)
    unseen_list = [replace(c, id=0, hidden=False, forced=False) for c in deck_cards]
    if mask_hidden:
        for c in area_cards(gs, "hand"):
            if as_dict(c.get("state")).get("hidden"):
                hc = PlayingCard.from_json(c, mask_hidden=False)
                unseen[hc.kind()] += 1
                unseen_list.append(replace(hc, id=0, hidden=False, forced=False))
    unseen_list.sort(key=_canon_key)
    uv = gs.get("used_vouchers")
    return Run(
        state=gs.get("state", "UNKNOWN"),
        money=int(gs.get("money", 0)),
        ante=int(gs.get("ante_num", 0)),
        round_num=int(gs.get("round_num", 0)),
        deck_name=gs.get("deck"),
        stake=gs.get("stake"),
        won=bool(gs.get("won")),
        hands=hands,
        round=RoundInfo(
            hands_left=int(rnd.get("hands_left", 0)),
            discards_left=int(rnd.get("discards_left", 0)),
            discards_used=int(rnd.get("discards_used", 0)),
            hands_played=int(rnd.get("hands_played", 0)),
            chips=int(rnd.get("chips", 0)),
            reroll_cost=int(rnd.get("reroll_cost", 0)),
        ),
        blinds=blinds,
        jokers=[Joker.from_json(c) for c in area_cards(gs, "jokers")],
        joker_limit=int(as_dict(gs.get("jokers")).get("limit", 5)),
        consumables=[Consumable.from_json(c) for c in area_cards(gs, "consumables")],
        consumable_limit=int(as_dict(gs.get("consumables")).get("limit", 2)),
        hand=hand,
        hand_limit=int(hand_area.get("limit", 8)),
        highlighted_limit=int(hand_area.get("highlighted_limit", 5)),
        deck=deck,
        deck_size=len(deck_cards),
        unseen=unseen,
        shop=[ShopItem.from_json(i, c) for i, c in enumerate(area_cards(gs, "shop"))],
        vouchers=[
            ShopItem.from_json(i, c) for i, c in enumerate(area_cards(gs, "vouchers"))
        ],
        packs=[ShopItem.from_json(i, c) for i, c in enumerate(area_cards(gs, "packs"))],
        pack=[ShopItem.from_json(i, c) for i, c in enumerate(area_cards(gs, "pack"))],
        used_vouchers=frozenset(uv.keys()) if isinstance(uv, dict) else frozenset(),
        unseen_cards=unseen_list,
    )
