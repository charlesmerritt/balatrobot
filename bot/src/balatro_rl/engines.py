"""The two engines a run can be played in, behind one API.

`Balatro` is the game itself, through this repository's BalatroBot mod. `Jackdaw` is the Rust port that
training runs in, in this process. Both take the same requests and answer with the same view, and there is
no third engine: tests run on jackdaw too.

jackdaw answers requests like BalatroBot 1.5.2. This repository's mod takes more: every move a player can
make (`ADDED`). `Session` adds those requests to jackdaw's, so that both engines take the same ones, in
training (`Legality::Balatrobot` in `rust/src/env.rs`), in play and in the parity checks.
"""

from __future__ import annotations

import itertools
import json
import time
from collections import Counter
from collections.abc import Callable
from typing import Any, Protocol, cast

from jackdaw import _core  # ty: ignore[unresolved-import]
from jackdaw.bridge import live
from jackdaw.bridge.backend import BAD_REQUEST, NOT_ALLOWED, RPCError, SimBackend
from jackdaw.bridge.deviations import CATALOG
from jackdaw.core import Game, IllegalActionError, Legality
from jackdaw.engine.actions import (
    BuyAndUse,
    BuyCard,
    PickPackCard,
    RerollBoss,
    SellCard,
    SkipPack,
    SwapJokersRight,
    UseConsumable,
)
from jackdaw.env.rust_env import consumable_target_info

from balatro_rl.client import BalatroError, Client
from balatro_rl.templates import Engine


class Backend(Protocol):
    """An engine that answers BalatroBot requests."""

    engine: Engine

    def handle(self, method: str, params: dict[str, Any] | None) -> Any: ...


class Balatro:
    """The game, through BalatroBot over HTTP."""

    engine = Engine.BALATRO
    # tells jackdaw's `LiveAdapter` to give the game time to finish its events
    simulator = False
    # `start` fails while the main menu is being built (HANDOFF.md, gotcha 2)
    START_TRIES = 40

    def __init__(self, client: Client, pause: float = 1.0) -> None:
        self.pause = pause
        self.connect(client)

    def connect(self, client: Client) -> None:
        """Talk to this instance from now on (one that was restarted has another port)."""
        self.client = client
        self.url = f"http://{client.host}:{client.port}"

    def handle(self, method: str, params: dict[str, Any] | None) -> Any:
        tries = self.START_TRIES if method == "start" else 1
        while True:
            tries -= 1
            try:
                return self.client.call(method, params)
            except BalatroError as e:
                if not tries:
                    raise RPCError(e.code or 0, e.message, {"name": e.name}) from e
                time.sleep(self.pause)


_ANYWHERE = ["BLIND_SELECT", "ROUND_EVAL", "SMODS_BOOSTER_OPENED"]

# What the mod's endpoints declare beyond 1.5.2. `parity.contract` compares this with the Lua source.
ADDED: dict[str, dict[str, Any]] = {
    "buy": {"params": {"use": {"type": "boolean", "required": False}}},
    "rearrange": {"states": ["BLIND_SELECT", "ROUND_EVAL"]},
    "reroll": {"states": ["BLIND_SELECT"]},
    "sell": {"states": _ANYWHERE},
    "use": {"states": _ANYWHERE},
}


def _card(game: Game, area: str, index: int) -> dict[str, Any]:
    cards = game.bot_view()[area]["cards"]
    return cards[index] if 0 <= index < len(cards) else {}


def _negative_over(game: Game, area: str, index: int) -> int | None:
    """For a Negative joker: how many jokers there are beyond the slots, before it brings its own."""
    card, jokers = _card(game, area, index), game.bot_view()["jokers"]
    edition = (card.get("modifier") or {}).get("edition")
    if card.get("set") != "JOKER" or edition != "NEGATIVE":
        return None
    return jokers["count"] - jokers["limit"]


def _check_price(game: Game, card: dict[str, Any]) -> None:
    run, cost = game.to_dict()["game"], (card.get("cost") or {}).get("buy", 0)
    if cost > 0 and cost > run["dollars"] - run["bankrupt_at"]:
        raise Refused("the card is not affordable", BAD_REQUEST)


def _integer(name: str, value: Any) -> int:
    """A whole number as the mod takes it: 1.0 is one, true isn't."""
    whole = type(value) is int or (isinstance(value, float) and value.is_integer())
    if not whole:
        raise Refused(f"{name} must be an integer", BAD_REQUEST)
    return int(value)


def _typed(method: str, params: dict[str, Any]) -> dict[str, Any]:
    """The parameters that the method takes, of the types it takes them in. The mod ignores others."""
    out: dict[str, Any] = {}
    for name, value in params.items():
        if name not in _TAKES.get(method, ()) or value is None:
            continue
        if name in ("use", "skip"):
            if type(value) is not bool:
                raise Refused(f"{name} must be true or false", BAD_REQUEST)
            if not value:  # as good as nothing
                continue
        elif name in _LISTS:
            if not isinstance(value, list):
                raise Refused(f"{name} must be a list", BAD_REQUEST)
            value = [_integer(name, i) for i in value]
        else:
            value = _integer(name, value)
        out[name] = value
    return out


def _check_cards(game: Game, cards: list[int] | None) -> list[int]:
    """What the mod asks of the hand cards given to a consumable that takes some."""
    if not cards:
        raise Refused("the consumable requires card selection", BAD_REQUEST)
    if len(set(cards)) < len(cards):
        raise Refused("a card index is given twice", BAD_REQUEST)
    hand = game.to_dict()["areas"]["hand"]
    if min(cards) < 0 or max(cards) >= len(hand):
        raise Refused("a card index is out of range", BAD_REQUEST)
    for i in _held(game):
        if i not in cards:
            raise Refused(f"card {i} is always selected")
    return cards


def _marked(game: Game) -> list[int]:
    hand = game.to_dict()["areas"]["hand"]
    return [i for i, c in enumerate(hand) if c["ability"]["forced_selection"]]


def _held(game: Game) -> list[int]:
    """The hand cards that Cerulean Bell keeps selected: its card, and a card that Death made a copy of it.
    A Cryptid copy carries the mark without being selected. With none selected, the game selects the first."""
    return _shown(game) or _marked(game)[:1]


def _shown(game: Game) -> list[int]:
    """The marked cards that jackdaw shows as selected."""
    marked = _marked(game)
    cards = game.bot_view()["hand"]["cards"] if marked else []
    return [i for i in marked if (cards[i]["state"] or {}).get("highlight")]


def _ids(game: Game, which: Callable[[Game], list[int]]) -> set[int]:
    hand = game.to_dict()["areas"]["hand"]
    return {hand[i]["sort_id"] for i in which(game)}


def _selected(game: Game, params: str) -> set[int]:
    """Under Cerulean Bell, the cards selected when a consumable is used: those held, and its targets."""
    if not _marked(game):
        return set()
    asked = json.loads(params) or {}
    at, cards = asked.get("consumable"), asked.get("cards")
    hand = game.to_dict()["areas"]["hand"]
    given = set()
    # what this can't read is refused, and one that takes no cards ignores them
    if isinstance(at, int) and isinstance(cards, list) and _takes_cards(game, at):
        given = {i for i in cards if isinstance(i, int) and 0 <= i < len(hand)}
    return _ids(game, _held) | {hand[i]["sort_id"] for i in given}


def _takes_cards(game: Game, consumable: int) -> bool:
    held = game.to_dict()["areas"]["consumables"]
    if not 0 <= consumable < len(held):
        return False
    aura = held[consumable]["center"] == "c_aura"
    return aura or consumable_target_info(game, "consumables", consumable)[2]


def _swaps(order: list[int]) -> list[Any]:
    """The neighbour swaps that put cards in this order."""
    now, out = list(range(len(order))), []
    for to, card in enumerate(order):
        for i in range(now.index(card) - 1, to - 1, -1):
            now[i], now[i + 1] = now[i + 1], now[i]
            out.append(SwapJokersRight(i))
    return out


class Refused(Exception):
    """This repository's mod refuses a request that the engine would take."""

    def __init__(self, why: str, code: int = NOT_ALLOWED) -> None:
        super().__init__(why)
        self.code = code


_TAKES = {
    "buy": ("card", "voucher", "pack", "use"),
    "pack": ("card", "targets", "skip"),
    "rearrange": ("hand", "jokers", "consumables"),
    "reroll": (),
    "sell": ("joker", "consumable"),
    "use": ("consumable", "cards"),
}
_LISTS = ("cards", "targets", "hand", "jokers", "consumables")


def added_actions(game: Game, method: str, params: dict[str, Any]) -> list[Any] | None:
    """What a request that 1.5.2 doesn't take does here, or None: jackdaw's port answers it."""
    phase = game.phase.name
    elsewhere = phase in ("BLIND_SELECT", "ROUND_EVAL", "PACK_OPENING")
    given = set(params)
    if method == "buy" and "use" in given:
        if given != {"card", "use"}:
            raise Refused("only a card can be used as it is bought", BAD_REQUEST)
        if phase == "SHOP" and _card(game, "shop", params["card"]).get("set") not in (
            "TAROT",
            "PLANET",
            "SPECTRAL",
        ):
            raise Refused("there is no consumable at this index", BAD_REQUEST)
        if phase == "SHOP":
            _check_price(game, _card(game, "shop", params["card"]))
    match method, params:
        case "buy", {"card": int(i), "use": True}:
            jokers = game.bot_view()["jokers"]
            full = jokers["count"] >= jokers["limit"]
            key = _card(game, "shop", i).get("key") if phase == "SHOP" else None
            if full and key == "c_ankh":
                raise Refused(
                    "Ankh needs a free joker slot: it would be paid for and lost"
                )
            return [BuyAndUse(i)]
        case "buy", {"card": int(i)} if (
            given == {"card"}
            and phase == "SHOP"
            and _negative_over(game, "shop", i) == 0
        ):
            _check_price(game, _card(game, "shop", i))
            return [BuyCard(i)]
        case "pack", {"card": int(i), **rest} if phase == "PACK_OPENING":
            over = _negative_over(game, "pack", i)
            if over is not None and over > 0:  # Steamodded gives it no button
                raise Refused("joker slots are full")
            if over == 0 and not rest.keys() - {"targets"}:
                return [PickPackCard(i)]
            targets = rest.get("targets", [])
            there = 0 <= i < len(game.bot_view()["pack"]["cards"])
            # the mod ignores targets given to a card that takes none, but reads them for Ankh, after
            # asking for a joker
            ankh = _card(game, "pack", i).get("key") == "c_ankh"
            takes = (ankh and game.bot_view()["jokers"]["count"] > 0) or (
                there and consumable_target_info(game, "pack_cards", i)[2]
            )
            if takes and len(set(targets)) < len(targets):
                raise Refused("a target card index is given twice", BAD_REQUEST)
        case "reroll", _ if phase == "BLIND_SELECT":
            return [RerollBoss()]
        case "sell", {**one} if elsewhere and len(one) == 1:
            ((kind, i),) = one.items()
            area = f"{kind}s"
            held = game.bot_view()[area]["count"]
            if held and not 0 <= i < held:
                raise Refused(f"{kind} index out of range", BAD_REQUEST)
            return [SellCard(area, i)]
        case "use", {"consumable": int(i)}:
            key = _card(game, "consumables", i).get("key")
            if not key:
                return None
            # the mod ignores cards given to a consumable that takes none
            cards = None
            if key == "c_aura" or consumable_target_info(game, "consumables", i)[2]:
                cards = params.get("cards")
                if phase in ("SELECTING_HAND", "PACK_OPENING"):
                    cards = _check_cards(game, cards)
                    if key == "c_aura" and len(cards) > 1:
                        raise Refused("Aura takes one card", BAD_REQUEST)
            if elsewhere or (key == "c_aura" and phase == "SELECTING_HAND"):
                return [UseConsumable(i, tuple(cards or ()) or None)]
        case "rearrange", {"jokers": [*order]} if given == {"jokers"} and phase in (
            "BLIND_SELECT",
            "ROUND_EVAL",
        ):
            held = list(range(game.bot_view()["jokers"]["count"]))
            if sorted(order) == held:
                return _swaps(order)
    return None


def _reorder_consumables(game: Game, order: list[int]) -> bool:
    """Put the consumables in this order. No move of the engine's does, as no rule reads it.

    The snapshot leaves out that a joker shakes because it is ready, which no answer shows either."""
    snapshot = game.to_dict()
    held = snapshot["areas"]["consumables"]
    if sorted(order) != list(range(len(held))):
        return False
    snapshot["areas"]["consumables"] = [held[i] for i in order]
    game.replace_state(snapshot)
    return True


def _without_hand(snapshot: dict[str, Any]) -> bool:
    """A pack is open and the hand it dealt is gone. Steamodded lets the player skip it, jackdaw doesn't."""
    areas, pack = snapshot["areas"], snapshot["pack"]
    dealt = pack and pack["kind"] in ("Arcana", "Spectral")
    return bool(dealt and areas["pack_cards"] and not areas["hand"])


def skip_without_hand(game: Game) -> bool:
    """Skip such a pack, or return False."""
    snapshot = game.to_dict()
    if not _without_hand(snapshot):
        return False
    areas, run, size = snapshot["areas"], snapshot["game"], None
    if areas["deck"]:
        # held for the skip, the deck's bottom card goes back to the bottom
        areas["hand"].append(areas["deck"].pop(0))
    else:
        size, run["hand_size"] = run["hand_size"], 0
    game.replace_state(snapshot)
    game.step(SkipPack())
    if size is not None:
        snapshot = game.to_dict()
        snapshot["game"]["hand_size"] = size
        game.replace_state(snapshot)
    return True


class Session:
    """jackdaw's `BotSession`, taking this repository's requests too."""

    def __init__(self, fs_root: Any = None, debug: bool = False) -> None:
        self._options = (fs_root, debug)
        self._inner = _core.BotSession(fs_root, debug)

    @classmethod
    def around(cls, inner: Any, fs_root: Any = None, debug: bool = False) -> Session:
        out = cls.__new__(cls)
        out._inner, out._options = inner, (fs_root, debug)
        return out

    @classmethod
    def from_game(cls, inner_game: Any) -> Session:
        return cls.around(_core.BotSession.from_game(inner_game))

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    def _added(self, method: str, params: str) -> tuple[bool, Any] | None:
        run = self._inner.game()
        if run is None:
            return None
        game = Game(run)
        try:
            asked = _typed(method, json.loads(params) or {})
            if (
                method == "rearrange"
                and asked.keys() == {"consumables"}
                and game.phase.name in ("BLIND_SELECT", "ROUND_EVAL")
                and _reorder_consumables(game, asked["consumables"])
            ):
                return True, _core.BotSession.from_game(game._g, *self._options)
            if (
                method == "pack"
                and asked.get("skip")
                and "card" not in asked
                and skip_without_hand(game)
            ):
                return True, _core.BotSession.from_game(game._g, *self._options)
            actions = added_actions(game, method, asked)
            if actions is None:
                return None
            for a in actions:
                game.step(a)
        except (Refused, IllegalActionError, TypeError, ValueError) as e:
            bad = isinstance(e, Refused) and e.code == BAD_REQUEST
            code, name = (
                (BAD_REQUEST, "BAD_REQUEST") if bad else (NOT_ALLOWED, "NOT_ALLOWED")
            )
            error = {"code": code, "name": name, "message": str(e)}
            return False, json.dumps(error)
        return True, _core.BotSession.from_game(game._g, *self._options)

    def call(self, method: str, params: str) -> tuple[bool, str]:
        run = self._inner.game() if method == "use" else None
        before = _selected(Game(run), params) if run is not None else set()
        out = self._added(method, params)
        if out is None:
            ok, text = self._inner.call(method, params)
        elif out[0]:
            self._inner = out[1]
            ok, text = self._inner.call("gamestate", "{}")
        else:
            return out
        if ok and before and self._select_again(before):
            return self._inner.call("gamestate", "{}")
        return ok, text

    def _select_again(self, before: set[int]) -> bool:
        """Cards that Cerulean Bell marked stay selected in Balatro once they are. jackdaw selects the first
        of them alone for a consumable without targets, and none when that one is destroyed. Replacing the
        state by itself selects every marked card, so a copy that Cryptid left unselected rules it out."""
        game = Game(self._inner.game())
        marked = _ids(game, _marked)
        if not marked <= before or marked == _ids(game, _shown):
            return False
        game.replace_state(game.to_dict())
        self._inner = _core.BotSession.from_game(game._g, *self._options)
        return True

    def check(self, method: str, params: str) -> tuple[bool, str]:
        out = self._added(method, params)
        if out is None:
            return self._inner.check(method, params)
        return (True, "null") if out[0] else out


class _Core:
    """jackdaw's compiled module with our session in place of its own."""

    BotSession = Session

    def __getattr__(self, name: str) -> Any:
        return getattr(_core, name)


# `LiveAdapter` and `replay_bundle` find the session here.
live._core = cast(Any, _Core())


class Jackdaw(SimBackend):
    """jackdaw, taking this repository's requests."""

    engine = Engine.JACKDAW

    def __init__(self, **options: Any) -> None:
        super().__init__(**options)
        self._session = cast(Any, Session.around(self._session, **options))

    def legal_actions(self, legality: Legality | str = "balatrobot") -> list[Any]:
        game = self.game
        if game is None or Legality(legality) is not Legality.BALATROBOT:
            return super().legal_actions(legality)
        return legal_actions(game)

    def request_for(self, action: Any) -> tuple[str, dict[str, Any]] | None:
        game = self.game
        return None if game is None else request_for(game, action)


def kind_of(method: str, params: dict[str, Any]) -> str:
    """A request without its numbers: `sell joker`, `buy card use`."""
    return " ".join([method, *sorted(params)])


def request_for(game: Game, action: Any) -> tuple[str, dict[str, Any]] | None:
    """The request that makes a move, or None if there is none."""
    match action:
        case BuyAndUse(i):
            return "buy", {"card": i, "use": True}
        case RerollBoss():
            return "reroll", {}
    return game.bot_request(action)


def refusal(game: Game, action: Any) -> str | None:
    """Why the API can't make a move that the game allows, or None if it can."""
    request = request_for(game, action)
    if request is None:
        return "no request for it"
    ok, text = Session.from_game(game._g).check(request[0], json.dumps(request[1]))
    return None if ok else json.loads(text)["message"]


def _with(game: Game, consumable: int, held: list[int]) -> UseConsumable | None:
    """A use of the consumable on the held cards and as few others as it takes, or None."""
    others = [i for i in range(len(game.to_dict()["areas"]["hand"])) if i not in held]
    for more in range(3):  # no consumable takes more than three cards
        for added in itertools.combinations(others, more):
            action = UseConsumable(consumable, tuple(sorted([*held, *added])))
            if refusal(game, action) is None:
                return action
    return None


def possible_actions(game: Game) -> list[tuple[Any, str | None]]:
    """The moves the game allows here, each with why the API can't make it, or None."""
    known = set(game.legal_actions(Legality.BALATROBOT))
    held = None
    out = []
    for a in game.legal_actions(Legality.VANILLA):
        trusted = a in known
        if isinstance(a, UseConsumable) and a.target_indices:
            held = _held(game) if held is None else held
            if not set(held) <= set(a.target_indices):
                # jackdaw's example leaves out a card that can't be deselected
                a, trusted = _with(game, a.card_index, held), True
                if a is None:
                    continue
        out.append((a, None if trusted else refusal(game, a)))
    return out


def legal_actions(game: Game) -> list[Any]:
    """The moves the API can make here."""
    out = [a for a, why in possible_actions(game) if why is None]
    if game.phase.name == "PACK_OPENING" and SkipPack() not in out:
        out += [SkipPack()] if _without_hand(game.to_dict()) else []
    return out


# Differences in jackdaw's catalogue that this repository's mod no longer has: `skip` waits for a tag's
# pack, and `play` for the round's total. One that comes back is a new difference.
FIXED_HERE = frozenset({"BB-SKIP-PACK", "BB-CASHOUT-RACE"})
KNOWN_DIFFERENCES = tuple(d for d in CATALOG if d.id not in FIXED_HERE)


class Lockstep(live.LiveAdapter):
    """A game played in one engine and followed by jackdaw, request by request.

    Every request goes to jackdaw's copy of the run first and then to the engine, and the two answers are
    compared field by field. A difference that `KNOWN_DIFFERENCES` doesn't explain stops the game."""

    def __init__(self, backend: Backend, **options: Any) -> None:
        super().__init__(backend, catalog=KNOWN_DIFFERENCES, **options)
        # requests both engines agreed on, by kind and phase
        self.agreed: Counter[tuple[str, str]] = Counter()

    def _lockstep(self, method: str, params: dict[str, Any], action: Any) -> dict:
        phase = self.game.phase.name
        view = super()._lockstep(method, params, action)
        self.agreed[kind_of(method, params), phase] += 1
        return view

    def get_legal_actions(self) -> list[Any]:
        ours = [a for a in legal_actions(self.game)]
        theirs = set(super().get_legal_actions())
        upstream = set(self.game.legal_actions(Legality.BALATROBOT))
        # jackdaw leaves out what its catalogue vetoes: only our own additions join its list
        return [a for a in ours if a in theirs or a not in upstream]

    def step(self, action: Any) -> Any:
        request = request_for(self.game, action)
        if request is None or self.game.bot_request(action) is not None:
            return super().step(action)
        try:
            self._lockstep(request[0], request[1], None)
        except RPCError as e:
            raise IllegalActionError(e.message) from e
        self.actions[type(action).__name__] += 1
        return self.state()
