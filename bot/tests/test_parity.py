"""BalatroBot's API, jackdaw's, and the checks that keep them the same."""

import json
import random

import pytest
from balatro_rl.engines import (
    FIXED_HERE,
    Jackdaw,
    Lockstep,
    Session,
    _held,
    _marked,
    _shown,
    legal_actions,
    request_for,
)
from balatro_rl.parity import cases, contract, lockstep
from balatro_rl.parity.coverage import probe
from balatro_rl.templates import Deck, Stake
from helpers import Faulty, some_seeds
from jackdaw.bridge.backend import BAD_REQUEST, RPCError, SimBackend
from jackdaw.bridge.deviations import CATALOG
from jackdaw.bridge.lockstep import Job
from jackdaw.core import Game, Legality
from jackdaw.engine.actions import BuyAndUse, SkipPack, UseConsumable

SEEDS = ["7K2M9QAB", "ZWCPL4NX", "AAAA1111", "Q8Q8Q8Q8"]


def test_the_mod_takes_every_request_jackdaw_takes():
    """If this fails, a bot trained in jackdaw can't play in Balatro: change both, or neither."""
    assert contract.compare(contract.read_api(), contract.jackdaw_api()) == []


def test_a_changed_request_is_found():
    here, jackdaw = contract.read_api(), contract.jackdaw_api()
    here["buy"] = {**here["buy"], "states": ["SHOP", "SELECTING_HAND"]}
    del here["reroll"]
    found = contract.compare(here, jackdaw)
    assert [(d.endpoint, d.what) for d in found] == [
        ("buy", "states"),
        ("reroll", "endpoint"),
    ]


def test_reading_an_endpoint():
    lua = """
return {
  name = "sell",
  schema = {
    joker = {
      type = "integer",
      required = false,
    },
    cards = {
      type = "array",
      items = "integer",
      required = true,
    },
  },
  requires_state = { G.STATES.SHOP, G.STATES.SELECTING_HAND },
}
"""
    e = contract.read_endpoint(lua)
    assert (e["name"], e["states"]) == ("sell", ["SELECTING_HAND", "SHOP"])
    assert e["params"] == {
        "joker": {"type": "integer", "required": False},
        "cards": {"type": "array", "items": "integer", "required": True},
    }
    commented = contract.read_endpoint(lua.replace("return {", "-- sells\nreturn {"))
    assert commented["code"] == e["code"]


def test_the_api_can_make_every_move_but_one():
    """Ankh bought and used with full joker slots is charged for and lost: `buy` refuses it."""
    cov = probe([(Deck.RED, Stake.WHITE), (Deck.GHOST, Stake.WHITE)], 60)
    assert cov.games == 60 and cov.decisions > 400
    assert {g.move for g in cov.gaps} <= {"BuyAndUse"}, cov.gaps
    json.dumps(cov.to_json())


@pytest.mark.parametrize("case", cases.CASES, ids=lambda c: c.name)
def test_the_scripted_cases_play_on_jackdaw(case):
    result = cases.play(case, Jackdaw())
    assert result.outcome == "agreed", result.detail


def test_the_cases_reach_every_request_that_1_5_2_refuses():
    """Upstream's API as jackdaw has it stops at each case that is about an added request."""
    refused = set()
    for case in cases.CASES:
        upstream = SimBackend()
        upstream.handle("menu", {})
        start = {"deck": case.deck, "stake": case.stake, "seed": case.seed}
        upstream.handle("start", start)
        try:
            for method, params in case.requests:
                before = upstream.view()
                out = upstream.handle(method, params)
        except RPCError:
            refused.add((method, before["state"]))
            continue
        if "buy a consumable and use it" == case.name:  # it takes no notice of `use`
            refused.add(("buy", "SHOP"))
        assert out
    assert refused >= {
        ("rearrange", "BLIND_SELECT"),
        ("rearrange", "ROUND_EVAL"),
        ("sell", "SMODS_BOOSTER_OPENED"),
        ("use", "SMODS_BOOSTER_OPENED"),
        ("use", "SELECTING_HAND"),
        ("reroll", "BLIND_SELECT"),
        ("buy", "SHOP"),
        ("pack", "SMODS_BOOSTER_OPENED"),
    }


def test_an_added_request_does_what_the_move_does():
    """Every kind of added move, on random runs: the request and the engine's own move agree."""
    rng, seen = random.Random(5), set()
    for seed in some_seeds(40):
        jackdaw = Jackdaw()
        jackdaw.handle("menu", {})
        start = {"deck": "GHOST", "stake": "WHITE", "seed": seed}
        jackdaw.handle("start", start)
        for _ in range(60):
            game = jackdaw.game
            assert game is not None
            upstream = set(game.legal_actions(Legality.BALATROBOT))
            added = [a for a in legal_actions(game) if a not in upstream]
            if game.phase.name == "GAME_OVER":
                break
            if added and rng.random() < 0.3:
                action = rng.choice(added)
            else:
                action = _onward(game)
            request = request_for(game, action)
            assert request is not None
            if action in added:
                seen.add(type(action).__name__)
            view = jackdaw.handle(*request)
            game.step(action)
            assert view == game.bot_view(), action
    assert {"SellCard", "BuyAndUse", "SwapJokersRight", "UseConsumable"} <= seen


def _onward(game: Game):
    from jackdaw.bridge.lockstep import SmartPolicy

    policy = SmartPolicy(explore=0.1)
    return policy.choose(game, legal_actions(game), random.Random(game.round))


def test_what_the_api_refuses_changes_nothing():
    jackdaw = Jackdaw()
    jackdaw.handle("menu", {})
    jackdaw.handle("start", {"deck": "RED", "stake": "WHITE", "seed": "AAAA1111"})
    before = jackdaw.view()
    for method, params in (
        ("sell", {"joker": 0}),
        ("sell", {"joker": 0, "consumable": 0}),
        ("sell", {"joker": "0"}),
        ("use", {"consumable": 0}),
        ("rearrange", {"jokers": [0]}),
        ("reroll", {}),
        ("buy", {"card": 0, "use": True}),
    ):
        with pytest.raises(RPCError):
            jackdaw.handle(method, params)
        assert jackdaw.view() == before, method


def test_lockstep_agrees_with_itself_and_reports_what_differs(tmp_path):
    jobs = [Job(s, "RED", "WHITE") for s in SEEDS]
    good = lockstep.run([Jackdaw(), Jackdaw()], jobs, tmp_path, max_steps=60)
    assert len(good.summary.results) == 4 and len(good.cases) == len(cases.CASES)
    assert not (good.new_differences() or good.unanswered or good.early())
    assert good.clean
    assert good.agreed["sell joker", "PACK_OPENING"] >= 1

    wrong = Faulty(miscounts_after=3)
    bad = lockstep.run([wrong], jobs[:2], tmp_path, cases=[], max_steps=60)
    found = bad.new_differences()
    assert found and "money" in found[0]["what"] and found[0]["bundle"]
    json.dumps(bad.to_json())

    # five steps are no whole game, and the report says so
    short = lockstep.run([Jackdaw()], jobs[:2], tmp_path, cases=[], max_steps=5)
    assert len(short.unplayed) == 2 and not short.clean


def test_a_case_that_differs_is_reported(tmp_path):
    result = cases.play(cases.CASES[0], Faulty(miscounts_after=4), tmp_path)
    assert result.outcome == "divergence" and "money" in result.detail


def test_a_lost_connection_is_no_difference(tmp_path):
    jobs = [Job(s, "RED", "WHITE") for s in SEEDS[:2]]
    report = lockstep.run([Faulty(dies_after=4)], jobs, tmp_path, cases=[])
    # the first game stopped, and without a restart nobody plays the second
    assert report.new_differences() == [] and not report.clean
    assert len(report.unanswered) + len(report.unplayed) == 2


@pytest.mark.parametrize("error", [ConnectionError, BaseException])
def test_a_session_goes_on_after_an_instance_breaks_down(tmp_path, error):
    """BaseException is what a panic in jackdaw's Rust raises."""
    faulty, back = Faulty(dies_after=6, dies_with=error), []

    def restart(k: int) -> None:
        back.append(k)
        faulty.dies_after = None

    jobs = [Job(s, "RED", "WHITE") for s in SEEDS[:2]]
    report = lockstep.run([faulty], jobs, tmp_path, restart=restart)
    assert back == [0] and not report.clean
    assert len(report.unanswered) + len(report.unplayed) == 1
    agreed = [c for c in report.cases if c.outcome == "agreed"]
    assert len(agreed) == len(cases.CASES) - 1 and len(report.summary.results) == 2


def test_an_answer_that_comes_too_early_is_reported(tmp_path):
    slow = Faulty(slow_after={"next_round": "use"})
    report = lockstep.run([slow], [], tmp_path)
    assert report.clean and report.early() == {"use (refused)": 2}


def test_ankh_is_not_bought_and_used_with_full_joker_slots():
    """It would be paid for and lost: the mod refuses it, and so does jackdaw behind the same API."""
    jackdaw = Jackdaw()
    jackdaw.handle("start", {"deck": "GHOST", "stake": "WHITE", "seed": "FF86I74E"})
    for method, params in (*cases._TO_SHOP, cases._RICH, *cases._add("j_joker")):
        view = jackdaw.handle(method, params)
    at = [c["key"] for c in view["shop"]["cards"]].index("c_ankh")

    def offered() -> bool:
        moves = legal_actions(Game(jackdaw._session.game()))
        return any(isinstance(a, BuyAndUse) and a.shop_index == at for a in moves)

    assert offered()
    for method, params in cases._add(*["j_joker"] * 4):
        view = jackdaw.handle(method, params)
    assert not offered()
    with pytest.raises(RPCError, match="free joker slot"):
        jackdaw.handle("buy", {"card": at, "use": True})
    assert jackdaw.handle("gamestate", {}) == view


def test_the_inventory_can_be_reordered_at_blind_select():
    jackdaw = Jackdaw()
    jackdaw.handle("start", {"deck": "RED", "stake": "WHITE", "seed": "TEST123"})
    asked = (*cases._TO_SHOP, *cases._add("c_hermit", "c_pluto"), ("next_round", {}))
    for method, params in asked:
        jackdaw.handle(method, params)
    view = jackdaw.handle("rearrange", {"consumables": [1, 0]})
    assert [c["key"] for c in view["consumables"]["cards"]] == ["c_pluto", "c_hermit"]
    with pytest.raises(RPCError):
        jackdaw.handle("rearrange", {"consumables": [0, 0]})


def test_requests_that_the_mod_refuses_are_refused():
    jackdaw = Jackdaw()
    jackdaw.handle("start", {"deck": "RED", "stake": "WHITE", "seed": "5XPL5QQU"})
    for method, params in (*cases._TO_SHOP, cases._RICH):
        view = jackdaw.handle(method, params)
    for params in (
        {"card": 0, "use": True, "pack": 0},
        {"card": 99, "use": True},
        {"card": -1, "use": True},
        {"card": 99},
        {"card": 0, "use": 1},
    ):
        with pytest.raises(RPCError):
            jackdaw.handle("buy", params)
    assert jackdaw.handle("gamestate", {}) == view
    # what the mod doesn't know, it ignores
    used = jackdaw.handle("buy", {"card": 0, "use": True, "note": 1})
    assert used["consumables"]["count"] == 0


def test_refusals_are_the_mod_s():
    """In order, in one run: 0 passes, a code is what the mod answers, None is any refusal."""
    jackdaw = Jackdaw()
    jackdaw.handle("start", {"deck": "RED", "stake": "WHITE", "seed": "TEST123"})
    for method, params in (*cases._TO_SHOP, cases._RICH):
        jackdaw.handle(method, params)
    for method, params in cases._add("c_aura", "c_strength", "j_joker", "j_joker"):
        jackdaw.handle(method, params)
    for method, params, code in (
        ("buy", {"pack": 0, "use": True}, BAD_REQUEST),
        ("buy", {"voucher": 0, "use": True}, BAD_REQUEST),
        ("buy", {"card": 0, "use": 1}, BAD_REQUEST),
        ("buy", {"card": 99, "use": True}, BAD_REQUEST),
        ("buy", {"card": "0", "use": True}, BAD_REQUEST),
        ("buy", {"card": 0.5}, BAD_REQUEST),
        ("sell", {"joker": True}, BAD_REQUEST),
        ("next_round", {}, 0),
        ("rearrange", {"consumables": [True, False]}, BAD_REQUEST),
        ("rearrange", {"jokers": [True, False]}, BAD_REQUEST),
        ("sell", {"joker": True}, BAD_REQUEST),
        ("sell", {"joker": 99}, BAD_REQUEST),
        ("rearrange", {"consumables": [1, 0], "note": 1}, 0),
        ("select", {}, 0),
        ("use", {"consumable": 0, "cards": [1, 1]}, BAD_REQUEST),  # Strength
        ("use", {"consumable": 1, "cards": [2, 2]}, BAD_REQUEST),  # Aura
        ("use", {"consumable": 1, "cards": [1, 2]}, BAD_REQUEST),
        ("use", {"consumable": 1, "cards": [99]}, BAD_REQUEST),
        ("use", {"consumable": 1, "cards": [[1]]}, BAD_REQUEST),
        ("use", {"consumable": 1}, BAD_REQUEST),
        ("use", {"consumable": 0, "cards": [1, 2]}, 0),
        ("use", {"consumable": 0, "cards": [2]}, 0),
    ):
        if code == 0:
            jackdaw.handle(method, params)
            continue
        before = jackdaw.view()
        with pytest.raises(RPCError) as e:
            jackdaw.handle(method, params)
        assert code in (None, e.value.code), (method, params, e.value)
        assert jackdaw.view() == before


def test_a_negative_joker_in_a_pack_brings_one_slot():
    jackdaw = Jackdaw()
    case = next(c for c in cases.CASES if c.name.startswith("pick a Negative"))
    jackdaw.handle("start", {"deck": "RED", "stake": "WHITE", "seed": case.seed})
    for method, params in case.requests[:-1]:
        jackdaw.handle(method, params)
    game = jackdaw.game
    assert game
    snapshot = game.to_dict()
    for slots, picked in ((4, False), (5, True)):
        snapshot["game"]["joker_slots"] = slots
        game.replace_state(snapshot)
        session = Session.from_game(game._g)
        for more in (
            {},
            {"skip": False},
            {"targets": []},
            {"targets": [1, 1]},
            {"targets": [0.0]},
        ):
            ok, _ = session.check("pack", json.dumps({"card": 0, **more}))
            assert ok is picked, more


def test_a_pack_whose_hand_is_gone_can_be_skipped():
    jackdaw = Jackdaw()
    case = next(c for c in cases.CASES if c.name.startswith("use a Tarot card on the"))
    jackdaw.handle("start", {"deck": "RED", "stake": "WHITE", "seed": case.seed})
    opened = next(i for i, (_, p) in enumerate(case.requests) if "pack" in (p or {}))
    for method, params in case.requests[: opened + 1]:
        jackdaw.handle(method, params)
    game = jackdaw.game
    assert game
    snapshot = game.to_dict()
    areas = snapshot["areas"]
    assert areas["hand"] and snapshot["pack"]["kind"] == "Arcana"
    for deck in ([*areas["deck"], *areas["hand"]], []):
        areas["deck"], areas["hand"] = deck, []
        game.replace_state(snapshot)
        assert legal_actions(game).count(SkipPack()) == 1
        session = Session.from_game(game._g)
        assert session.check("pack", json.dumps({"skip": True}))[0]
        # an empty list says nothing
        ok, view = session.call("pack", json.dumps({"skip": True, "targets": []}))
        assert ok and json.loads(view)["state"] == "SHOP"
        left = Game(session.game()).to_dict()
        assert left["pack"] is None
        assert left["areas"]["deck"] == deck
        assert left["game"]["hand_size"] == snapshot["game"]["hand_size"]


def test_a_consumable_that_costs_too_much_is_a_bad_request():
    jackdaw = Jackdaw()
    jackdaw.handle("start", {"deck": "RED", "stake": "WHITE", "seed": "TEST123"})
    for method, params in cases._TO_SHOP:
        jackdaw.handle(method, params)
    shop = jackdaw.view()["shop"]["cards"]
    at = next(i for i, c in enumerate(shop) if c["set"] in ("TAROT", "PLANET"))
    jackdaw.handle("set", {"money": 0})
    with pytest.raises(RPCError) as e:
        jackdaw.handle("buy", {"card": at, "use": True})
    assert e.value.code == BAD_REQUEST


def test_cerulean_bell_s_card_must_be_among_those_given():
    jackdaw = Jackdaw()
    jackdaw.handle("start", {"deck": "RED", "stake": "WHITE", "seed": "TEST123"})
    jackdaw.handle("select", {})
    for method, params in cases._add("c_aura", "c_strength"):
        jackdaw.handle(method, params)
    game = jackdaw.game
    assert game
    snapshot = game.to_dict()
    snapshot["game"]["consumable_slots"] = 3
    snapshot["areas"]["hand"][3]["ability"]["forced_selection"] = True
    game.replace_state(snapshot)
    marked = Session.from_game(game._g)
    for method, params in cases._add("c_cryptid"):
        assert marked.call(method, json.dumps(params))[0]
    for i in (3, 5):
        snapshot["areas"]["hand"][i]["ability"]["forced_selection"] = True
    game.replace_state(snapshot)

    def refused(session: Session, cards: list[int]) -> list[bool]:
        asked = [json.dumps({"consumable": i, "cards": cards}) for i in (0, 1)]
        return [not session.check("use", a)[0] for a in asked]

    # Cryptid's copies carry the mark and are not selected
    assert marked.call("use", json.dumps({"consumable": 2, "cards": [3]}))[0]
    run = Game(marked.game()).to_dict()
    held = [bool(c["ability"]["forced_selection"]) for c in run["areas"]["hand"]]
    assert sum(held) == 3
    chosen, copy = held.index(True), len(held) - 1 - held[::-1].index(True)
    assert refused(marked, [chosen]) == [False, False]
    assert refused(marked, [copy]) == [True, True]
    # Death's copy is selected like the card itself: Strength takes two cards, Aura one
    both = Session.from_game(game._g)
    for cards in ([2], [3], [5]):
        assert refused(both, cards) == [True, True]
    assert refused(both, [3, 5]) == [True, False]


def test_death_s_copy_of_cerulean_bell_s_card_stays_selected():
    jackdaw = Jackdaw()
    jackdaw.handle("start", {"deck": "RED", "stake": "WHITE", "seed": "TEST123"})
    jackdaw.handle("select", {})
    for method, params in cases._add("c_death", "c_devil"):
        jackdaw.handle(method, params)
    game = jackdaw.game
    assert game
    snapshot = game.to_dict()
    snapshot["game"]["consumable_slots"] = 3
    snapshot["areas"]["hand"][5]["ability"]["forced_selection"] = True
    game.replace_state(snapshot)
    session = Session.from_game(game._g)
    for method, params in cases._add("c_hermit"):
        assert session.call(method, json.dumps(params))[0]

    def use(at: int = 0, **params) -> list[int]:
        ok, text = session.call("use", json.dumps({"consumable": at, **params}))
        assert ok, text
        cards = json.loads(text)["hand"]["cards"]
        return [i for i, c in enumerate(cards) if (c["state"] or {}).get("highlight")]

    def devil_s_targets(at: int) -> set[tuple[int, ...]]:
        """What the moves offered would do with The Devil, which takes one card."""
        offered = legal_actions(Game(session.game()))
        devil = [a for a in offered if getattr(a, "card_index", None) == at]
        return {a.target_indices for a in devil if type(a) is UseConsumable}

    assert devil_s_targets(1) == {(5,)}
    assert use(cards=[3, 5]) == [3, 5]
    for _ in range(2):
        one = json.dumps({"consumable": 0, "cards": [3]})
        assert not session.check("use", one)[0] and devil_s_targets(0) == set()
        if (
            len(json.loads(session.call("gamestate", "{}")[1])["consumables"]["cards"])
            > 1
        ):
            # jackdaw by itself would show the first only
            assert use(1) == [3, 5]


def _under_bell(marked: int, *keys: str, seed: str = "TEST123") -> Session:
    """A hand with one card that Cerulean Bell holds selected, and these consumables."""
    jackdaw = Jackdaw()
    jackdaw.handle("start", {"deck": "RED", "stake": "WHITE", "seed": seed})
    jackdaw.handle("select", {})
    game = jackdaw.game
    assert game
    snapshot = game.to_dict()
    snapshot["game"]["consumable_slots"] = len(keys)
    snapshot["areas"]["hand"][marked]["ability"]["forced_selection"] = True
    game.replace_state(snapshot)
    session = Session.from_game(game._g)
    for method, params in cases._add(*keys):
        assert session.call(method, json.dumps(params))[0]
    return session


def _use(session: Session, consumable: int, *cards: int) -> list[int]:
    """Use a consumable; the hand cards shown as selected after it."""
    given = {"cards": list(cards)} if cards else {}
    asked = json.dumps({"consumable": consumable, **given})
    ok, text = session.call("use", asked)
    assert ok, text
    return _shown(Game(session.game()))


def test_the_card_that_is_left_of_two_selected_ones_stays_selected():
    """Immolate destroys five cards at random: here the first of the two, and not the second."""
    for seed in some_seeds(60):
        session = _under_bell(5, "c_death", "c_immolate", seed=seed)
        assert _use(session, 0, 0, 5) == [0, 5]
        before = Game(session.game()).to_dict()["areas"]["hand"]
        shown = _use(session, 0)
        after = Game(session.game()).to_dict()["areas"]["hand"]
        left = [c["sort_id"] for c in after]
        if before[0]["sort_id"] not in left and before[5]["sort_id"] in left:
            assert shown == [left.index(before[5]["sort_id"])]
            return
    raise AssertionError("no seed in which only the second card is left")


def test_both_selected_cards_have_to_be_given():
    session = _under_bell(5, "c_death", "c_hanged_man")
    assert _use(session, 0, 3, 5) == [3, 5]
    for cards, ok in (([3], False), ([5], False), ([3, 5], True)):
        asked = json.dumps({"consumable": 0, "cards": cards})
        assert session.check("use", asked)[0] is ok


def test_a_copy_that_cryptid_left_unselected_stays_so():
    session = _under_bell(3, "c_cryptid", "c_hermit", "c_death")
    assert _use(session, 0, 3) == [3]
    run = Game(session.game())
    copies = _marked(run)[1:]
    # The Hermit ignores cards given to it
    assert len(copies) == 2 and _use(session, 0, *copies) == [3]
    for odd in (1, [0.5], ["a"], {}):
        asked = json.dumps({"consumable": 0, "cards": odd})
        ok, error = session.call("use", asked)
        assert not ok and json.loads(error)["code"] == BAD_REQUEST
    # a copy in front of the selected card: Death still takes that one and another
    last = len(run.to_dict()["areas"]["hand"]) - 1
    order = json.dumps({"hand": [last, *range(last)]})
    assert session.call("rearrange", order)[0]
    moved = Game(session.game())
    held = _held(moved)
    assert held == [4]
    death = [a for a in legal_actions(moved) if type(a) is UseConsumable]
    assert death and all(4 in a.target_indices for a in death)


def test_an_added_request_keeps_the_session(tmp_path):
    """Where it may save, and the moves it offers."""
    jackdaw = Jackdaw(fs_root=tmp_path)
    jackdaw.handle("start", {"deck": "RED", "stake": "WHITE", "seed": "TEST123"})
    for method, params in (*cases._TO_SHOP, *cases._add("j_joker"), ("next_round", {})):
        jackdaw.handle(method, params)
    sale = next(a for a in jackdaw.legal_actions() if type(a).__name__ == "SellCard")
    assert jackdaw.request_for(sale) == ("sell", {"joker": 0})
    jackdaw.handle("sell", {"joker": 0})
    with pytest.raises(RPCError):
        jackdaw.handle("save", {"path": "/tmp/outside.jkr"})


_JOKER = """
    joker = {
      type = "integer",
      required = false, -- once: required = true
    },"""


@pytest.mark.parametrize(
    "schema",
    [
        '{ target = { type = "integer", required = true } }',
        '{\n    target = { type = "integer" },' + _JOKER + "\n  }",
        "{" + _JOKER + '\n    target = { type = "integer" },\n  }',
        "{" + _JOKER + '\n    target={type="integer",required=true},\n  }',
        "{" + _JOKER + '\n     target = { type = "integer" },\n  }',
        "{" + _JOKER + '\n    ["target"] = { type = "integer" },\n  }',
        "{" + _JOKER.replace("required", '["required"]') + "\n  }",
        "{" + _JOKER + '\n    [("target")] = { type = "integer" },\n  }',
        "{" + _JOKER.replace("required", 'description = \'"\', ["required"]') + "\n  }",
    ],
)
def test_a_schema_that_can_t_be_read_is_an_error(schema):
    lua = 'return {\n  name = "sell",\n  schema = %s,\n  requires_state = nil,\n}\n'
    with pytest.raises(ValueError, match="schema"):
        contract.read_endpoint(lua % schema)
    plain = contract.read_endpoint(lua % ("{" + _JOKER + "\n  }"))
    assert plain["params"] == {"joker": {"type": "integer", "required": False}}
    quoted = lua.replace('"sell"', "'sell'") % ("{" + _JOKER + "\n  }")
    assert contract.read_endpoint(quoted)["name"] == "sell"
    dashes = "      description = 'x -- note', required = true,\n    },"
    dashed = contract.read_endpoint(
        lua
        % (
            "{"
            + _JOKER.replace("required = false,", "").replace("    },", dashes)
            + "\n  }"
        )
    )
    assert dashed["params"]["joker"]["required"]
    told = _JOKER.replace(
        "    },", "      description = '[old] required = true',\n    },"
    )
    assert (
        contract.read_endpoint(lua % ("{" + told + "\n  }"))["params"]
        == plain["params"]
    )


def test_what_is_fixed_here_is_no_known_difference():
    assert FIXED_HERE <= {d.id for d in CATALOG}
    known = {d.id for d in Lockstep(Jackdaw())._catalog}
    assert not known & FIXED_HERE
