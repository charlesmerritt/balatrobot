"""BalatroBot's API, jackdaw's, and the checks that keep them the same."""

import json
import random

import pytest
from balatro_rl.engines import (
    FIXED_HERE,
    Jackdaw,
    Lockstep,
    legal_actions,
    request_for,
)
from balatro_rl.parity import cases, contract, lockstep
from balatro_rl.parity.coverage import probe
from balatro_rl.seeds import random_seed
from balatro_rl.templates import Deck, Stake
from helpers import Faulty
from jackdaw.bridge.backend import RPCError, SimBackend
from jackdaw.bridge.deviations import CATALOG
from jackdaw.bridge.lockstep import Job
from jackdaw.core import Game, Legality
from jackdaw.engine.actions import BuyAndUse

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
    for _ in range(40):
        jackdaw = Jackdaw()
        jackdaw.handle("menu", {})
        start = {"deck": "GHOST", "stake": "WHITE", "seed": random_seed()}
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
    assert good.clean and not good.early()
    assert good.agreed["sell joker", "PACK_OPENING"] >= 1

    wrong = Faulty(miscounts_after=3)
    bad = lockstep.run([wrong], jobs[:2], tmp_path, cases=[], max_steps=60)
    found = bad.new_differences()
    assert found and "money" in found[0]["what"] and found[0]["bundle"]
    json.dumps(bad.to_json())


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
    report = lockstep.run([faulty], jobs, tmp_path, max_steps=30, restart=restart)
    assert back == [0] and not report.clean
    assert len(report.unanswered) + len(report.unplayed) == 1
    agreed = [c for c in report.cases if c.outcome == "agreed"]
    assert len(agreed) == len(cases.CASES) - 1 and len(report.summary.results) == 2


def test_an_answer_that_comes_too_early_is_reported(tmp_path):
    slow = Faulty(slow_after={"next_round": "use"})
    report = lockstep.run([slow], [], tmp_path)
    assert report.clean and report.early() == {"use (refused)": 1}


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


def test_what_is_fixed_here_is_no_known_difference():
    assert FIXED_HERE <= {d.id for d in CATALOG}
    known = {d.id for d in Lockstep(Jackdaw())._catalog}
    assert not known & FIXED_HERE
