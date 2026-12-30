"""Playing through BalatroBot's API and the parity checks, against jackdaw's stand-in for the game."""

import json

import pytest
import torch
from balatro_rl import checkpoint
from balatro_rl.client import BalatroError
from balatro_rl.evaluate import REAL, SIMULATOR, GameRecord, play_seeds, summary
from balatro_rl.live import FIXED_HERE, Player, RealGame
from balatro_rl.parity import contract, lockstep
from balatro_rl.parity.coverage import probe
from balatro_rl.stats import mcnemar, wilson
from balatro_rl.templates import Deck, Stake
from helpers import tiny
from jackdaw.bridge.backend import RPCError, SimBackend
from jackdaw.bridge.deviations import CATALOG
from jackdaw.bridge.lockstep import Job

SEEDS = ["7K2M9QAB", "ZWCPL4NX", "AAAA1111", "Q8Q8Q8Q8", "1234567", "HELL9"]


@pytest.fixture(scope="module")
def policy():
    torch.manual_seed(3)
    return checkpoint.new_policy(tiny())


def test_a_game_through_the_api_is_the_game_in_the_simulator(policy):
    """The same policy on the same seeds ends in the same place both ways."""
    exp = tiny()
    spec = exp.env_spec(exp.stages[0])
    direct = play_seeds(policy, spec, Deck.BLUE, Stake.WHITE, SEEDS, envs=4)
    assert [r.seed for r in direct] == SEEDS
    player = Player(policy, exp.rules, SimBackend())
    for want in direct:
        got = player.play(Deck.BLUE, Stake.WHITE, want.seed)
        assert got.finished, got.detail
        r = got.record
        assert (r.won, r.ante, r.blinds) == (want.won, want.ante, want.blinds)


class Tampered:
    """The simulator, but it reports one dollar too many after a few requests."""

    simulator = False

    def __init__(self) -> None:
        self.inner, self.count = SimBackend(), 0

    def handle(self, method, params):
        out = self.inner.handle(method, params)
        self.count += method not in ("menu", "gamestate")
        if self.count > 3 and isinstance(out, dict) and "money" in out:
            out = {**out, "money": out["money"] + 1}
        return out


def test_a_difference_from_the_simulator_stops_the_game(policy, tmp_path):
    player = Player(policy, tiny().rules, Tampered(), bundles=tmp_path)
    player.adapter._recheck = 0.0
    game = player.play(Deck.RED, Stake.WHITE, SEEDS[0])
    assert (game.outcome, game.finished, game.record.won) == (
        "divergence",
        False,
        False,
    )
    assert "money" in game.detail and game.record.engine == REAL
    assert game.bundle and list(tmp_path.iterdir())
    json.dumps(game.to_json())


class Broken:
    simulator = False

    def handle(self, method, params):
        raise ConnectionError("the game closed")


def test_a_lost_connection_is_an_error_and_not_a_loss(policy):
    game = Player(policy, tiny().rules, Broken()).play(
        Deck.RED, Stake.WHITE, "AAAA1111"
    )
    assert (game.outcome, game.record.reason) == ("error", "error")


def test_a_game_that_dies_half_way_is_an_error_too(policy):
    class Dies(Tampered):
        def handle(self, method, params):
            if self.count >= 3:
                raise ConnectionError("the game closed")
            self.count += 1
            return self.inner.handle(method, params)

    game = Player(policy, tiny().rules, Dies()).play(Deck.RED, Stake.WHITE, "AAAA1111")
    assert (game.outcome, game.finished) == ("error", False)


def test_errors_of_the_api_keep_their_code():
    class Client:
        host, port = "127.0.0.1", 1

        def call(self, method, params=None):
            error = {"code": -32002, "message": "no", "data": {"name": "INVALID_STATE"}}
            raise BalatroError(method, params or {}, error)

    with pytest.raises(RPCError) as e:
        RealGame(Client()).handle("play", {"cards": [0]})  # ty: ignore[invalid-argument-type]
    assert (e.value.code, e.value.data["name"]) == (-32002, "INVALID_STATE")


# ---- parity ------------------------------------------------------------------------------------------


def test_the_mod_takes_every_request_the_simulator_takes():
    """If this fails, a bot trained in the simulator can't play here: change both, or neither."""
    assert contract.compare(contract.read_api(), contract.simulator_api()) == []


def test_a_changed_request_is_found():
    here, sim = contract.read_api(), contract.simulator_api()
    here["buy"] = {**here["buy"], "states": ["SHOP", "SELECTING_HAND"]}
    del here["reroll"]
    found = contract.compare(here, sim)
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


def test_the_probe_finds_moves_the_api_cannot_make():
    cov = probe([(Deck.RED, Stake.WHITE), (Deck.GHOST, Stake.WHITE)], 40)
    assert cov.games == 40 and cov.decisions > 400
    found = {(g.move, g.phase) for g in cov.gaps}
    assert ("BuyAndUse", "SHOP") in found
    assert ("SellCard:jokers", "BLIND_SELECT") in found
    json.dumps(cov.to_json())


def test_lockstep_agrees_with_itself_and_reports_what_differs(tmp_path):
    jobs = [Job(s, "RED", "WHITE") for s in SEEDS[:4]]
    good = lockstep.run([SimBackend(), SimBackend()], jobs, tmp_path, max_steps=60)
    assert len(good.results) == 4 and lockstep.findings(good) == []

    import balatro_rl.parity.lockstep as module

    class Quick(module.LiveAdapter):
        recheck = 0.0  # ty: ignore[invalid-assignment]

    with pytest.MonkeyPatch.context() as m:
        m.setattr(module, "LiveAdapter", Quick)
        bad = lockstep.run([Tampered()], jobs[:2], tmp_path, max_steps=60)
    found = lockstep.findings(bad)
    assert found and "money" in found[0]["what"] and found[0]["bundle"]


def test_known_differences_we_fixed_are_still_in_the_catalogue():
    assert FIXED_HERE <= {d.id for d in CATALOG}


# ---- results -----------------------------------------------------------------------------------------


def record(won: bool, engine: str = SIMULATOR) -> GameRecord:
    return GameRecord("A", "RED", "WHITE", engine, won, 3, 7, 50)


def test_the_two_engines_are_never_pooled():
    s = summary([record(True), record(False), record(False)])
    assert (s["wins"], s["games"], s["engine"]) == (1, 3, SIMULATOR)
    with pytest.raises(ValueError, match="not one evaluation"):
        summary([record(True), record(True, REAL)])


def test_intervals_and_the_paired_test():
    lo, hi = wilson(50, 100)
    assert (round(lo, 3), round(hi, 3)) == (0.404, 0.596)
    assert wilson(0, 0) == (0.0, 1.0)
    a = [True] * 8 + [False] * 2 + [True] * 5
    b = [False] * 8 + [True] * 2 + [True] * 5
    t = mcnemar(a, b)
    assert (t["only_a"], t["only_b"]) == (8, 2)
    assert t["p"] == pytest.approx(2 * (1 + 10 + 45) / 1024)
    assert mcnemar([True], [True])["p"] == 1.0
