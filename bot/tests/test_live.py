"""Playing through BalatroBot's API and the parity checks, against jackdaw's stand-in for the game."""

import json
import threading
import time

import numpy as np
import pytest
import torch
from balatro_rl import checkpoint
from balatro_rl.client import BalatroError
from balatro_rl.env import NUM_SUBSETS, OBS_FIELDS, VecEnv, move_label
from balatro_rl.evaluate import REAL, SIMULATOR, GameRecord, play_seeds, summary
from balatro_rl.live import DEVIATIONS, FIXED_HERE, LiveGame, Player, RealGame, play_all
from balatro_rl.parity import contract, lockstep
from balatro_rl.parity.coverage import probe
from balatro_rl.seeds import random_seed
from balatro_rl.stats import mcnemar, wilson
from balatro_rl.templates import Deck, Stake
from helpers import tiny
from jackdaw.bridge.backend import RPCError, SimBackend
from jackdaw.bridge.deviations import CATALOG
from jackdaw.bridge.live import LiveAdapter, VetoedActionError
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
        assert r.decisions == want.decisions


def test_random_play_through_the_api_is_the_same_game_step_by_step():
    """Every kind of move, sorting included: after each one both ways show the same state."""
    exp = tiny(rules={"skip_forced": False, "previews": False})
    spec = exp.env_spec(exp.stages[0])
    rng, moves, ended = np.random.default_rng(1), set(), 0
    for seed in [random_seed() for _ in range(12)]:
        direct = VecEnv(1, spec, threads=1, auto_reset=False)
        direct.reset_one(0, seed, Deck.RED.key, 1)
        direct.observe()
        api = LiveAdapter(SimBackend(), catalog=DEVIATIONS)
        api.start("RED", "WHITE", seed)
        twin = VecEnv(1, spec, threads=1, auto_reset=False)
        twin.restore(0, json.dumps(api.game.to_dict()))
        twin.observe()
        for _ in range(250):
            for name, _, _ in OBS_FIELDS:
                same = np.array_equal(
                    getattr(direct.obs, name), getattr(twin.obs, name)
                )
                assert same, (seed, name)
            legal = np.flatnonzero(direct.obs.mask[0])
            plays, other = (
                legal[legal < 2 * NUM_SUBSETS],
                legal[legal >= 2 * NUM_SUBSETS],
            )
            pick = (
                other
                if len(other) and (not len(plays) or rng.random() < 0.5)
                else plays
            )
            move = int(rng.choice(pick))
            moves.add(move_label(move).split("[")[0])
            request = twin.bot_request(0, move)
            if request is not None:
                try:
                    api.request(request[0], request[1])
                except VetoedActionError:
                    break
            done = bool(direct.step(np.array([move])).done[0])
            twin.step(np.array([move]))
            if done:
                assert api.done
                ended += 1
                break
            if request is not None:
                twin.restore(0, json.dumps(api.game.to_dict()), same_run=True)
                twin.observe()
    assert ended > 6 and any(m.startswith("sort") for m in moves), moves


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


class FakeClient:
    """A client that answers from a list; an exception in it is raised."""

    host, port = "127.0.0.1", 1

    def __init__(self, *answers) -> None:
        self.answers, self.calls = list(answers), []

    def call(self, method, params=None):
        self.calls.append((method, time.monotonic()))
        a = self.answers.pop(0)
        if isinstance(a, Exception):
            raise a
        return a


def refusal(code: int = -32002) -> BalatroError:
    return BalatroError("m", {}, {"code": code, "message": "no", "data": {"name": "X"}})


def test_start_waits_for_the_main_menu():
    client = FakeClient(refusal(), refusal(), {"state": "BLIND_SELECT"})
    assert RealGame(client, pause=0.0).handle("start", {}) == {"state": "BLIND_SELECT"}  # ty: ignore[invalid-argument-type]
    client = FakeClient(refusal(), {})
    with pytest.raises(RPCError):  # any other refusal is an answer
        RealGame(client, pause=0.0).handle("play", {})  # ty: ignore[invalid-argument-type]


def test_cash_out_waits_for_the_round_s_total():
    client = FakeClient({}, {})
    game = RealGame(client, pause=0.2)  # ty: ignore[invalid-argument-type]
    game.handle("play", {})
    game.handle("cash_out", {})
    (_, played), (_, cashed) = client.calls
    assert cashed - played >= 0.19


class FakeSeat:
    def __init__(self, outcomes: dict[str, list[str]], restarts: bool = True) -> None:
        self.outcomes, self.restarts, self.restarted = outcomes, restarts, 0

    def play(self, seed: str) -> LiveGame:
        outcome = self.outcomes[seed].pop(0)
        steps = 0 if outcome == "dead" else 5
        r = GameRecord(seed, "RED", "WHITE", REAL, outcome == "won", 1, 0, steps)
        outcome = "error" if outcome == "dead" else outcome
        return LiveGame(r, outcome)

    def restart(self) -> None:
        self.restarted += 1
        if not self.restarts:
            raise RuntimeError("no")


def test_a_broken_game_is_played_again_and_a_divergence_is_not():
    seat = FakeSeat({"A": ["error", "won"], "B": ["divergence", "won"], "C": ["lost"]})
    games, broken = play_all(["A", "B", "C"], [seat])
    assert [(g.record.seed, g.outcome) for g in games] == [
        ("A", "won"),
        ("B", "divergence"),
        ("C", "lost"),
    ]
    assert (len(broken), seat.restarted) == (1, 1)


def test_a_game_that_always_breaks_at_the_policy_s_move_is_not_won():
    seat = FakeSeat({"A": ["error"] * 9, "B": ["won"]})
    games, broken = play_all(["A", "B"], [seat], tries=2)
    assert [(g.outcome, g.finished) for g in games] == [("error", False), ("won", True)]
    assert (len(broken), seat.restarted) == (2, 2)


def test_leaving_an_evaluation_starts_no_new_instances():
    seat = FakeSeat({"A": ["error"] * 9})
    playing, left = threading.Event(), threading.Event()
    real = seat.play

    def play(seed: str) -> LiveGame:
        playing.set()
        left.wait(5)
        return real(seed)

    def interrupted(self, timeout=None):
        playing.wait(5)
        raise KeyboardInterrupt

    with pytest.MonkeyPatch.context() as m:
        m.setattr(seat, "play", play)
        m.setattr(threading.Thread, "join", interrupted)
        with pytest.raises(KeyboardInterrupt):
            play_all(["A"], [seat])
    left.set()
    time.sleep(0.3)
    assert seat.restarted == 0


def test_a_game_that_never_starts_fails_the_evaluation():
    with pytest.raises(RuntimeError, match="only 0 of 1"):
        play_all(["A"], [FakeSeat({"A": ["dead"] * 9})], tries=2)
    with pytest.raises(RuntimeError, match="did not come back"):
        play_all(["A"], [FakeSeat({"A": ["error"] * 9}, restarts=False)])


def test_errors_of_the_api_keep_their_code():
    with pytest.raises(RPCError) as e:
        RealGame(FakeClient(refusal())).handle("play", {})  # ty: ignore[invalid-argument-type]
    assert (e.value.code, e.value.data["name"]) == (-32002, "X")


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


def test_a_lost_connection_in_lockstep_is_no_difference(tmp_path):
    class Dies(Tampered):
        def handle(self, method, params):
            if self.count >= 3:
                raise ConnectionError("the game closed")
            self.count += 1
            return self.inner.handle(method, params)

    jobs = [Job(s, "RED", "WHITE") for s in SEEDS[:3]]
    summary = lockstep.run([Dies()], jobs, tmp_path, max_steps=60)
    assert [r.outcome for r in summary.results] == ["error"]  # and the seat is out
    assert lockstep.findings(summary) == []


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
