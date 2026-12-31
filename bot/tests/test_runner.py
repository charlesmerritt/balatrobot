"""GameRunner loop with a scripted fake client (no game instance)."""

import pytest
from balatro_rl.actions import Action, Decision, ExpertPolicy
from balatro_rl.client import BalatroError
from balatro_rl.runner import GameRunner, InfraError
from balatro_rl.state import parse


def gs(state, won=False, ante=1):
    return {
        "state": state,
        "won": won,
        "ante_num": ante,
        "round_num": 1,
        "money": 4,
        "hand": {"cards": [], "limit": 8},
    }


class FakeClient:
    """Each call pops the next scripted response for that method."""

    def __init__(self, script):
        self.script = script  # list of (method, response or exception)
        self.calls = []
        self.state = gs("BLIND_SELECT")

    def new_run(self, deck, stake, seed=None):
        self.seed = seed
        return self.state

    def call(self, method, params=None):
        self.calls.append((method, params))
        if method == "gamestate":
            return self.state
        m, resp = self.script.pop(0)
        assert m == method, (m, method)
        if isinstance(resp, Exception):
            raise resp
        self.state = resp
        return resp


class OneShot:
    """Generator offering select (blind), cash_out, else a single 'play'."""

    def decide(self, g):
        run = parse(g)
        if g["state"] == "BLIND_SELECT":
            c = [
                Action("select", [("select", {})], "select", {"value": 1}),
                Action("skip", [("skip", {})], "skip", {"value": 2}),
            ]
        else:
            c = [Action("cash_out", [("cash_out", {})], "cash_out", {"value": 1})]
        return Decision(g["state"], run, c)


def test_lost_ante8_boss_with_won_flag_is_a_loss():
    # the game sets G.GAME.won even when the ante-8 boss round is lost
    fc = FakeClient([("skip", gs("GAME_OVER", won=True, ante=8))])
    r = GameRunner(fc, OneShot(), ExpertPolicy()).play("RED", "WHITE", "t1")
    assert not r.won and r.ante == 8


def test_real_win_stops_the_loop():
    fc = FakeClient([("skip", gs("ROUND_EVAL", won=True, ante=8))])
    r = GameRunner(fc, OneShot(), ExpertPolicy()).play("RED", "WHITE", "t2")
    assert r.won


def test_error_bans_action_and_redecides():
    err = BalatroError(
        "skip", {}, {"code": -32003, "message": "nope", "data": {"name": "NOT_ALLOWED"}}
    )
    fc = FakeClient([("skip", err), ("select", gs("GAME_OVER"))])
    r = GameRunner(fc, OneShot(), ExpertPolicy()).play("RED", "WHITE", "t3")
    assert r.errors == 1 and not r.won
    assert [m for m, _ in fc.calls if m != "gamestate"] == ["skip", "select"]


def test_transport_failure_is_infra():
    fc = FakeClient([("skip", ConnectionError("timed out"))])
    with pytest.raises(InfraError):
        GameRunner(fc, OneShot(), ExpertPolicy()).play("RED", "WHITE", "t4")


def test_seed_is_passed_but_hidden_from_generator():
    seen = []

    class Spy(OneShot):
        def decide(self, g):
            seen.append("seed" in g)
            return super().decide(g)

    fc = FakeClient([("skip", gs("GAME_OVER"))])
    fc.state = dict(gs("BLIND_SELECT"), seed="ABCD1234")
    r = GameRunner(fc, Spy(), ExpertPolicy()).play(
        "RED", "WHITE", "t5", seed="ABCD1234"
    )
    assert fc.seed == "ABCD1234" and r.seed == "ABCD1234"
    assert seen and not any(seen)
