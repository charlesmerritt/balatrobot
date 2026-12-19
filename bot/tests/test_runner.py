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


def shop(order):
    g = gs("SHOP")
    g["jokers"] = {
        "cards": [{"id": i, "key": f"j_{i}", "label": str(i)} for i in order]
    }
    return g


class SwapShop:
    """Shop generator offering 'swap the first two jokers' (relative to the
    current order, so it is its own inverse) and 'leave'."""

    def decide(self, g):
        run = parse(g)
        if g["state"] != "SHOP":
            return Decision(
                g["state"], run, [Action("select", [("select", {})], "select")]
            )
        c = [
            Action(
                "rearrange",
                [("rearrange", {"jokers": [1, 0, 2]})],
                "rearrange jokers (1, 0, 2)",
            ),
            Action("leave", [("next_round", {})], "leave shop"),
        ]
        return Decision("SHOP", run, c)


class FirstChoice:
    name = "first"

    def choose(self, dec: Decision) -> int:
        return 0


def test_rearrange_never_returns_to_an_order_already_visited():
    # a greedy policy that always rearranges used to swap two jokers back and
    # forth until the step limit; a rearrange back to a visited order is not offered
    fc = FakeClient(
        [
            ("rearrange", shop([2, 1, 3])),
            ("next_round", gs("GAME_OVER")),
        ]
    )
    fc.state = shop([1, 2, 3])
    r = GameRunner(fc, SwapShop(), FirstChoice()).play("RED", "WHITE", "t6")
    assert [m for m, _ in fc.calls if m != "gamestate"] == ["rearrange", "next_round"]
    assert not r.won


def test_visited_orders_reset_after_another_action():
    # leaving the shop and coming back starts a fresh set of visited orders
    fc = FakeClient(
        [
            ("rearrange", shop([2, 1, 3])),
            ("next_round", gs("BLIND_SELECT")),
            ("select", shop([2, 1, 3])),
            ("rearrange", shop([1, 2, 3])),
            ("next_round", gs("GAME_OVER")),
        ]
    )
    fc.state = shop([1, 2, 3])
    GameRunner(fc, SwapShop(), FirstChoice()).play("RED", "WHITE", "t7")
    assert [m for m, _ in fc.calls if m != "gamestate"] == [
        "rearrange",
        "next_round",
        "select",
        "rearrange",
        "next_round",
    ]


class EndlessShop:
    """Shop generator whose only move keeps the game in the shop."""

    def decide(self, g):
        return Decision(
            "SHOP", parse(g), [Action("reroll", [("reroll", {})], "reroll")]
        )


def test_step_limit_is_a_loss_not_infra():
    # a policy that never finishes the run has lost it: evaluations must not
    # replay the seed until a run happens to finish
    fc = FakeClient([("reroll", shop([1]))] * 5)
    fc.state = shop([1])
    runner = GameRunner(fc, EndlessShop(), FirstChoice())
    runner.step_limit = 3
    r = runner.play("RED", "WHITE", "t8")
    assert not r.won and r.reason == "step limit" and r.steps == 4


class LightAware(OneShot):
    """OneShot that records whether each decide was light."""

    supports_light = True

    def __init__(self):
        self.lights = []

    def decide(self, g, light=False):
        self.lights.append(light)
        return super().decide(g)


class DropPolicy:
    """Policy that drops every decision in BLIND_SELECT and records the draws
    it was given."""

    name = "drop"

    def __init__(self):
        self.pre = None
        self.seen = []

    def predraw_drop(self, phase):
        self.pre = phase == "BLIND_SELECT"
        return self.pre

    def choose(self, dec: Decision) -> int:
        self.seen.append(self.pre)
        return 0


def test_dropped_decision_is_generated_light():
    # a decision the policy will show unscored skips the expert's valuations
    fc = FakeClient([("select", gs("GAME_OVER"))])
    gen, pol = LightAware(), DropPolicy()
    GameRunner(fc, gen, pol).play("RED", "WHITE", "t9")
    assert gen.lights == [True] and pol.seen == [True]


def test_generator_without_light_support_is_called_plainly():
    fc = FakeClient([("select", gs("GAME_OVER"))])
    GameRunner(fc, OneShot(), DropPolicy()).play(
        "RED", "WHITE", "t10"
    )  # OneShot.decide(g) only
