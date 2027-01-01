"""Playing a policy through BalatroBot's API, on jackdaw."""

import json
import threading
import time

import numpy as np
import pytest
import torch
from balatro_rl import checkpoint
from balatro_rl.engines import Balatro, Jackdaw, Lockstep
from balatro_rl.env import NUM_SUBSETS, OBS_FIELDS, VecEnv, move_label
from balatro_rl.evaluate import GameRecord, play_seeds, summary
from balatro_rl.player import PlayedGame, Player, play_all
from balatro_rl.seeds import read_seeds
from balatro_rl.stats import mcnemar, wilson
from balatro_rl.templates import Deck, Engine, Stake
from helpers import Faulty, over_http, some_seeds, tiny
from jackdaw.bridge.backend import RPCError
from jackdaw.bridge.live import VetoedActionError

SEEDS = ["7K2M9QAB", "ZWCPL4NX", "AAAA1111", "Q8Q8Q8Q8", "1234567", "HELL9"]


@pytest.fixture(scope="module")
def policy():
    torch.manual_seed(3)
    return checkpoint.new_policy(tiny())


@pytest.mark.parametrize("legality", ["balatrobot", "balatrobot_1_5_2"])
def test_a_game_through_the_api_is_the_game_in_training(policy, legality):
    """The same policy on the same seeds ends in the same place both ways."""
    exp = tiny(rules={"legality": legality})
    spec = exp.env_spec(exp.stages[0])
    direct = play_seeds(policy, spec, Deck.BLUE, Stake.WHITE, SEEDS, envs=4)
    assert [r.seed for r in direct] == SEEDS
    player = Player(policy, exp.rules, Jackdaw())
    for want in direct:
        got = player.play(Deck.BLUE, Stake.WHITE, want.seed)
        assert got.finished, got.detail
        r = got.record
        assert (r.won, r.ante, r.blinds) == (want.won, want.ante, want.blinds)
        assert (r.decisions, r.engine) == (want.decisions, Engine.JACKDAW)


def test_random_play_through_the_api_is_the_same_game_step_by_step():
    """Every kind of move, sorting included: after each one both ways show the same state."""
    exp = tiny(rules={"skip_forced": False, "previews": False})
    spec = exp.env_spec(exp.stages[0])
    rng, moves, ended = np.random.default_rng(1), set(), 0
    for seed in some_seeds(12):
        direct = VecEnv(1, spec, threads=1, auto_reset=False)
        direct.reset_one(0, seed, Deck.RED.key, 1)
        direct.observe()
        api = Lockstep(Jackdaw())
        api.start("RED", "WHITE", seed)
        follower = VecEnv(1, spec, threads=1, auto_reset=False)
        follower.restore(0, json.dumps(api.game.to_dict()))
        follower.observe()
        for _ in range(250):
            for name, _, _ in OBS_FIELDS:
                same = np.array_equal(
                    getattr(direct.obs, name), getattr(follower.obs, name)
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
            request = follower.bot_request(0, move)
            if request is not None:
                try:
                    api.request(request[0], request[1])
                except VetoedActionError:
                    break
            done = bool(direct.step(np.array([move])).done[0])
            follower.step(np.array([move]))
            if done:
                assert api.done
                ended += 1
                break
            if request is not None:
                follower.restore(0, json.dumps(api.game.to_dict()), same_run=True)
                follower.observe()
    assert ended > 6 and any(m.startswith("sort") for m in moves), moves


def test_a_difference_from_jackdaw_stops_the_game(policy, tmp_path):
    player = Player(policy, tiny().rules, Faulty(miscounts_after=3), bundles=tmp_path)
    game = player.play(Deck.RED, Stake.WHITE, SEEDS[0])
    stopped = (game.outcome, game.finished, game.record.won)
    assert stopped == ("divergence", False, False)
    assert "money" in game.detail and not game.record.won
    assert game.bundle and list(tmp_path.iterdir())
    json.dumps(game.to_json())


@pytest.mark.parametrize("hidden", [False, True])
def test_a_move_refused_over_a_face_down_card_is_not_chosen_again(
    policy, monkeypatch, hidden
):
    """Another move would be a move chosen because of a card that the player can't see."""
    player, asked = Player(policy, tiny().rules, Jackdaw()), []
    request, view = player.game.request, Lockstep.shadow_view

    def refuse(method, params):
        if method not in ("play", "discard"):
            return request(method, params)
        asked.append(params["cards"])
        raise VetoedActionError("X", "a difference that is known")

    def turned(game):
        seen = view.fget(game)
        for card in seen["hand"]["cards"]:
            card["state"] = {"hidden": True} if hidden else []
        return seen

    monkeypatch.setattr(player.game, "request", refuse)
    monkeypatch.setattr(Lockstep, "shadow_view", property(turned))
    game = player.play(Deck.RED, Stake.WHITE, "AAAA1111")
    assert (game.outcome, game.finished) == ("stuck", False)
    assert len(asked) == 1 if hidden else len(asked) > 100


@pytest.mark.parametrize("after", [0, 4])
def test_a_lost_connection_is_an_error_and_not_a_loss(policy, after):
    game = Player(policy, tiny().rules, Faulty(dies_after=after)).play(
        Deck.RED, Stake.WHITE, "AAAA1111"
    )
    assert (game.outcome, game.finished) == ("error", False)
    assert game.record.reason == "error"


def test_balatro_s_backend_speaks_http():
    """The same answers through `Balatro`, its client and JSON-RPC as from jackdaw at once."""
    direct = Jackdaw()
    with over_http(Jackdaw()) as client:
        game = Balatro(client, pause=0.0)
        for method, params in (
            ("menu", {}),
            ("start", {"deck": "RED", "stake": "WHITE", "seed": "AAAA1111"}),
            ("select", {}),
            ("play", {"cards": [0, 1]}),
        ):
            assert game.handle(method, params) == direct.handle(method, params)
        with pytest.raises(RPCError) as e:
            game.handle("cash_out", {})
    with pytest.raises(RPCError) as same:
        direct.handle("cash_out", {})
    assert (e.value.code, e.value.message) == (same.value.code, same.value.message)
    with pytest.raises(ConnectionError):  # nothing listens there any more
        game.handle("gamestate", {})


def test_start_waits_for_the_main_menu():
    jackdaw = Jackdaw()
    new_run = {"deck": "RED", "stake": "WHITE", "seed": "AAAA1111"}
    jackdaw.handle("menu", {})
    jackdaw.handle("start", new_run)  # no second start before it is at the menu again
    with over_http(jackdaw) as client:
        game = Balatro(client, pause=0.05)
        back = threading.Timer(0.3, jackdaw.handle, ("menu", {}))
        back.start()
        began = time.monotonic()
        assert game.handle("start", new_run)["state"] == "BLIND_SELECT"
        assert time.monotonic() - began > 0.2


class Seat:
    """One instance and a policy, with a fault for each try at a seed (None: it plays on)."""

    def __init__(self, policy, faults: dict[str, list[dict | None]], restarts=True):
        self.policy, self.faults, self.restarts = policy, faults, restarts
        self.restarted = 0

    def play(self, seed: str) -> PlayedGame:
        backend = Faulty(**(self.faults[seed].pop(0) or {}))
        player = Player(self.policy, tiny().rules, backend)
        return player.play(Deck.RED, Stake.WHITE, seed)

    def restart(self) -> None:
        self.restarted += 1
        if not self.restarts:
            raise RuntimeError("no")


BREAKS, NEVER_STARTS, DIFFERS = (
    {"dies_after": 5},
    {"dies_after": 0},
    {"miscounts_after": 3},
)


def test_a_broken_game_is_played_again_and_a_divergence_is_not(policy):
    a, b, c = SEEDS[:3]
    seat = Seat(policy, {a: [BREAKS, None], b: [DIFFERS, None], c: [None]})
    games, broken = play_all([a, b, c], [seat])
    assert [(g.record.seed, g.outcome) for g in games] == [
        (a, "lost"),
        (b, "divergence"),
        (c, "lost"),
    ]
    assert (len(broken), seat.restarted) == (1, 1)


def test_a_game_that_always_breaks_at_the_policy_s_move_is_not_won(policy):
    a, b = SEEDS[:2]
    seat = Seat(policy, {a: [BREAKS] * 9, b: [None]})
    games, broken = play_all([a, b], [seat], tries=2)
    assert [(g.outcome, g.finished) for g in games] == [
        ("error", False),
        ("lost", True),
    ]
    assert (len(broken), seat.restarted) == (2, 2)


def test_a_game_that_breaks_at_its_first_request_is_not_won(policy):
    """It had begun, so it can't be left out: that would count only the games that went well."""
    a, b = SEEDS[:2]
    seat = Seat(policy, {a: [{"dies_after": 1}] * 2, b: [None]})
    games, _ = play_all([a, b], [seat], tries=2)
    assert [(g.outcome, g.record.won) for g in games] == [
        ("error", False),
        ("lost", False),
    ]


def test_a_seed_file_names_each_game_once(tmp_path):
    (tmp_path / "seeds.txt").write_text("aaaa1111\nZWCPL4NX\nAAAA1111\n")
    assert read_seeds(tmp_path / "seeds.txt", 2) == ["AAAA1111", "ZWCPL4NX"]
    (tmp_path / "bad.txt").write_text("AAAA1111\nnot a seed!\n")
    with pytest.raises(ValueError):
        read_seeds(tmp_path / "bad.txt", 1)


def test_leaving_an_evaluation_starts_no_new_instances(policy):
    seat = Seat(policy, {SEEDS[0]: [BREAKS] * 9})
    playing, left = threading.Event(), threading.Event()
    play_now = seat.play

    def play(seed: str) -> PlayedGame:
        playing.set()
        left.wait(5)
        return play_now(seed)

    def interrupted(self, timeout=None):
        playing.wait(5)
        raise KeyboardInterrupt

    with pytest.MonkeyPatch.context() as m:
        m.setattr(seat, "play", play)
        m.setattr(threading.Thread, "join", interrupted)
        with pytest.raises(KeyboardInterrupt):
            play_all([SEEDS[0]], [seat])
    left.set()
    time.sleep(0.5)
    assert seat.restarted == 0


def test_a_game_that_never_starts_fails_the_evaluation(policy):
    seed = SEEDS[0]
    with pytest.raises(RuntimeError, match="only 0 of 1"):
        play_all([seed], [Seat(policy, {seed: [NEVER_STARTS] * 9})], tries=2)
    with pytest.raises(RuntimeError, match="did not come back"):
        play_all([seed], [Seat(policy, {seed: [BREAKS] * 9}, restarts=False)])


def record(won: bool, engine: Engine = Engine.JACKDAW) -> GameRecord:
    return GameRecord("A", "RED", "WHITE", engine, won, 3, 7, 50)


def test_the_two_engines_are_never_pooled():
    s = summary([record(True), record(False), record(False)])
    assert (s["wins"], s["games"], s["engine"]) == (1, 3, Engine.JACKDAW)
    with pytest.raises(ValueError, match="not one evaluation"):
        summary([record(True), record(True, Engine.BALATRO)])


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
