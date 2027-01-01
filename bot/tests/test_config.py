"""Templates and experiment configs."""

import dataclasses
import json
from pathlib import Path

import pytest
from balatro_rl.config import build, from_plain, load
from balatro_rl.env import VecEnv
from balatro_rl.templates import (
    FAMILIES,
    REWARDS,
    ConfigError,
    CreditMode,
    Deck,
    RewardSpec,
    RewardTemplate,
    Stake,
)

CONFIGS = sorted((Path(__file__).parents[1] / "configs").glob("*.toml"))


@pytest.mark.parametrize("section", FAMILIES)
def test_every_template_has_a_valid_spec(section):
    family = FAMILIES[section]
    assert set(family.table) == set(family.enum)
    for member in family.enum:
        spec = family.resolve(section, {"template": member.value})
        assert spec == family[member]
        # no two names for one thing
        assert [m for m in family.enum if family[m] == spec] == [member]


@pytest.mark.parametrize("section", FAMILIES)
def test_every_template_makes_a_working_experiment(section):
    for member in FAMILIES[section].enum:
        exp = build({section: {"template": member.value}})
        VecEnv(1, exp.env_spec(exp.stages[0]), threads=1)
        assert from_plain(json.loads(json.dumps(exp.to_plain()))) == exp


def test_a_config_overrides_its_template():
    exp = build(
        {"reward": {"template": "milestone", "win": 6}, "credit": {"mode": "single"}}
    )
    reward = exp.stages[0].reward
    assert reward == dataclasses.replace(REWARDS[RewardTemplate.MILESTONE], win=6.0)
    assert isinstance(reward.win, float)
    assert exp.credit.mode is CreditMode.SINGLE


@pytest.mark.parametrize(
    ("raw", "message"),
    [
        ({"rewards": {}}, "no rewards"),
        ({"reward": {"template": "generous"}}, "no template 'generous'"),
        ({"reward": {"wins": 1.0}}, "no wins"),
        ({"reward": {"win": "4"}}, "reward.win must be float"),
        ({"reward": {"win": float("nan")}}, "finite"),
        ({"reward": {"win": -1.0}}, "win must be more than"),
        ({"reward": {"template": "win_only", "fade_start": 0.5}}, "fade_end"),
        ({"rules": {"previews": 1}}, "rules.previews must be bool"),
        ({"setup": {"decks": "RED"}}, "must be a list"),
        ({"setup": {"decks": ["PURPLE"]}}, "'PURPLE' is not one of"),
        ({"model": {"width": 100}}, "multiple of"),
        ({"update": {"minibatch": 10**9}}, "larger than one update"),
        ({"decisions": "many"}, "decisions must be int"),
        ({"decisions": True}, "decisions must be int"),
        ({"name": "../up"}, "name may hold"),
        ({"stage": [{"until": 5, "model": {}}]}, "stage 1 has no model"),
        ({"stage": [{"until": 9}, {"until": 5}]}, "stage 2: until"),
        ({"stage": [{"until": 5}]}, "must end with training"),
        (
            {"stage": [{"until": 5}, {"optimizer": {"template": "adam"}}]},
            "stage 2 cannot change the optimizer",
        ),
    ],
)
def test_a_mistake_in_a_config_is_an_error_that_names_it(raw, message):
    with pytest.raises(ConfigError, match=message):
        build(raw)


def test_stages_change_only_what_they_name():
    exp = build(
        {
            "decisions": 300,
            "update": {"envs": 10, "steps": 10, "minibatch": 50, "microbatch": 50},
            "reward": {"template": "milestone"},
            "optimizer": {"lr": 1e-4},
            "stage": [
                {"until": 100, "setup": {"template": "red_white"}},
                {"until": 200, "reward": {"win": 6.0}},
                {"reward": {"template": "win_only"}, "optimizer": {"lr": 5e-5}},
            ],
        }
    )
    a, b, c = exp.stages
    assert (a.setup.decks, b.setup.decks) == ((Deck.RED,), (Deck.CHECKERED,))
    assert (a.reward.win, b.reward.win, b.reward.blind) == (4.0, 6.0, a.reward.blind)
    assert c.reward == RewardSpec(win=1.0)
    assert (b.optimizer.lr, c.optimizer.lr) == (1e-4, 5e-5)
    at = [exp.stage_at(d)[0] for d in (0, 99, 100, 199, 200, 299, 300, 9999)]
    assert at == [0, 0, 1, 1, 2, 2, 2, 2]
    # one critic serves every stage
    lo, hi = exp.value_range()
    assert lo <= 0 and hi >= 6.0 + 24 * a.reward.blind


def test_command_line_overrides(tmp_path):
    path = tmp_path / "mine.toml"
    path.write_text('[reward]\ntemplate = "milestone"\nwin = 6.0\n')
    assert load(path).name == "mine"
    exp = load(
        path,
        [
            "reward.blind=0.2",
            "decisions=500_000",
            'setup.decks=["BLUE"]',
            "credit.template=single_chain",
        ],
    )
    reward = exp.stages[0].reward
    assert (reward.win, reward.blind, exp.decisions) == (6.0, 0.2, 500_000)
    assert exp.stages[0].setup.decks == (Deck.BLUE,)
    assert exp.credit.mode is CreditMode.SINGLE
    # another template starts from its own values
    assert load(path, ["reward.template=win_only"]).stages[0].reward.win == 1.0
    for bad in ("reward", "a.b.c=1", "=3"):
        with pytest.raises(ConfigError):
            load(path, [bad])


def test_a_saved_experiment_of_another_version_is_refused():
    d = build({}).to_plain()
    del d["model"]["bf16"]
    with pytest.raises(ConfigError, match="does not match this version"):
        from_plain(d)
    d = build({}).to_plain()
    del d["credit"]
    with pytest.raises(ConfigError, match="credit"):
        from_plain(d)
    d = build({"reward": {"template": "win_only"}}).to_plain()
    d["stages"][0]["reward"]["win"] = 1e-9
    with pytest.raises(ConfigError, match="tell"):
        from_plain(d)


def test_the_fingerprint_is_the_experiment_s_and_not_the_name_s():
    a, b = build({"name": "a", "seed": 1}), build({"name": "b", "seed": 2})
    assert a.fingerprint() == b.fingerprint()
    assert a.fingerprint() != build({"reward": {"win": 9.0}}).fingerprint()


def test_progress_fades():
    r = RewardSpec(win=1.0, blind=0.1, fade_start=0.25, fade_end=0.75)
    scales = [r.progress_scale(x) for x in (0, 0.25, 0.5, 0.75, 1)]
    assert scales == [1.0, 1.0, 0.5, 0.0, 0.0]
    assert RewardSpec(win=1.0, blind=0.1).progress_scale(1.0) == 1.0


def test_decks_and_stakes_are_the_game_s():
    from balatro_rl.parity.contract import ENDPOINTS

    lua = (ENDPOINTS / "start.lua").read_text()
    for name in (*Deck, *Stake):
        assert f"{name.value} = " in lua, name
    assert (Stake.WHITE.level, Stake.GOLD.level) == (1, 8)


@pytest.mark.parametrize("path", CONFIGS, ids=lambda p: p.stem)
def test_the_configs_in_the_repository_load(path):
    exp = load(path)
    assert exp.name == path.stem
    VecEnv(1, exp.env_spec(exp.stages[0]), threads=1)


@pytest.mark.parametrize(
    ("raw", "why"),
    [
        ({"model": {"subset_width": 0}}, "sizes"),
        ({"value": {"template": "scalar", "bins": 0}}, "bins"),
        ({"value": {"bins": 2}}, "bins"),
        ({"value": {"sigma": 0.001}}, "sigma"),
        ({"reward": {"free_move": 3e35}}, "a million"),
        ({"reward": {"free_moves_charged": -1}}, "10,000"),
        ({"reward": {"free_moves_charged": 2**32}}, "10,000"),
        ({"reward": {"template": "win_only", "win": 1e-9, "blind": 1.0}}, "tell"),
        ({"reward": {"template": "win_only", "win": 1e-50}}, "tell"),
        ({"evaluation": {"games": 1001}}, "at most"),
        ({"credit": {"template": "two_timescale", "gamma": 0.9}}, "single_chain"),
        (
            {
                "credit": {"template": "single_chain", "gamma": 0.9},
                "reward": {"template": "blind_potential"},
            },
            "potential",
        ),
        (
            {"reward": {"template": "blind_potential", "fade_end": 0.5}},
            "doesn't fade",
        ),
        (
            {
                "decisions": 128,
                "update": {"template": "smoke"},
                "stage": [{"until": 64}, {}],
            },
            "shorter than one update",
        ),
    ],
)
def test_settings_that_can_t_work_are_refused_before_training(raw, why):
    with pytest.raises(ConfigError, match=why):
        build(raw)


def test_every_return_is_in_the_critics_range():
    fidget = build({"reward": {"template": "win_only", "free_move": -0.1}})
    assert fidget.value_range()[0] <= -0.1 * 300
    lossy = build({"reward": {"template": "win_only", "loss_progress": -2.0}})
    assert lossy.value_range()[0] <= -2.0
    long = build({"reward": {"template": "milestone"}}).value_range()
    assert long[1] >= 4.0 + 30 * 0.10 + 10 * 0.15
    # two blinds and then a loss at the boss, which would have cost more than they gave
    sour = {"template": "win_only", "blind": 1.0, "boss_bonus": -3.0}
    lo, hi = build({"reward": sour}).value_range()
    assert lo <= -20.0 and hi >= 20.0
    # a run can go on from one stage into the next: what one charges adds up with what the other does
    costly = {"reward": {"template": "win_only", "free_move": -1.0}}
    stages = [{"until": 10_000_000}, {"reward": {"loss": -300.0, "free_move": 0.0}}]
    assert build({**costly, "stage": stages}).value_range()[0] <= -600.0
    # what no stage charges doesn't count
    dear = {"template": "win_only", "free_move": 1e6, "free_moves_charged": 0}
    free = {"free_move": 0.0, "free_moves_charged": 300}
    stages = [{"until": 10_000_000}, {"reward": free}]
    assert build({"reward": dear, "stage": stages}).value_range()[1] < 2.0
    # two cheap hundreds after a dear one
    first = {"template": "win_only", "free_move": -2.0, "free_moves_charged": 100}
    then = {"free_move": -1.0, "free_moves_charged": 300}
    stages = [{"until": 10_000_000}, {"reward": then}]
    lo, _ = build({"reward": first, "stage": stages}).value_range()
    assert -450.0 < lo <= -400.0


def test_the_default_reward_pays_for_blinds_to_the_end():
    """A policy that hasn't won yet would forget how to beat them once nothing pays for it."""
    reward = build({}).stages[0].reward
    assert (reward.win, reward.blind) == (4.0, 0.10)
    assert reward.progress_scale(1.0) == 1.0
