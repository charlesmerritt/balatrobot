"""Studies: every arm is a real change, and a small one runs from end to end and goes on after a stop."""

import json
from typing import Any

import pytest
from balatro_rl.studies import STUDIES, Budget, Study, experiment, report, run, speed
from balatro_rl.templates import ConfigError
from helpers import TINY


@pytest.mark.parametrize("study", Study)
def test_every_arm_differs_only_in_what_it_says(study):
    spec = STUDIES[study]
    exps = [experiment(TINY, arm, "x", 0) for arm in spec.arms]
    assert len({e.fingerprint() for e in exps}) == len(spec.arms) > 1
    sections = {c.partition(".")[0] for arm in spec.arms for c in arm.changes}
    plain = [e.to_plain() for e in exps]
    for p in plain:
        for s in sections:
            p.pop(s, None)
            for stage in p["stages"]:
                stage.pop(s, None)
    assert all(p == plain[0] for p in plain)


def test_a_study_trains_plays_and_goes_on_after_a_stop(tmp_path):
    asked: dict[str, Any] = {
        "amount": 256,
        "training_seeds": 2,
        "games": 6,
        "echo": lambda _: None,
        "device": "cpu",
    }
    calls = iter([False] * 4)
    part = run(
        Study.CREDIT,
        TINY,
        tmp_path,
        "s",
        stop=lambda: next(calls, True),
        **asked,
    )
    assert 1 <= len(part) < 6
    results = run(Study.CREDIT, TINY, tmp_path, "s", **asked)
    assert [(r.arm, r.training_seed) for r in results] == [
        (arm.name, s) for s in (0, 1) for arm in STUDIES[Study.CREDIT].arms
    ]
    assert results[: len(part)] == part
    assert {r.decisions for r in results} == {256} and {r.games for r in results} == {6}
    text = (tmp_path / "studies/s/report.md").read_text()
    assert "single_chain" in text and "Too few training seeds" in text
    seeds = json.loads((tmp_path / "studies/s/plan.json").read_text())["game_seeds"]
    assert len(set(seeds)) == 6
    asked["amount"] = 512
    with pytest.raises(ConfigError, match="another study"):
        run(Study.CREDIT, TINY, tmp_path, "s", **asked)


def test_an_equal_time_budget_is_measured(tmp_path):
    exp = experiment(TINY, STUDIES[Study.PREVIEWS].arms[1], "x", 0)
    assert speed(exp, 2, device="cpu") > 10
    results = run(
        Study.PREVIEWS,
        TINY,
        tmp_path,
        "p",
        amount=0.5 / 3600,
        training_seeds=1,
        games=4,
        echo=lambda _: None,
        device="cpu",
    )
    assert len(results) == 2 and all(r.decisions >= 128 for r in results)
    assert "0.000138889 hours" in report(
        Study.PREVIEWS, results, Budget.HOURS, 0.5 / 3600
    )


def test_a_study_refuses_a_config_whose_stages_undo_it():
    staged = {**TINY, "stage": [{"reward": {"template": "win_only"}}]}
    with pytest.raises(ConfigError, match="stages set"):
        experiment(staged, STUDIES[Study.REWARDS].arms[1], "x", 0)
