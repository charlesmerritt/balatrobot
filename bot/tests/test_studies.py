"""Studies: every arm is a real change, and a small one runs from end to end and goes on after a stop."""

import dataclasses
import json
import shutil
from pathlib import Path
from typing import Any

import pytest
from balatro_rl.studies import STUDIES, Study, experiment, run
from balatro_rl.templates import FAMILIES, ConfigError, RewardTemplate
from balatro_rl.trainer import Trainer, resumed_experiment
from helpers import TINY, tiny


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


def _runs(root: Path) -> list[Path]:
    return [d for d in (root / "rl").iterdir() if d.is_dir()]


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


def test_an_equal_time_budget_is_kept(tmp_path):
    seconds = 3.0
    asked: dict[str, Any] = {
        "amount": seconds / 3600,
        "training_seeds": 1,
        "games": 4,
        "echo": lambda _: None,
        "device": "cpu",
    }
    # stopped in the first arm: the time already spent counts when it goes on
    calls = iter([False] * 3)
    run(Study.PREVIEWS, TINY, tmp_path, "p", stop=lambda: next(calls, True), **asked)
    results = run(Study.PREVIEWS, TINY, tmp_path, "p", **asked)
    assert len(results) == 2
    for r in results:
        # the update under way is finished, and no other is started
        assert seconds <= r.hours * 3600 + 0.4 and r.hours * 3600 < seconds * 2
        log = (tmp_path / f"rl/p-{r.arm}-s0/metrics.jsonl").read_text().splitlines()
        spent = [json.loads(ln)["play_s"] + json.loads(ln)["update_s"] for ln in log]
        # the log rounds both times to 0.01 s: each update can add 0.01 s that was never spent
        assert sum(spent[:-1]) < seconds + 0.01 * len(spent)
    assert "hours" in (tmp_path / "studies/p/report.md").read_text()


def test_a_study_never_takes_over_another_run(tmp_path):
    """The run directories outlive the study's own: what they hold may have had another budget or config."""
    asked: dict[str, Any] = {
        "training_seeds": 1,
        "games": 4,
        "echo": lambda _: None,
        "device": "cpu",
    }
    run(Study.CREDIT, TINY, tmp_path, "s", amount=256, **asked)
    shutil.rmtree(tmp_path / "studies")
    with pytest.raises(ConfigError, match="another run"):
        run(Study.CREDIT, TINY, tmp_path, "s", amount=512, **asked)


def test_a_study_never_deletes_another_run(tmp_path):
    """A run that has no checkpoint yet is still somebody's run."""
    other = tmp_path / "rl/s-single_chain-s0/metrics.jsonl"
    for arm in STUDIES[Study.CREDIT].arms:
        run_dir = tmp_path / f"rl/s-{arm.name}-s0"
        run_dir.mkdir(parents=True)
        (run_dir / "metrics.jsonl").write_text("{}")
    with pytest.raises(ConfigError, match="another run"):
        run(Study.CREDIT, TINY, tmp_path, "s", amount=128, device="cpu", games=4)
    assert other.read_text() == "{}"


@pytest.mark.parametrize(
    "wrong",
    [
        {"amount": 0},
        {"amount": float("nan")},
        {"amount": 64},
        {"games": 0},
        {"training_seeds": 0},
    ],
)
def test_a_study_that_can_t_run_writes_nothing(tmp_path, wrong):
    """64 decisions are less than one of the smoke template's updates in the first of two stages."""
    raw = {**TINY, "stage": [{"until": 32}, {}]} if wrong == {"amount": 64} else TINY
    asked: dict[str, Any] = {"amount": 256, "games": 4, "device": "cpu", **wrong}
    with pytest.raises(ConfigError):
        run(Study.CREDIT, raw, tmp_path, "s", **asked)
    assert not list(tmp_path.iterdir())


def test_a_study_leaves_a_run_that_train_py_began_there(tmp_path):
    """Its own run had stopped before the first checkpoint, and the name was used again since."""
    asked: dict[str, Any] = {"amount": 256, "games": 4, "device": "cpu"}
    calls = iter([False])
    run(Study.CREDIT, TINY, tmp_path, "s", stop=lambda: next(calls, True), **asked)
    (home,) = _runs(tmp_path)
    (home / "ckpt.pt").unlink()
    Trainer(tiny(name=home.name), tmp_path, device="cpu", echo=print)
    with pytest.raises(ConfigError, match="another run"):
        run(Study.CREDIT, TINY, tmp_path, "s", **asked)
    assert (home / "config.json").exists()


def test_a_study_leaves_its_run_alone_while_it_trains(tmp_path):
    """The dashboard can go on with it too."""
    asked: dict[str, Any] = {"amount": 256, "games": 4, "device": "cpu"}
    calls = iter([False])
    run(Study.CREDIT, TINY, tmp_path, "s", stop=lambda: next(calls, True), **asked)
    (home,) = _runs(tmp_path)
    exp = resumed_experiment(tmp_path, home.name)
    other = Trainer(exp, tmp_path, device="cpu", resume=True, echo=print)
    with pytest.raises(ConfigError, match="training already"):
        run(Study.CREDIT, TINY, tmp_path, "s", **asked)
    other.lock.close()
    assert len(run(Study.CREDIT, TINY, tmp_path, "s", training_seeds=1, **asked)) == 3


def test_asking_for_another_study_changes_nothing(tmp_path):
    asked: dict[str, Any] = {"games": 4, "device": "cpu", "stop": lambda: True}
    run(Study.CREDIT, TINY, tmp_path, "s", amount=256, training_seeds=1, **asked)
    plan = (tmp_path / "studies/s/plan.json").read_text()
    for _ in range(2):  # it used to pass the second time
        with pytest.raises(ConfigError, match="another study"):
            run(Study.CREDIT, TINY, tmp_path, "s", amount=512, **asked)
    assert (tmp_path / "studies/s/plan.json").read_text() == plan


def test_a_study_is_not_extended_with_other_defaults(tmp_path, monkeypatch):
    """The same config can mean another experiment in a later version of the trainer."""
    asked: dict[str, Any] = {"games": 4, "device": "cpu", "stop": lambda: True}
    run(Study.CREDIT, TINY, tmp_path, "s", amount=256, **asked)
    rewards = FAMILIES["reward"]
    changed = dataclasses.replace(rewards, default=RewardTemplate.MILESTONE_FADE)
    monkeypatch.setitem(FAMILIES, "reward", changed)
    with pytest.raises(ConfigError, match="another study"):
        run(Study.CREDIT, TINY, tmp_path, "s", amount=256, **asked)


def test_a_study_is_run_once_at_a_time(tmp_path):
    """The second would take the first one's run for one that stopped, and delete it."""
    asked: dict[str, Any] = {"amount": 256, "games": 4, "device": "cpu"}
    refused = []

    def stop() -> bool:
        with pytest.raises(ConfigError, match="being run"):
            run(Study.CREDIT, TINY, tmp_path, "s", **asked)
        refused.append(1)
        return len(refused) > 1

    run(Study.CREDIT, TINY, tmp_path, "s", stop=stop, **asked)
    assert refused and len(_runs(tmp_path)) == 1


def test_a_study_refuses_a_config_whose_stages_undo_it():
    staged = {**TINY, "stage": [{"reward": {"template": "win_only"}}]}
    with pytest.raises(ConfigError, match="stages set"):
        experiment(staged, STUDIES[Study.REWARDS].arms[1], "x", 0)
