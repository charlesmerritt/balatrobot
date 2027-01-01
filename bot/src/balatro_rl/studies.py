"""Studies: one question about how to train, asked by training the same experiment in a few ways.

A study is a member of `Study`, and its row in `STUDIES` names the ways (arms) as changes to a config. Every
arm is trained from the same training seeds, then plays the same fresh game seeds in jackdaw. To add a
study, add a member and its row.
"""

from __future__ import annotations

import contextlib
import copy
import json
import math
import secrets
import shutil
import tomllib
from collections.abc import Callable, Iterator, Sequence
from dataclasses import asdict, dataclass
from enum import StrEnum
from pathlib import Path
from statistics import mean
from typing import Any

from balatro_rl import checkpoint
from balatro_rl.config import Experiment, apply_override, build
from balatro_rl.evaluate import play_seeds
from balatro_rl.process import hold
from balatro_rl.runlog import hold_run, study_of
from balatro_rl.seeds import random_seed
from balatro_rl.templates import ConfigError
from balatro_rl.trainer import Trainer


class Budget(StrEnum):
    """What every arm gets the same amount of."""

    DECISIONS = "decisions"
    HOURS = "hours"


@dataclass(frozen=True)
class Arm:
    name: str
    # as on the command line of train.py: section.key=value
    changes: tuple[str, ...]


@dataclass(frozen=True)
class StudySpec:
    question: str
    budget: Budget
    # the first is what the others are compared with
    arms: tuple[Arm, ...]


class Study(StrEnum):
    REWARDS = "rewards"
    PREVIEWS = "previews"
    CREDIT = "credit"
    MOVES = "moves"


STUDIES: dict[Study, StudySpec] = {
    Study.REWARDS: StudySpec(
        "Does paying for progress lead to more wins than paying only for wins?",
        Budget.DECISIONS,
        (
            Arm("win_only", ("reward.template=win_only",)),
            Arm("milestone", ("reward.template=milestone",)),
            Arm("milestone_fade", ("reward.template=milestone_fade",)),
            Arm("blind_potential", ("reward.template=blind_potential",)),
        ),
    ),
    # without previews jackdaw is about 15 times faster, so the fair comparison is by time
    Study.PREVIEWS: StudySpec(
        "Are the score previews worth the practice they cost?",
        Budget.HOURS,
        (
            Arm("previews", ("rules.previews=true",)),
            Arm("no_previews", ("rules.previews=false",)),
        ),
    ),
    Study.CREDIT: StudySpec(
        "How should a result travel back to the strategy decisions that led to it?",
        Budget.DECISIONS,
        (
            Arm("two_timescale", ("credit.template=two_timescale",)),
            Arm("per_blind", ("credit.template=two_timescale_blind",)),
            Arm("single_chain", ("credit.template=single_chain",)),
        ),
    ),
    Study.MOVES: StudySpec(
        "What are the moves added to BalatroBot worth?",
        Budget.DECISIONS,
        (
            Arm("balatrobot", ("rules.legality=balatrobot",)),
            Arm("balatrobot_1_5_2", ("rules.legality=balatrobot_1_5_2",)),
        ),
    ),
}


@dataclass
class ArmResult:
    """One arm trained from one training seed, and how its policy played."""

    arm: str
    training_seed: int
    decisions: int
    hours: float
    games: int
    wins: int
    mean_blinds: float
    mean_ante: float


def read_config(path: Path, changes: Sequence[str] = ()) -> dict[str, Any]:
    raw = tomllib.loads(path.read_text())
    raw.setdefault("name", path.stem)
    for text in changes:
        apply_override(raw, text)
    return raw


def experiment(raw: dict[str, Any], arm: Arm, name: str, seed: int) -> Experiment:
    raw = copy.deepcopy(raw)
    for text in arm.changes:
        section = text.partition(".")[0]
        if any(section in stage for stage in raw.get("stage", [])):
            raise ConfigError(f"the config's stages set [{section}], as the study does")
        apply_override(raw, text)
    raw |= {"name": name, "seed": seed}
    return build(raw)


def check_size(amount: float, games: int, training_seeds: int) -> None:
    if not 0 < amount < math.inf or games < 1 or training_seeds < 1:
        raise ConfigError("a study needs a budget, games and training seeds above 0")


def experiments(
    study: Study, raw: dict[str, Any], name: str, budget: Budget, amount: float, s: int
) -> dict[str, Experiment]:
    """What each arm trains with one training seed. ConfigError if one of them can't be run."""
    if budget is Budget.DECISIONS:
        raw = {**raw, "decisions": int(amount)}
    arms = STUDIES[study].arms
    return {
        arm.name: experiment(raw, arm, f"{name}-{arm.name}-s{s}", s) for arm in arms
    }


def run(
    study: Study,
    raw: dict[str, Any],
    runs: Path,
    name: str,
    *,
    amount: float,
    budget: Budget | None = None,
    training_seeds: int = 3,
    games: int = 2000,
    stop: Callable[[], bool] = lambda: False,
    echo: Callable[[str], None] = print,
    **options: Any,
) -> list[ArmResult]:
    """Train and play every arm. What is finished is kept: run it again to go on after a stop."""
    budget = budget or STUDIES[study].budget
    check_size(amount, games, training_seeds)
    experiments(study, raw, name, budget, amount, 0)  # before anything is written
    out = runs / "studies" / name
    out.mkdir(parents=True, exist_ok=True)
    with _alone(out):
        return _run(
            study,
            raw,
            runs,
            name,
            out,
            amount=amount,
            budget=budget,
            training_seeds=training_seeds,
            games=games,
            stop=stop,
            echo=echo,
            **options,
        )


@contextlib.contextmanager
def _alone(out: Path) -> Iterator[None]:
    """One process at a time: a second one would take a run that is training for one that stopped."""
    lock = hold(out / "lock")
    if lock is None:
        raise ConfigError(f"{out} is being run already")
    with lock:
        yield


def _run(
    study: Study,
    raw: dict[str, Any],
    runs: Path,
    name: str,
    out: Path,
    *,
    amount: float,
    budget: Budget,
    training_seeds: int,
    games: int,
    stop: Callable[[], bool],
    echo: Callable[[str], None],
    **options: Any,
) -> list[ArmResult]:
    spec = STUDIES[study]
    plan = {
        "study": study.value,
        "config": raw,
        "budget": budget.value,
        "amount": amount,
        "games": games,
        # what the arms come to, defaults included: another version of the trainer may have others
        "arms": {
            name: exp.fingerprint()
            for name, exp in experiments(study, raw, name, budget, amount, 0).items()
        },
    }
    saved = out / "plan.json"
    if not saved.exists():
        seeds = [random_seed() for _ in range(games)]
        # the arms of one training seed play the same training games
        training = [secrets.randbits(63) for _ in range(training_seeds)]
        drawn = {"game_seeds": seeds, "training_games": training}
        saved.write_text(json.dumps({**plan, **drawn}, indent=1))
    held = json.loads(saved.read_text())
    seeds, training = held.pop("game_seeds"), held.pop("training_games", None)
    if training is None:
        raise ConfigError(f"{out} is from an older version: choose another name")
    if held != json.loads(json.dumps(plan)):
        raise ConfigError(f"{out} holds another study: choose another name")
    while len(training) < training_seeds:  # asked for more of them since
        training.append(secrets.randbits(63))
        drawn = {"game_seeds": seeds, "training_games": training}
        saved.write_text(json.dumps({**plan, **drawn}, indent=1))

    results = []
    # every arm of one training seed before the next: a study cut short still compares like with like
    for s in range(training_seeds):
        for arm in spec.arms:
            done = out / f"{arm.name}-s{s}.json"
            if done.exists():
                results.append(ArmResult(**json.loads(done.read_text())))
                continue
            if stop():
                return results
            exp = experiments(study, raw, name, budget, amount, s)[arm.name]
            run_name = exp.name
            home = runs / "rl" / run_name
            hours = float(amount) if budget is Budget.HOURS else None
            with hold_run(runs, run_name) as lock:
                # The run's config says which study began it, by the games drawn for it. `train.py` writes
                # a config of its own when it starts a run there.
                mark, resume = str(training[s]), (home / "ckpt.pt").exists()
                if home.exists() and any(home.iterdir()) and study_of(home) != mark:
                    raise ConfigError(f"{home} holds another run: choose another name")
                if resume and checkpoint.load(home / "ckpt.pt").experiment != exp:
                    raise ConfigError(f"{home} holds another run: choose another name")
                if (
                    not resume
                ):  # stopped before its first checkpoint: nothing to go on from
                    shutil.rmtree(home, ignore_errors=True)
                echo(f"{study}: {arm.name}, training seed {s}")
                trainer = Trainer(
                    exp,
                    runs,
                    resume=resume,
                    hours=hours,
                    games=training[s],
                    study=mark,
                    lock=lock,
                    echo=echo,
                    **options,
                )
                trainer.run(stop)
                if not trainer.finished:
                    return results
                setup = exp.stages[-1].setup
                records = play_seeds(
                    trainer.player,
                    exp.env_spec(exp.stages[-1]),
                    setup.decks[0],
                    setup.stakes[0],
                    seeds,
                    envs=exp.evaluation.envs,
                    device=trainer.device,
                    threads=trainer.threads,
                )
                result = ArmResult(
                    arm=arm.name,
                    training_seed=s,
                    decisions=trainer.decisions,
                    hours=round(trainer.seconds / 3600, 4),
                    games=len(records),
                    wins=sum(r.won for r in records),
                    mean_blinds=round(mean(r.blinds for r in records), 3),
                    mean_ante=round(mean(r.ante for r in records), 3),
                )
                done.write_text(json.dumps(asdict(result)) + "\n")
                results.append(result)
                (out / "report.md").write_text(report(study, results, budget, amount))
    return results


def report(
    study: Study, results: Sequence[ArmResult], budget: Budget, amount: float
) -> str:
    """The results as a Markdown table, with the spread that a difference has to beat."""
    spec = STUDIES[study]
    lines = [
        f"# {spec.question}",
        "",
        f"Every arm trained for {amount:,g} {budget}, and to the end of its last update, then played the same fresh seeds in jackdaw. In brackets: "
        "the lowest and highest result of its training seeds.",
        "",
        "| Arm | Training seeds | Win rate | Blinds a game | Decisions | Hours |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    spread = []
    for arm in spec.arms:
        mine = [r for r in results if r.arm == arm.name]
        if not mine:
            continue
        rates, blinds = [r.wins / r.games for r in mine], [r.mean_blinds for r in mine]
        spread.append(max(blinds) - min(blinds))
        lines.append(
            f"| {arm.name} | {len(mine)} "
            f"| {mean(rates):.1%} ({min(rates):.1%} to {max(rates):.1%}) "
            f"| {mean(blinds):.2f} ({min(blinds):.2f} to {max(blinds):.2f}) "
            f"| {mean(r.decisions for r in mine):,.0f} | {mean(r.hours for r in mine):.2f} |"
        )
    seeds = min((sum(r.arm == a.name for r in results) for a in spec.arms), default=0)
    lines += [""]
    if seeds < 3:
        lines.append(
            "**Too few training seeds to conclude anything**: two runs of the same arm can differ this much."
        )
    else:
        lines.append(
            f"Runs of the same arm differ by up to {max(spread):.2f} blinds: a smaller difference between arms "
            "is not a result."
        )
    return "\n".join(lines) + "\n"
