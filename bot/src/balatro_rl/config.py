"""An experiment: one choice from every family of templates, and how it is trained and evaluated.

A config is a TOML file (`configs/`). Every section is optional:

    name = "checkered"
    decisions = 50_000_000        # training length

    [reward]
    template = "milestone"        # a member of templates.RewardTemplate
    win = 5.0                     # and what to change in it

    [[stage]]                     # later stages of training, each until `until` decisions
    until = 20_000_000
    [stage.setup]
    template = "red_white"

A stage changes only the sections it names, and only those in `STAGED`. The last stage lasts to the end.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from balatro_rl.templates import (
    FAMILIES,
    ConfigError,
    CreditSpec,
    ExplorationSpec,
    ModelSpec,
    OptimizerSpec,
    RewardSpec,
    RulesSpec,
    SetupSpec,
    UpdateSpec,
    ValueSpec,
    override,
    return_bounds,
    to_plain,
)

# What may change between stages: nothing that would change the network or the batch.
STAGED = ("setup", "reward", "optimizer", "exploration")


# the seeds in dev_seeds.txt
DEV_GAMES = 1000


@dataclass(frozen=True)
class EvaluationSpec:
    """Greedy evaluations during training, in jackdaw. Never the headline number: that comes
    from Balatro (`scripts/evaluate.py --engine balatro`)."""

    # updates between evaluations (0 = none)
    every: int = 20
    games: int = 256
    envs: int = 128

    def validate(self) -> None:
        if self.every < 0 or self.games < 1 or self.envs < 1:
            raise ConfigError(
                "evaluation.every must be 0 or more, games and envs 1 or more"
            )
        if self.every and self.games > DEV_GAMES:
            raise ConfigError(f"evaluation.games can be at most {DEV_GAMES}")


@dataclass(frozen=True)
class Stage:
    """What holds until `until` decisions have been made."""

    until: int
    setup: SetupSpec
    reward: RewardSpec
    optimizer: OptimizerSpec
    exploration: ExplorationSpec


@dataclass(frozen=True)
class Experiment:
    name: str
    seed: int
    decisions: int
    rules: RulesSpec
    credit: CreditSpec
    model: ModelSpec
    value: ValueSpec
    update: UpdateSpec
    evaluation: EvaluationSpec
    stages: tuple[Stage, ...]

    def stage_at(self, decisions: int) -> tuple[int, Stage]:
        for i, s in enumerate(self.stages):
            if decisions < s.until:
                return i, s
        return len(self.stages) - 1, self.stages[-1]

    def value_range(self) -> tuple[float, float]:
        """The returns any stage can give."""
        return return_bounds([s.reward for s in self.stages])

    def env_spec(self, stage: Stage) -> str:
        """The JSON the environment is built from (`EnvSpec` in rust/src/env.rs)."""
        return json.dumps(
            {
                **to_plain(self.rules),
                "decks": [d.key for d in stage.setup.decks],
                "stakes": [s.level for s in stage.setup.stakes],
                "reward": stage.reward.engine(),
            }
        )

    def to_plain(self) -> dict[str, Any]:
        return to_plain(self)

    def fingerprint(self) -> str:
        """The same for two configs that mean the same experiment, whatever it is called."""
        d = self.to_plain()
        del d["name"], d["seed"]
        return hashlib.sha256(json.dumps(d, sort_keys=True).encode()).hexdigest()[:12]


_SCALARS = {"name": str, "seed": int, "decisions": int}
_SECTIONS = {**FAMILIES, "evaluation": None}


def _check_sections(where: str, table: Mapping[str, Any], known: Any) -> None:
    unknown = sorted(set(table) - set(known))
    if unknown:
        raise ConfigError(
            f"{where} has no {', '.join(unknown)}; it has {', '.join(sorted(known))}"
        )


def build(raw: Mapping[str, Any]) -> Experiment:
    """An experiment from a parsed config, with every template filled in and checked."""
    _check_sections("the config", raw, {*_SCALARS, *_SECTIONS, "stage"})
    scalars: dict[str, Any] = {"name": "experiment", "seed": 0, "decisions": 50_000_000}
    for k, kind in _SCALARS.items():
        if k in raw:
            if type(raw[k]) is not kind:
                raise ConfigError(f"{k} must be {kind.__name__}, got {raw[k]!r}")
            scalars[k] = raw[k]
    if scalars["decisions"] < 1:
        raise ConfigError("decisions must be at least 1")
    if not scalars["name"].replace("-", "").replace("_", "").isalnum():
        raise ConfigError("name may hold letters, digits, - and _")
    for k in _SECTIONS:
        if not isinstance(raw.get(k, {}), Mapping):
            raise ConfigError(f"[{k}] must be a section")
    specs = {k: f.resolve(k, raw.get(k)) for k, f in FAMILIES.items()}
    evaluation = override("evaluation", EvaluationSpec(), raw.get("evaluation", {}))
    evaluation.validate()

    base = {k: specs.pop(k) for k in STAGED}
    stages = []
    tables = raw.get("stage", [])
    if not isinstance(tables, list):
        raise ConfigError("stages are written [[stage]]")
    for i, t in enumerate(tables, start=1):
        _check_sections(f"stage {i}", t, {"until", *STAGED})
        until = t.get("until", scalars["decisions"])
        if type(until) is not int or until <= (stages[-1].until if stages else 0):
            raise ConfigError(
                f"stage {i}: until must be a number above the stage before"
            )
        now = {}
        for k in STAGED:
            section = t.get(k, {})
            name = f"stage {i}.{k}"
            now[k] = (
                FAMILIES[k].resolve(name, section)
                if "template" in section
                else override(name, base[k], section)
            )
        if now["optimizer"].kind is not base["optimizer"].kind:
            raise ConfigError(
                f"stage {i} cannot change the optimizer's kind, only its rates"
            )
        stages.append(Stage(until=until, **now))
    if not stages:
        stages = [Stage(until=scalars["decisions"], **base)]
    if stages[-1].until != scalars["decisions"]:
        raise ConfigError("the last stage must end with training (leave its until out)")
    if specs["credit"].gamma < 1 and any(s.reward.potential for s in stages):
        raise ConfigError("reward.potential needs credit.gamma = 1")
    # a stage is chosen for a whole update: a shorter one could be passed over
    update, start = specs["update"].decisions, 0
    for i, stage in enumerate(stages, start=1):
        if len(stages) > 1 and stage.until - start < update:
            raise ConfigError(
                f"stage {i} is shorter than one update ({update:,} decisions)"
            )
        start = stage.until
    exp = Experiment(**scalars, **specs, evaluation=evaluation, stages=tuple(stages))
    return _learnable(exp)


def _learnable(exp: Experiment) -> Experiment:
    """Refuses rewards in which a critic, with its 32-bit numbers, can't tell a win from a loss."""
    lo, hi = exp.value_range()
    for stage in exp.stages:
        gain = stage.reward.win - stage.reward.loss
        if gain < 1e-3 - 1e-9 or hi - lo > 1e5 * gain:
            raise ConfigError(
                "reward: winning is worth too little for a critic to tell it from losing"
            )
    return exp


def load(path: str | Path, overrides: list[str] | None = None) -> Experiment:
    """Read a config, with `section.key=value` overrides (values as in TOML; bare words are text)."""
    path = Path(path)
    try:
        raw = tomllib.loads(path.read_text())
    except tomllib.TOMLDecodeError as e:
        raise ConfigError(f"{path}: {e}") from None
    raw.setdefault("name", path.stem)
    for text in overrides or []:
        apply_override(raw, text)
    return build(raw)


def apply_override(raw: dict[str, Any], text: str) -> None:
    key, sep, value = text.partition("=")
    parts = key.strip().split(".")
    if not sep or not all(parts) or len(parts) > 2:
        raise ConfigError(f"{text!r}: write section.key=value or key=value")
    try:
        parsed = tomllib.loads(f"v = {value}")["v"]
    except tomllib.TOMLDecodeError:
        parsed = value.strip()
    table = raw
    if len(parts) == 2:
        table = raw.setdefault(parts[0], {})
        if not isinstance(table, dict):
            raise ConfigError(f"{text!r}: {parts[0]} is not a section")
    if parts[-1] == "template":
        # another template starts from its own values, not the last one's changes
        table.clear()
    table[parts[-1]] = parsed


def from_plain(d: Mapping[str, Any]) -> Experiment:
    """The experiment `Experiment.to_plain` wrote (a run directory, a checkpoint)."""

    def spec(kind: Any, section: str, values: Mapping[str, Any]) -> Any:
        family = FAMILIES[section]
        base = family[family.default]
        names = {f.name for f in dataclasses.fields(kind)}
        if set(values) != names:
            raise ConfigError(f"saved [{section}] does not match this version")
        return override(section, base, values)

    try:
        stages = tuple(
            Stage(
                until=s["until"],
                setup=spec(SetupSpec, "setup", s["setup"]),
                reward=spec(RewardSpec, "reward", s["reward"]),
                optimizer=spec(OptimizerSpec, "optimizer", s["optimizer"]),
                exploration=spec(ExplorationSpec, "exploration", s["exploration"]),
            )
            for s in d["stages"]
        )
        exp = Experiment(
            name=d["name"],
            seed=d["seed"],
            decisions=d["decisions"],
            rules=spec(RulesSpec, "rules", d["rules"]),
            credit=spec(CreditSpec, "credit", d["credit"]),
            model=spec(ModelSpec, "model", d["model"]),
            value=spec(ValueSpec, "value", d["value"]),
            update=spec(UpdateSpec, "update", d["update"]),
            evaluation=override("evaluation", EvaluationSpec(), d["evaluation"]),
            stages=stages,
        )
    except KeyError as e:
        raise ConfigError(f"the saved experiment has no {e}") from None
    return _learnable(exp)
