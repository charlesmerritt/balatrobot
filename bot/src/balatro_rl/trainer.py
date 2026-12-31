"""The training loop: play, credit, update, evaluate, save, until the experiment's decisions are made."""

from __future__ import annotations

import hashlib
import json
import math
import secrets
import time
from collections import deque
from collections.abc import Callable
from pathlib import Path
from typing import IO, Any

import numpy as np
import torch

from balatro_rl import checkpoint
from balatro_rl.config import ConfigError, Experiment, Stage, from_plain
from balatro_rl.env import VecEnv
from balatro_rl.evaluate import play_seeds
from balatro_rl.learner import Batch, advantages, play, update
from balatro_rl.model import EntityPolicy, parameter_count
from balatro_rl.optim import Average, Optimizers
from balatro_rl.runlog import RunLog, code_version, hold_run, study_of
from balatro_rl.seeds import dev_seeds

# How often a playable checkpoint is kept, in updates.
KEEP_EVERY = 100


def pick_device(name: str = "auto") -> torch.device:
    if name != "auto":
        return torch.device(name)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _stream(games: int, decisions: int) -> int:
    """The start of a run's random game seeds. A resumed run, or a new stage, must not replay the games it
    has played, so this changes with the decisions made."""
    digest = hashlib.sha256(f"{games}/{decisions}".encode()).digest()
    return int.from_bytes(digest[:8]) >> 1


class Trainer:
    def __init__(
        self,
        exp: Experiment,
        runs: Path,
        *,
        device: torch.device | str = "auto",
        threads: int = 0,
        resume: bool = False,
        init: Path | None = None,
        hours: float | None = None,
        games: int | None = None,
        study: str | None = None,
        lock: IO | None = None,
        echo: Callable[[str], None] = print,
    ) -> None:
        self.exp, self.threads, self.echo = exp, threads, echo
        self.lock = lock or hold_run(runs, exp.name)
        # with `hours`, training lasts that long instead of `exp.decisions`, and stages, fades and
        # learning rates follow the time
        self.hours, self.seconds = hours, 0.0
        # which games are played: random, so that no run trains on another's games. Not the seed's
        # business, which picks the first weights and what is sampled. Kept over a resume.
        self.games = secrets.randbits(63) if games is None else games
        self.device = pick_device(str(device))
        if resume and study is None:
            study = study_of(runs / "rl" / exp.name)
        self.log = RunLog(runs, exp, study)
        if resume and init is not None:
            raise ConfigError("resume a run or start one from a checkpoint, not both")
        if not resume and (self.log.dir / "ckpt.pt").exists():
            raise ConfigError(
                f"{self.log.dir} already holds a run: resume it, or rename this one"
            )
        self.version = self.decisions = self.episodes = self.stage_index = 0
        self.stage_trained = 0  # the last one that got an update
        torch.manual_seed(exp.seed)
        self.policy = checkpoint.new_policy(exp).to(self.device)
        self.optimizers = Optimizers(self.policy, exp.stages[0].optimizer)
        ema = exp.update.ema_decay
        self.average = Average(self.policy, ema) if ema else None
        self.best = (-1.0, 0.0)  # win rate, then blinds
        self.recent: deque[bool] = deque(maxlen=200)
        if init is not None:
            self._start_from(init)
        if resume:
            self._resume()
        # A resumed run draws new random numbers, not the ones it began with.
        torch.manual_seed(exp.seed + self.version)
        self.rng = torch.Generator().manual_seed(exp.seed + self.version)
        if self.hours is None:
            self.stage_index = exp.stage_at(self.position)[0]
        self.stage = exp.stages[self.stage_index]
        self.env = self._make_env(self.stage)
        pin = self.device.type == "cuda"
        self.batch = Batch(exp.update.steps, exp.update.envs, pin)
        self.log.create(exp)
        self.log.event(
            "resume" if resume else "start",
            version=self.version,
            decisions=self.decisions,
            init=str(init) if init else None,
            games=f"unseeded, stream {self.games}",
            hparams=_flat(exp.to_plain()),
            code=code_version(Path(__file__).parents[2]),
        )

    def _start_from(self, path: Path) -> None:
        """Begin with another run's weights: same network, new optimizers and counters."""
        ck = checkpoint.load(path, self.device)
        if ck.experiment.model != self.exp.model:
            raise ConfigError(f"{path} holds another network ({ck.experiment.model})")
        weights = ck.policy.state_dict()
        same_critic = (
            ck.experiment.value == self.exp.value
            and ck.experiment.value_range() == self.exp.value_range()
        )
        if not same_critic:  # another reward: its estimates would be wrong here
            weights = {k: v for k, v in weights.items() if not k.startswith("critic_")}
        self.policy.load_state_dict(weights, strict=same_critic)
        if self.average is not None:
            self.average = Average(self.policy, self.average.decay)

    def _resume(self) -> None:
        ck = checkpoint.load(self.log.dir / "ckpt.pt", self.device)
        saved, now = ck.experiment, self.exp
        for part in ("model", "value", "credit", "rules", "update"):
            if getattr(saved, part) != getattr(now, part):
                raise ConfigError(f"[{part}] differs from the run being resumed")
        if saved.value_range() != now.value_range():
            raise ConfigError("the reward's range differs from the run being resumed")
        t = ck.training
        self.policy.load_state_dict(t["weights"])
        self.optimizers.load_state_dict(t["optimizers"])
        if self.average is not None:
            self.average.model.load_state_dict(ck.policy.state_dict())
            self.average.updates = t["average_updates"]
        self.version, self.decisions = ck.version, ck.decisions
        self.episodes, self.best = t["episodes"], tuple(t["best"])
        self.seconds, self.games = t["seconds"], t["games"]
        self.stage_index = self.stage_trained = t["stage"]
        if t["hours"] != self.hours:
            raise ConfigError(
                f"the run being resumed lasts {t['hours']} hours, not {self.hours}"
            )

    def _make_env(self, stage: Stage) -> VecEnv:
        env = VecEnv(
            self.exp.update.envs,
            self.exp.env_spec(stage),
            seed=_stream(self.games, self.decisions),
            threads=self.threads,
        )
        env.reset()
        return env

    @property
    def position(self) -> int:
        """How far training is, in decisions of `exp.decisions`."""
        if self.hours is None:
            return self.decisions
        done = min(1.0, self.seconds / 3600 / self.hours)
        return round(done * self.exp.decisions)

    @property
    def finished(self) -> bool:
        if self.hours is None:
            return self.decisions >= self.exp.decisions
        # each stage gets one update at least, though the time may be over
        last = self.stage_index == len(self.exp.stages) - 1
        return last and self.seconds >= self.hours * 3600

    @property
    def player(self) -> EntityPolicy:
        """The policy that evaluations and saved checkpoints use."""
        return self.average.model if self.average is not None else self.policy

    def _enter_stage(self) -> float:
        """Move to the stage the run is in. Returns how far through it is."""
        i, stage = self.exp.stage_at(self.position)
        if self.hours is not None and i > self.stage_index + 1:
            # an update can take longer than a stage: none is passed over
            i = self.stage_index + 1
            stage = self.exp.stages[i]
        if i != self.stage_index:
            before = self.stage
            # a game under way would keep a potential's advance that a new reward never takes back
            if (stage.setup, stage.reward.potential) != (
                before.setup,
                before.reward.potential,
            ):
                self.env = self._make_env(stage)
            else:
                self.env.set_reward(stage.reward.engine())
            self.stage_index, self.stage = i, stage
            self.log.event("stage", version=self.version, stage=i + 1)
            self.echo(f"stage {i + 1} of {len(self.exp.stages)}")
        start = self.exp.stages[i - 1].until if i else 0
        return min(1.0, (self.position - start) / (stage.until - start))

    def step(self) -> dict[str, Any]:
        """One update."""
        t0 = time.monotonic()
        share = self._enter_stage()
        stage, exp = self.stage, self.exp
        self.optimizers.set_rates(stage.optimizer, share)
        explore = stage.exploration
        explore_scale = 1 + (explore.final_share - 1) * share
        progress = stage.reward.progress_scale(self.position / exp.decisions)
        self.env.set_progress_scale(progress)

        b = self.batch
        eps, next_passed, next_values = play(self.policy, self.env, b, self.device)
        t1 = time.monotonic()
        adv = advantages(
            exp.credit,
            b.reward,
            b.done,
            b.is_strategy,
            b.passed,
            b.value.numpy(),
            next_passed,
            next_values,
        )
        stats = update(
            self.policy,
            self.optimizers,
            self.average,
            b,
            adv,
            exp.update,
            explore,
            explore_scale,
            stage.optimizer.max_grad_norm,
            self.device,
            self.rng,
        )
        t2 = time.monotonic()
        self.version += 1
        self.decisions += exp.update.decisions
        self.seconds += t2 - t0
        self.stage_trained = self.stage_index
        self.episodes += len(eps.won)
        self.recent.extend(eps.won)
        nan = math.nan
        line = {
            "version": self.version,
            "decisions": self.decisions,
            "stage": self.stage_index + 1,
            "train_games": self.episodes,
            "batch_games": len(eps.won),
            "batch_win_rate": float(np.mean(eps.won)) if eps.won else nan,
            "batch_mean_ante": float(np.mean(eps.ante)) if eps.ante else nan,
            "batch_mean_blinds": float(np.mean(eps.blinds)) if eps.blinds else nan,
            "batch_mean_decisions": float(np.mean(eps.steps)) if eps.steps else nan,
            "step_limit": eps.truncated,
            "recent200": {
                "games": len(self.recent),
                "win_rate": float(np.mean(self.recent)) if self.recent else nan,
            },
            "reward_mean": float(b.reward.sum() / max(1, len(eps.won))),
            "progress_share": _share(b.progress, b.reward),
            "progress_scale": progress,
            "play_s": round(t1 - t0, 2),
            "update_s": round(t2 - t1, 2),
            "decisions_per_s": round(exp.update.decisions / (t2 - t0), 1),
            "approx_kl": stats["kl"],
            "clipfrac": stats["clip_share"],
            "ent": stats["share_strategy"]
            * _zero(stats.get("entropy_strategy", math.nan))
            + stats["share_tactics"] * _zero(stats.get("entropy_tactics", math.nan)),
            **{k: v for k, v in stats.items() if k not in ("kl", "clip_share")},
        }
        self.log.metrics(_jsonable(line))
        return line

    def evaluate(self) -> dict:
        """Greedy games on the fixed development seeds, always on the last stage's first setup, so that
        every evaluation of a run can be compared with the others."""
        ev, setup = self.exp.evaluation, self.exp.stages[-1].setup
        records = play_seeds(
            self.player,
            self.exp.env_spec(self.stage),
            setup.decks[0],
            setup.stakes[0],
            dev_seeds(ev.games),
            envs=ev.envs,
            device=self.device,
            threads=self.threads,
        )
        result = self.log.evaluation(records, self.version)
        reached = (result["win_rate"], result["mean_blinds"])
        if reached > self.best:
            self.best = reached
            self._save_policy("best.pt")
        return result

    def _save_policy(self, name: str) -> None:
        checkpoint.save(
            self.log.dir / name, self.exp, self.player, self.version, self.decisions
        )

    def save(self) -> None:
        checkpoint.save(
            self.log.dir / "ckpt.pt",
            self.exp,
            self.player,
            self.version,
            self.decisions,
            training={
                "weights": self.policy.state_dict(),
                "optimizers": self.optimizers.state_dict(),
                "average_updates": self.average.updates if self.average else 0,
                "episodes": self.episodes,
                "best": list(self.best),
                "seconds": self.seconds,
                "hours": self.hours,
                "games": self.games,
                "stage": self.stage_trained,
            },
        )

    def run(self, stop: Callable[[], bool] = lambda: False) -> None:
        """Train to the end, or until `stop()`. Always leaves a checkpoint to resume from."""
        exp = self.exp
        self.echo(
            f"[{exp.name}] {parameter_count(self.policy):,} parameters on {self.device}, "
            f"{exp.update.decisions:,} decisions per update, {self.decisions:,} made of "
            + (f"{exp.decisions:,}" if self.hours is None else f"{self.hours:g} hours")
        )
        try:
            while not self.finished and not stop():
                self.log.status("running", version=self.version)
                line = self.step()
                self.echo(_one_line(line))
                every = exp.evaluation.every
                last = self.finished
                if every and (self.version % every == 0 or last):
                    ev = self.evaluate()
                    self.echo(
                        f"  jackdaw, greedy: {ev['wins']}/{ev['games']} = "
                        f"{ev['win_rate']:.1%} {ev['wilson95']}"
                    )
                    self.save()
                if self.version % KEEP_EVERY == 0:
                    self._save_policy(f"ckpt_v{self.version}.pt")
        finally:
            if all(p.isfinite().all() for p in self.policy.parameters()):
                self.save()
            else:
                self.echo("the weights are broken: keeping the last checkpoint")
            self.log.status("stopped", version=self.version)
            self.log.event("stop", version=self.version, decisions=self.decisions)


def resumed_experiment(runs: Path, name: str) -> Experiment:
    """The experiment a run directory was made with."""
    path = runs / "rl" / name / "config.json"
    if not path.exists():
        raise ConfigError(f"there is no run {name} in {runs / 'rl'}")
    saved = json.loads(path.read_text()).get("experiment")
    if saved is None:
        raise ConfigError(
            f"{name} was trained by the old trainer and can't be resumed here"
        )
    return from_plain(saved)


def _zero(x: float) -> float:
    return 0.0 if math.isnan(x) else x


def _share(progress: np.ndarray, reward: np.ndarray) -> float:
    """How much of the reward paid was for progress and not for winning or losing."""
    p, o = np.abs(progress).sum(), np.abs(reward - progress).sum()
    return float(p / (p + o)) if p + o > 0 else 0.0


def _jsonable(x):
    if isinstance(x, dict):
        return {k: _jsonable(v) for k, v in x.items()}
    if isinstance(x, float):
        return None if math.isnan(x) else round(x, 6)
    return x


def _flat(d: dict, prefix: str = "") -> dict:
    out = {}
    for k, v in d.items():
        if isinstance(v, list) and v and isinstance(v[0], dict):
            v = {str(i + 1): x for i, x in enumerate(v)}
        if isinstance(v, dict):
            out |= _flat(v, f"{prefix}{k}.")
        else:
            out[prefix + k] = v
    return out


def _one_line(m: dict) -> str:
    return (
        f"v{m['version']} {m['decisions']:,} | {m['batch_games']} games, "
        f"win {m['batch_win_rate']:.1%}, blinds {m['batch_mean_blinds']:.2f} | "
        f"kl {m['approx_kl']:.4f}, ev {m['explained_strategy']:.2f}/{m['explained_tactics']:.2f} | "
        f"{m['decisions_per_s']:,.0f}/s"
    )
