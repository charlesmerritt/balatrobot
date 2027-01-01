"""Credit, the PPO update, and whole training runs."""

import json
from typing import Any

import numpy as np
import pytest
import torch
from balatro_rl import checkpoint
from balatro_rl.config import build
from balatro_rl.env import VecEnv
from balatro_rl.learner import (
    Batch,
    advantages,
    clipped_loss,
    play,
    sample,
    standardised,
    update,
)
from balatro_rl.model import ILLEGAL
from balatro_rl.optim import Average, Optimizers
from balatro_rl.templates import ConfigError, CreditMode, CreditSpec
from balatro_rl.trainer import Trainer, resumed_experiment
from helpers import tiny

CPU = torch.device("cpu")


def credit(mode: str, **lams: float) -> CreditSpec:
    return CreditSpec(CreditMode(mode), **lams)


def reference(spec, reward, done, strategy, value, last_value):
    """The two chains written out plainly, for one environment (`credit.rs` is what trains)."""
    steps = len(reward)
    adv = np.zeros(steps)
    for t in range(steps):
        own = strategy[t] if spec.mode is not CreditMode.SINGLE else None
        lam = spec.lam_strategy if own else spec.lam_tactics
        total, weight, gained, v = 0.0, 1.0, 0.0, value[t]
        for k in range(t, steps):
            gained += reward[k]
            end = done[k]
            following = k + 1 == steps or own is None or strategy[k + 1] == own
            if end or following:
                if end:
                    v_next = 0.0
                else:
                    v_next = value[k + 1] if k + 1 < steps else last_value
                total += weight * (gained + v_next - v)
                if end or k + 1 == steps:
                    break
                weight, gained, v = weight * lam, 0.0, v_next
        adv[t] = total
    return adv


@pytest.mark.parametrize("mode", ["single", "two_timescale"])
def test_credit_matches_the_written_out_sums_when_one_kind_decides(mode):
    """With a single kind of decision both modes are plain GAE."""
    rng = np.random.default_rng(0)
    t, n = 40, 3
    reward = rng.normal(size=(t, n)).astype(np.float32)
    done = rng.random((t, n)) < 0.1
    value = rng.normal(size=(t, n)).astype(np.float32)
    last = rng.normal(size=n).astype(np.float32)
    spec = credit(mode, lam_tactics=0.9, lam_strategy=0.8)
    zeros = np.zeros((t, n))
    got = advantages(spec, reward, done, zeros, zeros, value, np.zeros(n), last)
    for i in range(n):
        want = reference(
            spec, reward[:, i], done[:, i], zeros[:, i], value[:, i], last[i]
        )
        np.testing.assert_allclose(got[:, i], want, atol=1e-4)


def test_strategy_credit_does_not_fade_over_the_plays_in_between():
    """A buy, then thirty plays, then a win."""
    t = 31
    reward = np.zeros((t, 1))
    reward[-1] = 1.0
    done = np.zeros((t, 1))
    done[-1] = 1
    strategy = np.zeros((t, 1))
    strategy[0] = 1
    zeros = np.zeros((t, 1))
    args = (reward, done, strategy, zeros, zeros, np.zeros(1), np.zeros(1))
    one = advantages(credit("single"), *args)[0, 0]
    two = advantages(credit("two_timescale"), *args)[0, 0]
    assert one == pytest.approx(0.95**30, rel=1e-4)
    assert two == pytest.approx(1.0)


def test_sampling_never_takes_an_illegal_move():
    logits = torch.full((4000, 6), ILLEGAL)
    logits[:, 2], logits[:, 5] = 0.0, 1.0
    a, logp = sample(logits)
    assert set(a.tolist()) == {2, 5}
    share = float((a == 5).float().mean())
    assert share == pytest.approx(1 / (1 + np.exp(-1.0)), abs=0.04)
    p5 = float(logp[a == 5][0].exp())
    assert p5 == pytest.approx(1 / (1 + np.exp(-1.0)), abs=1e-4)


def test_advantages_are_scaled_within_each_kind():
    x = torch.cat([torch.randn(500) * 0.01, torch.randn(20) * 50 + 9])
    kind = torch.arange(520) >= 500
    out = standardised(x, kind)
    for k in (False, True):
        assert abs(float(out[kind == k].mean())) < 1e-5
        assert float(out[kind == k].std(correction=0)) == pytest.approx(1.0, abs=1e-4)
    assert float(standardised(torch.tensor([3.0]), torch.tensor([True]))) == 3.0


def one_update(exp, **spec_changes):
    torch.manual_seed(0)
    policy = checkpoint.new_policy(exp)
    env = VecEnv(exp.update.envs, exp.env_spec(exp.stages[0]), seed=1, threads=2)
    env.reset()
    batch = Batch(exp.update.steps, exp.update.envs, pin=False)
    _, passed, last = play(policy, env, batch, CPU)
    adv = advantages(
        exp.credit,
        batch.reward,
        batch.done,
        batch.is_strategy,
        batch.passed,
        batch.value.numpy(),
        passed,
        last,
    )
    stage = exp.stages[0]
    before = {k: v.clone() for k, v in policy.state_dict().items()}
    import dataclasses

    stats = update(
        policy,
        Optimizers(policy, stage.optimizer),
        Average(policy, 0.9),
        batch,
        adv,
        dataclasses.replace(exp.update, **spec_changes),
        stage.exploration,
        1.0,
        1.0,
        CPU,
        torch.Generator().manual_seed(0),
    )
    return policy, before, batch, stats


def test_the_batch_remembers_what_the_policy_did():
    """Recomputed on the stored observations, the log-probabilities are the ones played with."""
    exp = tiny()
    _, before, batch, stats = one_update(exp)
    policy = checkpoint.new_policy(exp)
    policy.load_state_dict(before)
    n = batch.steps * batch.envs
    with torch.inference_mode():
        out = policy({k: v.reshape(n, *v.shape[2:]) for k, v in batch.obs.items()})
    action = batch.action.reshape(n)
    logp = out.logits.log_softmax(-1).gather(-1, action[:, None]).squeeze(-1)
    torch.testing.assert_close(logp, batch.logp.reshape(n), atol=2e-3, rtol=0)
    assert batch.obs["mask"].reshape(n, -1).gather(1, action[:, None]).all()
    assert stats["steps"] == 2 and np.isfinite(list(stats.values())).all()


def test_microbatches_change_nothing_but_memory():
    exp = tiny()
    whole, *_ = one_update(exp, microbatch=64)
    parts, *_ = one_update(exp, microbatch=10)
    for a, b in zip(whole.parameters(), parts.parameters(), strict=True):
        torch.testing.assert_close(a, b, atol=1e-4, rtol=1e-3)


def test_the_clipped_objective():
    """Worked by hand: a good move's gain is capped, a bad move's cost is not."""
    ratio, a = torch.tensor([1.5, 0.5, 0.5, 1.5]), torch.tensor([1.0, -1.0, 1.0, -1.0])
    want = torch.tensor([-1.2, 0.8, -0.5, 1.5])
    torch.testing.assert_close(clipped_loss(ratio, a, 0.2), want)


def test_a_batch_of_one_kind_trains(tmp_path):
    """The first decision of every run is a strategy decision."""
    exp = tiny(update={"envs": 8, "steps": 1, "minibatch": 8, "microbatch": 8})
    line = Trainer(exp, tmp_path, device="cpu", echo=lambda _: None).step()
    assert line["share_strategy"] == 1.0


def test_two_runs_never_play_the_same_games(tmp_path):
    """Not even with the same seed, which picks the first weights."""
    a, b = (
        Trainer(tiny(name=n), tmp_path, device="cpu", echo=lambda _: None) for n in "ab"
    )
    assert a.games != b.games
    for x, y in zip(a.policy.parameters(), b.policy.parameters(), strict=True):
        assert torch.equal(x, y)
    assert a.env.snapshot(0) != b.env.snapshot(0)


def test_the_games_played_are_the_streams(tmp_path):
    """A study gives its arms the same games; a run that goes on after a stop keeps to its own."""
    exp = tiny(seed=1)
    a, b = (
        Trainer(tiny(name=n, seed=s), tmp_path, device="cpu", games=7, echo=print)
        for n, s in (("a", 1), ("b", 2))
    )
    assert a.env.snapshot(0) == b.env.snapshot(0)
    first = Trainer(exp, tmp_path, device="cpu", echo=print)
    first.save()
    with pytest.raises(ConfigError, match="training already"):
        Trainer(exp, tmp_path, device="cpu", resume=True, echo=print)
    first.lock.close()
    again = Trainer(exp, tmp_path, device="cpu", resume=True, echo=print)
    assert again.games == first.games
    assert again.env.snapshot(0) == first.env.snapshot(0)


def test_an_update_stops_before_a_step_that_goes_too_far():
    exp = tiny(optimizer={"lr": 0.05, "lr_muon": 0.05})
    *_, stats = one_update(exp, epochs=30, target_kl=0.001)
    assert stats["stopped_early"] == 1 and 1 <= stats["steps"] < 60
    *_, free = one_update(exp, epochs=4, target_kl=0.0)
    assert free["stopped_early"] == 0 and free["steps"] == 8


# ---- whole runs --------------------------------------------------------------------------------------


def quiet(_: str) -> None:
    pass


def lines(path) -> list[dict]:
    return [json.loads(x) for x in path.read_text().splitlines()]


def test_a_run_trains_evaluates_stops_and_resumes(tmp_path):
    exp = tiny()
    first = Trainer(exp, tmp_path, device="cpu", threads=2, echo=quiet)
    calls = iter([False, False, True])
    first.run(stop=lambda: next(calls))
    first.lock.close()
    rd = tmp_path / "rl/tiny"
    assert first.version == 2 and (rd / "best.pt").exists()
    assert [m["decisions"] for m in lines(rd / "metrics.jsonl")] == [128, 256]
    ev = lines(rd / "eval.jsonl")
    assert (ev[0]["games"], ev[0]["engine"]) == (4, "jackdaw")
    with pytest.raises(ConfigError, match="already holds a run"):
        Trainer(exp, tmp_path, device="cpu", echo=quiet)

    again = resumed_experiment(tmp_path, "tiny")
    assert again == exp
    second = Trainer(again, tmp_path, device="cpu", threads=2, resume=True, echo=quiet)
    assert (second.version, second.decisions) == (2, 256)
    for a, b in zip(first.policy.parameters(), second.policy.parameters(), strict=True):
        assert torch.equal(a, b)
    s1, s2 = first.optimizers.state_dict(), second.optimizers.state_dict()
    assert json.dumps(s1, default=lambda t: t.tolist()) == json.dumps(
        s2, default=lambda t: t.tolist()
    )
    second.run()
    assert second.decisions == exp.decisions
    assert [e["kind"] for e in lines(rd / "events.jsonl")] == ["start", "stop"] + [
        "resume",
        "stop",
    ]
    ck = checkpoint.load(rd / "ckpt.pt")
    assert (ck.version, ck.experiment) == (4, exp)


def test_a_run_with_another_network_cannot_be_resumed(tmp_path):
    Trainer(tiny(), tmp_path, device="cpu", echo=quiet).save()
    other = tiny(credit={"template": "single_chain"})
    with pytest.raises(ConfigError, match=r"\[credit\] differs"):
        Trainer(other, tmp_path, device="cpu", resume=True, echo=quiet)


def test_stages_change_the_setup_and_the_reward(tmp_path):
    exp = tiny(
        evaluation={"every": 0},
        stage=[
            {"until": 256, "reward": {"template": "milestone"}},
            {"setup": {"template": "red_white"}, "reward": {"template": "win_only"}},
        ],
    )
    t = Trainer(exp, tmp_path, device="cpu", threads=2, echo=quiet)
    envs = []
    while t.decisions < exp.decisions:
        t.step()
        envs.append(id(t.env))
    assert len(set(envs)) == 2 and envs[0] == envs[1] and envs[2] == envs[3]
    m = lines(tmp_path / "rl/tiny/metrics.jsonl")
    assert [x["stage"] for x in m] == [1, 1, 2, 2]


def test_a_run_can_start_from_another_s_weights(tmp_path):
    t = Trainer(tiny(), tmp_path, device="cpu", echo=quiet)
    t.save()
    path = tmp_path / "rl/tiny/ckpt.pt"
    exp = tiny(name="next", reward={"template": "win_only"})
    u = Trainer(exp, tmp_path, device="cpu", init=path, echo=quiet)
    a, b = t.policy.state_dict(), u.policy.state_dict()
    assert torch.equal(a["blocks.0.fc1.weight"], b["blocks.0.fc1.weight"])
    assert u.decisions == 0
    bigger = tiny(name="bigger", model={"template": "entity_small"})
    with pytest.raises(ConfigError, match="another network"):
        Trainer(bigger, tmp_path, device="cpu", init=path, echo=quiet)


def test_a_checkpoint_whose_critics_have_another_range_is_refused(tmp_path):
    """What their bins stand for isn't in the weights."""
    exp, path = build({}), tmp_path / "ckpt.pt"
    checkpoint.save(path, exp, checkpoint.new_policy(exp), 7, 1000)
    assert checkpoint.load(path).version == 7
    saved = torch.load(path, weights_only=True)
    torch.save({**saved, "value_range": [-1.0, 1.0]}, path)
    with pytest.raises(ConfigError, match="range"):
        checkpoint.load(path)


def test_broken_weights_never_replace_the_checkpoint(tmp_path):
    t = Trainer(tiny(), tmp_path, device="cpu", threads=2, echo=quiet)
    t.step()
    t.save()
    good = {k: v.clone() for k, v in t.policy.state_dict().items()}
    with torch.no_grad():
        next(t.policy.parameters()).fill_(float("nan"))
    with pytest.raises((RuntimeError, ValueError, FloatingPointError)):
        t.run()
    kept = checkpoint.load(tmp_path / "rl/tiny/ckpt.pt")
    assert kept.version == 1
    for k, v in kept.training["weights"].items():
        assert torch.equal(v, good[k]), k


def test_an_update_with_a_broken_gradient_leaves_the_weights_alone(monkeypatch):
    def broken(params, _):
        return torch.tensor(float("inf"))

    monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_", broken)
    policy = None
    real = checkpoint.new_policy

    def remember(exp):
        nonlocal policy
        policy = real(exp)
        return policy

    monkeypatch.setattr(checkpoint, "new_policy", remember)
    with pytest.raises(FloatingPointError):
        one_update(tiny())
    assert policy is not None
    assert all(p.isfinite().all() for p in policy.parameters())


def test_the_best_checkpoint_gets_better_before_the_first_win(tmp_path, monkeypatch):
    from balatro_rl import trainer
    from balatro_rl.evaluate import GameRecord
    from balatro_rl.templates import Engine

    t = Trainer(tiny(), tmp_path, device="cpu", echo=quiet)
    best = tmp_path / "rl/tiny/best.pt"
    kept = []
    for version, blinds in enumerate((3, 9, 5), start=1):
        lost = GameRecord(
            "A", "CHECKERED", "WHITE", Engine.JACKDAW, False, 2, blinds, 9
        )
        monkeypatch.setattr(trainer, "play_seeds", lambda *a, lost=lost, **k: [lost])
        t.version = version
        t.evaluate()
        kept.append(checkpoint.load(best).version)
    assert kept == [1, 2, 2]


def test_a_resumed_run_draws_new_random_numbers(tmp_path):
    exp = tiny(evaluation={"every": 0})
    t = Trainer(exp, tmp_path, device="cpu", threads=2, echo=quiet)
    first = torch.rand(4)
    t.step()
    t.save()
    t.lock.close()
    Trainer(exp, tmp_path, device="cpu", resume=True, echo=quiet)
    assert not torch.equal(first, torch.rand(4))


def test_an_old_checkpoint_is_refused_with_a_reason(tmp_path):
    path = tmp_path / "net.pt"
    torch.save({"model": {}}, path)
    with pytest.raises(ConfigError, match="not a checkpoint of this version"):
        checkpoint.load(path)


def test_a_run_ends_when_its_budget_is_spent(tmp_path):
    exp = tiny()
    by_time = Trainer(exp, tmp_path, device="cpu", echo=lambda _: None, hours=1.0)
    by_time.seconds = 3599.9
    # 99.997% of the hour is not all of it, even where the position rounds up
    assert not by_time.finished
    by_time.seconds = 3600.0
    assert by_time.finished


def test_no_stage_is_passed_over_when_time_runs_faster_than_updates(tmp_path):
    exp = tiny(decisions=3 * 128, stage=[{"until": 128}, {"until": 256}, {}])
    t = Trainer(exp, tmp_path, device="cpu", echo=lambda _: None, hours=1.0)
    seen = []
    for spent in (0.0, 0.9, 0.95):
        t.seconds = spent * 3600
        seen.append(t.step()["stage"])
    assert seen == [1, 2, 3]


def test_every_stage_trains_before_the_time_is_over(tmp_path, monkeypatch):
    """Also when an update takes more than its share, and when the run stops in between."""
    exp = tiny(
        decisions=3 * 128,
        stage=[{"until": 128}, {"until": 256}, {}],
        evaluation={"every": 0, "games": 4, "envs": 4},
    )
    options: dict[str, Any] = {"device": "cpu", "echo": print, "hours": 1.0}
    seen, step = [], Trainer.step

    def slow(self) -> dict[str, Any]:
        line = step(self)
        self.seconds += 0.9 * 3600
        seen.append(line["stage"])
        return line

    monkeypatch.setattr(Trainer, "step", slow)
    for resume in (False, True):  # one stage each, then the rest
        calls = iter([False])
        t = Trainer(exp, tmp_path, resume=resume, **options)
        t.run(lambda calls=calls: next(calls, True))
        t.lock.close()
    again = Trainer(exp, tmp_path, resume=True, **options)
    again.run()
    assert seen == [1, 2, 3] and again.finished


def test_a_stage_that_only_began_is_not_done(tmp_path, monkeypatch):
    exp = tiny(decisions=2 * 128, stage=[{"until": 128}, {}])
    options: dict[str, Any] = {"device": "cpu", "echo": print, "hours": 1.0}
    t = Trainer(exp, tmp_path, **options)
    t.step()
    t.seconds = 3600.0

    def fails(*_: Any) -> None:
        raise RuntimeError("no")

    with monkeypatch.context() as m, pytest.raises(RuntimeError, match="no"):
        m.setattr("balatro_rl.trainer.play", fails)
        t.run()
    t.lock.close()
    again = Trainer(exp, tmp_path, resume=True, **options)
    assert not again.finished
    assert again.step()["stage"] == 2 and again.finished


def test_a_new_potential_starts_new_games(tmp_path):
    """A game under way would keep an advance that the new reward never takes back."""
    stages = [
        {"until": 128, "reward": {"template": "blind_potential"}},
        {"until": 256, "reward": {"template": "win_only"}},
        {"reward": {"template": "win_loss"}},
    ]
    t = Trainer(tiny(stage=stages), tmp_path, device="cpu", echo=print)
    envs = []
    for _ in range(3):
        t.step()
        envs.append(t.env)
    assert envs[0] is not envs[1] and envs[1] is envs[2]
