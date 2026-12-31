"""The environment as Python sees it. Its rules are tested in rust/src."""

import json

import numpy as np
import pytest
from balatro_rl import _core
from balatro_rl.env import (
    ACTION_DIM,
    NUM_SUBSETS,
    OBS_FIELDS,
    VecEnv,
    content_table,
    move_label,
    subset_table,
)
from helpers import tiny


def random_moves(env: VecEnv, rng: np.random.Generator) -> np.ndarray:
    noise = rng.random(env.obs.mask.shape, np.float32)
    return (noise * env.obs.mask).argmax(1)


def new_env(n: int, seed: int = 0, auto_reset: bool = True, **changes) -> VecEnv:
    exp = tiny(**changes)
    spec = exp.env_spec(exp.stages[0])
    env = VecEnv(n, spec, seed=seed, threads=2, auto_reset=auto_reset)
    env.reset()
    return env


def test_every_state_offers_a_move_and_finite_facts():
    env, rng = new_env(8), np.random.default_rng(0)
    ended = 0
    for _ in range(300):
        assert env.obs.mask.any(1).all()
        for name, _, kind in OBS_FIELDS:
            if kind is np.float32:
                assert np.isfinite(getattr(env.obs, name)).all(), name
        ended += int(env.step(random_moves(env, rng)).done.sum())
    assert ended > 20


def test_the_same_seed_gives_the_same_games_whatever_the_threads():
    exp = tiny()
    runs = []
    for threads in (1, 3):
        env = VecEnv(6, exp.env_spec(exp.stages[0]), seed=7, threads=threads)
        env.reset()
        rng, seen = np.random.default_rng(1), []
        for _ in range(120):
            out = env.step(random_moves(env, rng))
            seen.append((env.obs.global_feats.copy(), out.reward.copy()))
        runs.append(seen)
    for (g1, r1), (g2, r2) in zip(*runs, strict=True):
        assert (g1 == g2).all() and (r1 == r2).all()


def test_a_chosen_game_seed_repeats_and_an_idle_environment_waits():
    env = new_env(2, auto_reset=False)
    for i in (0, 1):
        env.reset_one(i, "7K2M9QAB", "b_blue", 1)
    env.observe()
    for name, _, _ in OBS_FIELDS:
        a = getattr(env.obs, name)
        assert (a[0] == a[1]).all(), name
    before = env.obs.global_feats[1].copy()
    env.step(np.array([int(env.obs.mask[0].argmax()), -1]))
    assert (env.obs.global_feats[1] == before).all()


def test_an_illegal_move_is_an_error():
    env = new_env(2)
    illegal = int((env.obs.mask[0] == 0).argmax())
    with pytest.raises(ValueError, match="not legal"):
        env.step(np.array([illegal, int(env.obs.mask[1].argmax())]))


def test_arrays_that_share_memory_are_refused():
    env = VecEnv(2, tiny().env_spec(tiny().stages[0]), threads=1)
    env.obs.tok_slot = env.obs.tok_kind
    with pytest.raises(ValueError, match="share memory"):
        env.observe()


def test_a_bad_spec_is_an_error():
    exp = tiny()
    spec = json.loads(exp.env_spec(exp.stages[0]))
    for change in ({"decks": ["b_purple"]}, {"stakes": [9]}, {"bonus": 1}):
        with pytest.raises(ValueError):
            VecEnv(1, json.dumps({**spec, **change}))


def test_snapshots_restore():
    env, rng = new_env(1, auto_reset=False), np.random.default_rng(3)
    env.reset_one(0, "7K2M9QAB")
    env.observe()
    saved, seen = env.snapshot(0), env.obs.tok_center.copy()
    env.step(random_moves(env, rng))
    env.restore(0, saved)
    env.observe()
    assert (env.obs.tok_center == seen).all()


def test_the_progress_part_can_be_turned_off():
    reward = {"template": "milestone", "win": 4.0}
    totals = {}
    for scale in (1.0, 0.0):
        env, rng = new_env(16, seed=5, reward=reward), np.random.default_rng(5)
        env.set_progress_scale(scale)
        total = 0.0
        for _ in range(200):
            out = env.step(random_moves(env, rng))
            total += float(np.abs(out.reward).sum())
        totals[scale] = total
    assert totals[1.0] > 0 and totals[0.0] == 0


def test_tables():
    subsets = subset_table()
    assert subsets.shape == (NUM_SUBSETS, 10) and len(np.unique(subsets, axis=0)) == 637
    assert set(subsets.sum(1)) == {1, 2, 3, 4, 5}
    content = content_table()
    assert np.isfinite(content).all() and content.shape[1] == _core.D_CONTENT
    labels = [move_label(i) for i in range(ACTION_DIM)]
    assert len(set(labels)) == ACTION_DIM
