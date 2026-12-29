"""scripts/fresh_test.py: the seed set, resuming, and the paired comparison (no game instance)."""

import json
import sys
from pathlib import Path

import pytest

BOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BOT / "scripts"))

import fresh_test as ft  # noqa: E402


@pytest.fixture
def root(tmp_path, monkeypatch):
    (tmp_path / "runs/eval").mkdir(parents=True)
    monkeypatch.setattr(ft, "ROOT", tmp_path)
    return tmp_path


def write(root, bot, recs):
    lines = [r if isinstance(r, str) else json.dumps(r) for r in recs]
    (root / "runs/eval" / f"fresh1_{bot}.jsonl").write_text("\n".join(lines))


def test_the_seeds_are_new():
    seeds = set(ft.seed_list())
    assert len(seeds) == 1000
    for other in ("dev_seeds.txt", "seedsets/confirm1.txt"):
        assert not seeds & set((BOT / other).read_text().split())


def test_a_seed_already_played_stops_the_check(root, monkeypatch):
    monkeypatch.setattr(ft, "all_bot_dirs", lambda: [root])
    ft.check_seeds()
    seed = ft.seed_list()[3]
    (root / "runs/eval/rl_x_train.jsonl").write_text(json.dumps({"seed": seed}))
    with pytest.raises(SystemExit, match="already played"):
        ft.check_seeds()


def test_resume_keeps_the_first_result_and_replays_infra_and_torn_lines(root):
    write(
        root,
        "ppo3v43",
        [
            {"seed": "A", "won": True},
            {"seed": "A", "won": False},
            {"seed": "B", "won": True, "infra": True},
            {"seed": "Z", "won": True},
            '{"seed": "C", "wo',
        ],
    )
    got = ft.games_of("ppo3v43", ["A", "B", "C"])
    assert list(got) == ["A"] and got["A"]["won"] is True


def test_exact_p():
    assert ft.exact_p(0, 0) == 1.0
    assert ft.exact_p(5, 5) == 1.0
    assert ft.exact_p(0, 10) == pytest.approx(2 / 1024)
    assert ft.exact_p(10, 0) == ft.exact_p(0, 10)


@pytest.mark.parametrize(
    ("oneseed_only", "pilot_only", "says"),
    [(40, 10, "beat pilot C"), (10, 40, "did worse"), (20, 15, "no clear difference")],
)
def test_the_verdict_follows_the_main_comparison(root, oneseed_only, pilot_only, says):
    seeds = [f"S{i}" for i in range(100)]
    write(root, "oneseedv356", [{"seed": s, "won": i < oneseed_only} for i, s in enumerate(seeds)])
    write(root, "pilotCv40", [{"seed": s, "won": i >= 100 - pilot_only} for i, s in enumerate(seeds)])
    write(root, "ppo3v43", [{"seed": s, "won": False} for s in seeds])
    out = ft.report(seeds)
    assert says in out.splitlines()[-1]
    assert f"won alone {oneseed_only} vs {pilot_only}" in out


def test_results_stay_hidden_until_every_game_is_in(root):
    (root / "runs/fresh1").mkdir()
    (root / "runs/fresh1/plan.json").write_text(json.dumps({"games": 500}))
    write(root, "ppo3v43", [{"seed": ft.seed_list()[0], "won": True}])
    with pytest.raises(SystemExit, match="not every game"):
        ft.result(None)
