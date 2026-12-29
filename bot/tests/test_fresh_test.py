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


def game(seed, won, **kw):
    return {"seed": seed, "won": won, "deck": "CHECKERED", "stake": "WHITE", "policy": "net", **kw}


def write(root, bot, recs, ext="jsonl"):
    lines = [r if isinstance(r, str) else json.dumps(r) for r in recs]
    (root / "runs/eval" / f"fresh1_{bot}.{ext}").write_text("\n".join(lines))


def test_the_seeds_are_new():
    seeds = set(ft.seed_list())
    assert len(seeds) == 1000
    for other in ("dev_seeds.txt", "seedsets/confirm1.txt"):
        assert not seeds & set((BOT / other).read_text().split())


@pytest.mark.parametrize("how", ["plain", "nul bytes", "linked folder", "same test elsewhere"])
def test_a_seed_already_played_stops_the_check(root, tmp_path_factory, monkeypatch, how):
    monkeypatch.setattr(ft, "all_bot_dirs", lambda: [root])
    ft.check_seeds()
    line = json.dumps({"seed": ft.seed_list()[3]})
    if how == "plain":
        (root / "runs/eval/rl_x_train.jsonl").write_text(line)
    elif how == "nul bytes":
        (root / "runs/eval/rl_x_train.jsonl").write_text("\0\0\n" + line)
    elif how == "linked folder":
        away = tmp_path_factory.mktemp("away")
        (away / "x.jsonl").write_text(line)
        (root / "runs/linked").symlink_to(away)
    else:
        (root / "runs/eval/fresh1_ppo3v43.jsonl").write_text(line)
    with pytest.raises(SystemExit, match="already played"):
        ft.check_seeds()


def test_the_tests_own_records_are_not_a_leak(root, monkeypatch):
    monkeypatch.setattr(ft, "all_bot_dirs", lambda: [root])
    (root / "runs/fresh1").mkdir()
    (root / "runs/fresh1/plan.json").write_text("{}")
    write(root, "ppo3v43", [game(ft.seed_list()[0], True)])
    ft.check_seeds()


def test_resume_keeps_the_first_result_and_only_this_tests_games(root):
    write(
        root,
        "ppo3v43",
        [
            game("A", True),
            game("A", False),
            game("B", True, infra=True),
            game("Z", True),
            game("C", True, deck="RED"),
            game("D", True, policy="expert"),
            '{"seed": "E", "wo',
        ],
    )
    done, stuck, left = ft.progress("ppo3v43", ["A", "B", "C", "D", "E"])
    assert list(done) == ["A"] and done["A"]["won"] is True
    assert stuck == [] and left == ["B", "C", "D", "E"]


def test_a_seed_is_stuck_after_three_failures_unless_it_finished(root):
    write(root, "ppo3v43", [game("A", False)])
    write(root, "ppo3v43", [{"seed": s} for s in "AAABBBCC"], ext="infra.jsonl")
    done, stuck, left = ft.progress("ppo3v43", ["A", "B", "C"])
    assert (list(done), stuck, left) == (["A"], ["B"], ["C"])


def test_exact_p():
    assert ft.exact_p(0, 0) == 1.0
    assert ft.exact_p(5, 5) == 1.0
    assert ft.exact_p(0, 10) == pytest.approx(2 / 1024)
    assert ft.exact_p(10, 0) == ft.exact_p(0, 10)


def play_all(root, oneseed_only, pilot_only, stuck=0):
    """100 seeds; ppo3 loses all. `stuck`: pilot C has no result on this many seeds that one-seed won."""
    seeds = [f"S{i}" for i in range(100)]
    write(root, "oneseedv356", [game(s, i < oneseed_only) for i, s in enumerate(seeds)])
    pilot = [game(s, i >= 100 - pilot_only) for i, s in enumerate(seeds)]
    write(root, "pilotCv40", pilot[stuck:])
    write(root, "pilotCv40", [{"seed": s} for s in seeds[:stuck] * 3], ext="infra.jsonl")
    write(root, "ppo3v43", [game(s, False) for s in seeds])
    return ft.report(seeds)


@pytest.mark.parametrize(
    ("oneseed_only", "pilot_only", "says"),
    [(40, 10, "beat pilot C"), (10, 40, "did worse"), (20, 15, "no clear difference")],
)
def test_the_verdict_follows_the_main_comparison(root, oneseed_only, pilot_only, says):
    out = play_all(root, oneseed_only, pilot_only)
    assert says in out.splitlines()[-1]
    assert f"won alone {oneseed_only} vs {pilot_only}" in out


def test_a_verdict_that_hangs_on_stuck_seeds_is_not_settled(root):
    out = play_all(root, oneseed_only=22, pilot_only=9, stuck=2)
    assert "98 fresh seeds" in out and "2 stuck seeds" in out
    assert "not settled" in out.splitlines()[-1]


def test_results_stay_hidden_until_every_game_is_in(root):
    (root / "runs/fresh1").mkdir()
    (root / "runs/fresh1/plan.json").write_text(json.dumps({"games": 500}))
    write(root, "ppo3v43", [game(ft.seed_list()[0], True)])
    with pytest.raises(SystemExit, match="not every game"):
        ft.result(None)
