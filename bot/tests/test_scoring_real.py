"""Replay real logged plays (data/plays/*.jsonl) through the scoring engine.

Run with `-s` to see the per-joker report:
    uv run pytest tests/test_scoring_real.py -s
"""

import pytest
from balatro_rl.validate import PLAYS_DIR, run_report

TARGET_EXACT = 0.97


@pytest.fixture(scope="module")
def report():
    if not list(PLAYS_DIR.glob("*.jsonl")):
        pytest.skip("no logged plays; run scripts/collect_plays.py first")
    return run_report()


def test_deterministic_exact_match(report):
    print()
    print(report.text(show=15))
    assert report.det > 0
    assert report.det_rate >= TARGET_EXACT, (
        f"exact match {report.det_rate:.3f} < {TARGET_EXACT}"
    )


def test_random_plays_within_bounds(report):
    if report.rnd == 0:
        pytest.skip("no random plays logged")
    assert report.rnd_ok / report.rnd >= 0.95
