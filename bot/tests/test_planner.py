"""Planner / sim unit tests (cheap, no game instance)."""

import random

from balatro_rl.planner import Planner
from balatro_rl.scoring import best_play
from balatro_rl.sim import Ctx, fast_plays, p_all_ranks, p_at_least
from helpers import cards, full_deck_specs, hands, joker, make_run


def test_hypergeometric():
    # one ace among 4 in 44 cards, 5 draws
    p = p_at_least(44, 4, 5, 1)
    assert abs(p - (1 - (40 * 39 * 38 * 37 * 36) / (44 * 43 * 42 * 41 * 40))) < 1e-12
    assert p_at_least(10, 0, 5, 1) == 0.0
    assert p_at_least(10, 3, 5, 0) == 1.0
    # all-ranks with one missing rank == at least one of it
    assert abs(p_all_ranks(44, [4], 5) - p) < 1e-12
    assert p_all_ranks(44, [4, 4], 1) == 0.0


def test_fast_plays_cover_best_play():
    rng = random.Random(3)
    deck = full_deck_specs().split()
    jk = [joker("j_jolly"), joker("j_droll"), joker("j_crazy")]
    for _ in range(40):
        spec = " ".join(rng.sample(deck, 8))
        run = make_run(spec, jokers=jk)
        idx, res = best_play(run)
        ctx = Ctx(jokers=jk, hands=hands(), held_steel_possible=False)
        fb = ctx.best_fast(run.hand, 4, 3, 44)
        assert fb.score >= res.exp - 1e-6, (spec, fb, res.exp)
        assert len(fast_plays(run.hand, ctx)) < 60


def test_plays_winning_hand_now():
    run = make_run(
        "AH AD KS 7C 5D 4H 3S 2C", full_deck_specs("AH AD KS 7C 5D 4H 3S 2C"), score=60
    )
    out = Planner(budget=0.3, seed=1).plan(run)
    best = max(out, key=lambda p: p.value)
    assert best.kind == "play" and best.certain
    assert best.score >= 60


def test_prefers_keeping_gold_cards_when_winning():
    # pair of aces wins; the Gold king should stay in hand ($3 at round end)
    run = make_run(
        "AH AD KS+GOLD 7C 5D 4H 3S 2C",
        full_deck_specs("AH AD KS 7C 5D 4H 3S 2C"),
        score=60,
    )
    out = Planner(budget=0.3, seed=1).plan(run)
    best = max(out, key=lambda p: p.value)
    assert 2 not in best.idx


def test_chases_flush_draw():
    hand = "AH KH 9H 4H 7C 8D 2S 3D"
    run = make_run(
        hand,
        full_deck_specs(hand),
        score=900,
        hands_left=1,
        discards_left=3,
        levels={"Flush": 4},
    )
    out = Planner(budget=1.0, seed=2).plan(run)
    best = max(out, key=lambda p: p.value)
    assert best.kind == "discard", [(p.label, p.value) for p in out[:5]]
    hearts = {0, 1, 2, 3}
    assert not (set(best.idx) & hearts)


def test_psychic_plays_five_cards():
    hand = "AH AD KS 7C 5D 4H 3S 2C"
    run = make_run(hand, full_deck_specs(hand), score=20, boss="The Psychic")
    out = Planner(budget=0.3, seed=1).plan(run)
    best = max(out, key=lambda p: p.value)
    assert best.kind == "play" and len(best.idx) == 5


def test_masked_cards_never_targeted_by_plays():
    run = make_run(
        "AH AD KS 7C 5D 4H 3S 2C", full_deck_specs("AH AD KS 7C 5D 4H 3S 2C"), score=60
    )
    from dataclasses import replace

    from balatro_rl.state import PlayingCard

    run.hand[0] = PlayingCard.unknown(99)
    run.unseen_cards.append(cards("AH")[0])
    out = Planner(budget=0.3, seed=1).plan(run)
    for p in out:
        if p.kind == "play" and p.certain:
            assert 0 not in p.idx
    _ = replace


def test_held_key_cache_is_exact():
    """Scores cached by the reduced held key equal fresh engine scores."""
    from balatro_rl.scoring import ScoreInput, score_play

    rng = random.Random(5)
    deck = [c for c in cards(full_deck_specs())]
    deck += cards("KH+STEEL QS+STEEL 7D+STEEL#RED")
    jk = [
        joker("j_raised_fist"),
        joker("j_shoot_the_moon"),
        joker("j_baron"),
        joker("j_mime"),
        joker("j_blackboard"),
    ]
    ctx = Ctx(jokers=jk, hands=hands(), held_steel_possible=True)
    for _ in range(300):
        hand = rng.sample(deck, 8)
        k = rng.randint(1, 5)
        played, held = hand[:k], hand[k:]
        got = ctx.score(played, held, 2, 1, 40)[0]
        want = score_play(
            ScoreInput(
                played=played,
                held=held,
                jokers=jk,
                hands=hands(),
                hands_left=2,
                discards_left=1,
                deck_size=40,
            )
        ).exp
        assert got == want


def test_blind_plays_under_the_mark_use_face_cards():
    """Face-down cards under The Mark are faces: a blind play can be valued."""
    from balatro_rl.state import PlayingCard

    hand = "KH KD 7C 5D 4H 3S 2C 9S"
    run = make_run(
        hand,
        full_deck_specs(hand),
        score=10_000,
        hands_left=1,
        discards_left=0,
        boss="The Mark",
    )
    run.hand[0] = PlayingCard.unknown(90)
    run.hand[1] = PlayingCard.unknown(91)
    run.unseen_cards.extend(cards("KH KD"))
    out = Planner(budget=0.5, seed=3).plan(run)
    blind = [p for p in out if "blind" in p.label or getattr(p, "blind", False)]
    assert blind
    # sampled scores come from face cards, so a blind pair/high is > junk
    assert max(p.score for p in blind) > 0


def test_p_at_least_more_good_cards_than_unseen():
    # the expert's keep_options summed two ranks' unseen counts past the unseen
    # total (pilot C actor crash: math.comb(total - good, ...) with n < 0)
    assert p_at_least(3, 5, 2, 1) == 1.0
    assert p_at_least(3, 5, 2, 3) == 0.0  # cannot draw 3 from 2 draws
    assert p_at_least(10, 4, 3, 1) == 1 - (6 * 5 * 4) / (10 * 9 * 8)
