"""Every legal move as a candidate (ADR 0003): generator merge, feature v3, warm start, K buckets."""

from __future__ import annotations

import numpy as np
import pytest
from balatro_rl.actions import Action
from balatro_rl.dataset import bucket_batches
from balatro_rl.features import KINDS, SETS, collate, featurize
from balatro_rl.legal import WideGenerator, call_key, target_sets


def test_target_sets_follow_game_limits():
    assert len(target_sets("c_death", 8)) == 28  # exactly 2
    assert len(target_sets("c_star", 8)) == 8 + 28 + 56  # 1..3
    assert len(target_sets("c_justice", 8)) == 8


def test_call_key_ignores_card_order_but_not_joker_order():
    assert call_key("play", {"cards": [2, 0]}) == call_key("play", {"cards": [0, 2]})
    assert call_key("rearrange", {"jokers": [1, 0]}) != call_key(
        "rearrange", {"jokers": [0, 1]}
    )


def test_merge_splits_sequences_and_keeps_the_best_value():
    gen = WideGenerator(expert=None)
    legal = [
        Action("sell", [("sell", {"joker": 0})], "sell j_a", {"key": "j_a"}),
        Action("buy", [("buy", {"card": 1})], "buy j_b", {"item": "j_b"}),
        Action("leave", [("next_round", {})], "leave", {}),
    ]
    scored = [
        Action("leave", [("next_round", {})], "leave shop", {"value": 0.0}),
        Action(
            "swap",
            [("sell", {"joker": 0}), ("buy", {"card": 1})],
            "swap 1",
            {"value": 0.3},
        ),
        Action(
            "swap",
            [("sell", {"joker": 0}), ("buy", {"card": 2})],
            "swap 2",
            {"value": 0.5},
        ),
    ]
    out = gen.merge(scored, legal)
    assert [len(a.calls) for a in out] == [1, 1, 1]
    sell = out[0]
    assert (
        sell.features["scored"]
        and sell.features["value"] == 0.5
        and sell.features["seq"] == "swap"
    )
    assert not out[1].features.get("scored")  # the buy is scored at the next decision
    assert out[2].features["scored"]


def test_cap_keeps_scored_then_best_exact_score():
    gen = WideGenerator(expert=None, k_cap=3)
    cands = [
        Action("play", [("play", {"cards": [i]})], str(i), {"score": float(i)})
        for i in range(6)
    ]
    cands[0].features["scored"] = True
    out = gen.cap(cands)
    assert [a.label for a in out] == ["0", "5", "4"]


def _cands():
    return [
        {
            "kind": "play",
            "calls": [["play", {"cards": [0, 1]}]],
            "label": "p",
            "f": {
                "scored": True,
                "planner": True,
                "value": 0.9,
                "p_clear": 0.9,
                "score": 300.0,
                "hand": "Pair",
            },
        },
        {
            "kind": "play",
            "calls": [["play", {"cards": [2]}]],
            "label": "q",
            "f": {"scored": False, "score": 50.0},
        },
        {
            "kind": "discard",
            "calls": [["discard", {"cards": [2, 3]}]],
            "label": "d",
            "f": {"scored": False},
        },
    ]


SUMMARY = {
    "hand": ["AS", "AH", "2C", "3D"],
    "jokers": [],
    "consumables": [],
    "money": 4,
}


def test_v3_value_columns_only_for_scored_and_dropout_blanks_them():
    base = len(KINDS) + len(SETS) + 1
    f = featurize("SELECTING_HAND", SUMMARY, _cands(), {}, version=3)
    cx = f["cx"]
    assert cx[0, base] > 0 and cx[1, base] == 0 and cx[2, base] == 0
    scored_col = 60
    assert cx[:, scored_col].tolist() == [1.0, 0.0, 0.0]
    assert cx[1, base + 6] == pytest.approx(np.log1p(3) / np.log(1000))
    d = featurize("SELECTING_HAND", SUMMARY, _cands(), {}, version=3, drop=True)["cx"]
    assert d[:, scored_col].sum() == 0 and d[0, base] == 0
    assert d[0, base + 13] == 0  # P(clear) blanked
    assert d[0, base + 14] == cx[0, base + 14]  # exact score kept


def test_v3_warm_start_reproduces_v1_net_when_every_candidate_is_scored():
    torch = pytest.importorskip("torch")
    from balatro_rl.policy_net import build_torch_net, load_state_into, to_torch_batch

    torch.manual_seed(0)
    n1 = build_torch_net(feat_version=1).eval()
    n3 = build_torch_net(feat_version=3).eval()
    load_state_into(n3, n1.state_dict())
    cands = _cands()
    for i, c in enumerate(cands):  # untied values: v3 ranks ties equally, v1 did not
        c["f"]["scored"] = True
        c["f"].setdefault("value", 0.1 * i)
    s = {**SUMMARY, "shop": [{"key": "j_joker", "set": "JOKER", "cost": 9}]}
    f1 = featurize("SELECTING_HAND", s, cands, {}, version=1)
    f3 = featurize("SELECTING_HAND", s, cands, {}, version=3)
    col = len(KINDS) + len(SETS) + 1 + 6
    f3["cx"][:, col] = f1["cx"][:, col]  # K/20 became log(1+K)/log(1000)
    with torch.no_grad():
        l1, v1 = n1(to_torch_batch(collate([f1]), "cpu"))
        l3, v3 = n3(to_torch_batch(collate([f3]), "cpu"))
    assert torch.allclose(l1, l3, atol=1e-5) and torch.allclose(v1, v3, atol=1e-5)


def test_bucket_batches_cover_every_row_within_budget():
    rng = np.random.default_rng(0)
    nk = np.concatenate(
        [np.full(500, 9), np.full(300, 441), np.full(5, 1024), np.full(40, 2)]
    )
    bs = bucket_batches(nk, rng, max_rows=256, cand_budget=8192)
    seen = np.concatenate(bs)
    assert sorted(seen.tolist()) == list(range(len(nk)))
    for b in bs:
        assert len(b) <= 256 and len(b) * nk[b].max() <= 8192
        assert nk[b].max() <= 2 * max(1, nk[b].min())  # one K bucket per minibatch
