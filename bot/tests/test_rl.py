"""RL stack: featurization, numpy/torch forward equivalence, ragged batches, GAE."""

import sys
from pathlib import Path

import numpy as np
import pytest
from balatro_rl.dataset import Ragged
from balatro_rl.features import CX_DIM, G_DIM, JX_DIM, collate, featurize, progress
from balatro_rl.vocab import INDEX, tok

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

SUMMARY = {
    "state": "SHOP",
    "ante": 3,
    "round": 7,
    "money": 14,
    "deck_name": "RED",
    "blind": None,
    "blinds": {
        "small": {
            "name": "Small Blind",
            "score": 2000,
            "status": "DEFEATED",
            "tag": "Boss Tag",
        },
        "big": {
            "name": "Big Blind",
            "score": 3000,
            "status": "UPCOMING",
            "tag": "Charm Tag",
        },
        "boss": {"name": "The Wall", "score": 8000, "status": "UPCOMING", "tag": ""},
    },
    "hands_left": 4,
    "discards_left": 4,
    "chips": 0,
    "reroll_cost": 5,
    "hand": [],
    "hand_limit": 8,
    "jokers": [
        {
            "key": "j_green_joker",
            "effect": "+1 Mult per hand played (Currently +6 Mult)",
            "edition": "FOIL",
            "sell": 2,
            "eternal": False,
            "debuff": False,
        },
        {
            "key": "j_constellation",
            "effect": "(Currently X1.3 Mult)",
            "edition": None,
            "sell": 3,
            "eternal": False,
            "debuff": False,
        },
    ],
    "joker_limit": 5,
    "consumables": [{"key": "c_jupiter", "set": "PLANET"}],
    "consumable_limit": 2,
    "levels": {"Flush": [3, 65, 8, 5, 0], "Pair": [1, 10, 2, 9, 0]},
    "vouchers": ["v_grabber"],
    "unseen": {"KD": 2, "KD+GLASS~FOIL#RED": 1, "AS+STONE": 1, "??": 1},
}
CANDS = [
    {"kind": "leave", "label": "leave shop", "f": {"value": 0.0}},
    {
        "kind": "buy",
        "label": "buy j_baron $8",
        "f": {
            "value": 0.31,
            "item": "j_baron",
            "set": "JOKER",
            "cost": 8,
            "dv": 0.4,
            "util": 0.0,
        },
    },
    {
        "kind": "swap",
        "label": "sell j_green_joker buy j_baron $8",
        "f": {
            "value": 0.2,
            "item": "j_baron",
            "set": "JOKER",
            "cost": 8,
            "dv": 0.3,
            "util": 0.0,
            "sell": "j_green_joker",
        },
    },
    {
        "kind": "buy",
        "label": "pack p_celestial_jumbo_2 $6",
        "f": {
            "value": 0.05,
            "item": "p_celestial_jumbo_2",
            "set": "BOOSTER",
            "cost": 6,
        },
    },
    {
        "kind": "reroll",
        "label": "reroll $5",
        "f": {"value": -0.02, "cost": 5, "ev": 0.04},
    },
]


def test_featurize_shapes_and_tokens():
    f = featurize("SHOP", SUMMARY, CANDS, {"base": 4.2, "main": "Flush"})
    assert (
        f["g"].shape == (G_DIM,)
        and f["jx"].shape == (2, JX_DIM)
        and f["cx"].shape == (5, CX_DIM)
    )
    assert list(f["jid"]) == [tok("j_green_joker"), tok("j_constellation")]
    assert f["cid"][2, 1] == tok("j_green_joker")  # sold joker of the swap
    assert f["cid"][3, 0] == INDEX["p_celestial_jumbo"]
    assert np.isfinite(f["g"]).all() and np.isfinite(f["cx"]).all()
    # the expert's argmax has gap 0 and is_best = 1
    assert progress(SUMMARY) == pytest.approx(7 / 24)


def test_numpy_forward_matches_torch():
    torch = pytest.importorskip("torch")
    from balatro_rl.policy_net import (
        NumpyPolicy,
        build_torch_net,
        export_npz,
        to_torch_batch,
    )

    torch.manual_seed(0)
    net = build_torch_net()
    feats = [
        featurize("SHOP", SUMMARY, CANDS, {}),
        featurize("SHOP", dict(SUMMARY, jokers=[], consumables=[]), CANDS[:2], {}),
    ]
    b = collate(feats)
    with torch.no_grad():
        lt, vt = net(to_torch_batch(b, "cpu"))
    path = Path("/tmp") / f"test_rl_{np.random.randint(1 << 30)}.npz"
    try:
        export_npz(net, path, {"phases": ["SHOP"]})
        npol = NumpyPolicy.load(path)
    finally:
        path.unlink(missing_ok=True)
    for i, f in enumerate(feats):
        ln, vn = npol.forward(f)
        k = len(f["cid"])
        assert np.allclose(ln, lt[i, :k].numpy(), atol=1e-4)
        assert vn == pytest.approx(float(vt[i]), abs=1e-4)
    # ragged storage gives the same padded batch as collate
    R = Ragged()
    for f in feats:
        R.add(f, a=0)
    rb = R.freeze().batch(np.arange(2))
    for k in b:
        assert np.array_equal(b[k], rb[k]), k


def test_gae_monte_carlo_and_shaping():
    from train import gae

    games = [
        {"rec": {"won": True}, "steps": [{"prog": 0.0}, {"prog": 0.1}, {"prog": 0.5}]},
        {"rec": {"won": False}, "steps": [{"prog": 0.2}, {"prog": 0.3}]},
    ]
    v = np.array([0.3, 0.4, 0.6, 0.2, 0.1], dtype=np.float32)
    _, ret = gae(games, v, 1.0, 0.0)
    assert np.allclose(ret, [1, 1, 1, 0, 0])
    _, ret = gae(games, v, 1.0, 0.5)  # potential-based: return = won - Phi(s_t)
    assert np.allclose(ret, [1.0, 0.95, 0.75, -0.1, -0.15])


def test_value_report_explained_variance_and_calibration():
    from train import value_report

    games = [
        {"rec": {"won": True}, "steps": [{"prog": 0.0}, {"prog": 0.5}]},
        {"rec": {"won": False}, "steps": [{"prog": 0.0}, {"prog": 13 / 24}]},
    ]
    # a perfect critic explains all of the outcome; a constant one none of it
    assert value_report(games, np.array([1.0, 1.0, 0.0, 0.0]), 0.0)["ev"] == 1.0
    assert value_report(games, np.array([0.5] * 4), 0.0)["ev"] == 0.0
    # with shaping the target is won - shaping * prog, so V + shaping * prog is the P(win) estimate
    v = np.array([1.0, 1.0 - 0.5 * 0.5, 0.0, -0.5 * 13 / 24])
    rep = value_report(games, v, 0.5)
    assert rep["ev"] == 1.0
    bins, ante = rep["calib"]["bins"], rep["calib"]["ante"]
    assert bins[0] == [2, 0.0, 0] and bins[9] == [2, 2.0, 2]
    assert sum(b[0] for b in bins) == 4
    # prog 0 -> ante 1, prog 12/24 -> ante 5, prog 13/24 -> ante 5 (13 // 3 + 1)
    assert ante[0] == [2, 1.0, 1] and ante[4] == [2, 1.0, 1]
    # every game won: no outcome variance to explain
    assert value_report(games[:1], np.array([0.9, 0.9]), 0.0)["ev"] is None
    assert value_report([], np.zeros(0), 0.0) == {"ev": None, "calib": None}


def test_phase_report_splits_by_phase():
    from train import PHASE_KEYS, phase_report

    phase = np.array([0, 0, 2, 2, 2])
    dev = np.array([1, 0, 0, 0, 1])
    n = len(PHASE_KEYS)
    sums = {k: np.zeros(n) for k in ("n", "ent", "kl_bc", "approx_kl", "clipfrac")}
    sums["n"][[0, 2]] = [4, 6]  # two epochs over the batch
    sums["ent"][[0, 2]] = [4.0, 3.0]
    rep = phase_report(phase, dev, sums)
    assert set(rep) == {"SHOP", "BLIND_SELECT"}
    assert rep["SHOP"]["steps"] == 2 and rep["SHOP"]["dev_rate"] == 0.5
    assert rep["SHOP"]["ent"] == 1.0 and rep["BLIND_SELECT"]["ent"] == 0.5
    assert rep["BLIND_SELECT"]["dev_rate"] == pytest.approx(1 / 3, abs=1e-4)


def test_feature_v2_widening_keeps_the_policy():
    """A v1 net widened to v2 inputs (zero columns) gives the same logits and
    value on v2 features as the v1 net on v1 features."""
    torch = pytest.importorskip("torch")
    from balatro_rl.features import CX_DIM_V, G_DIM_V
    from balatro_rl.policy_net import build_torch_net, load_state_into, to_torch_batch

    torch.manual_seed(1)
    old = build_torch_net()
    new = build_torch_net(feat_version=2)
    widened = load_state_into(new, old.state_dict())
    assert set(widened) == {"state.0.weight", "v_state.0.weight", "cand.0.weight"}
    info = {
        "base": 4.2,
        "main": "Flush",
        "st": [0.5, -0.2, -1.0, -3.0, 0.9, 0.4, 0.1, 0.0, 0.0, 0.3, -0.5],
    }
    f1 = featurize("SHOP", SUMMARY, CANDS, info)
    f2 = featurize("SHOP", SUMMARY, CANDS, info, version=2)
    assert f2["g"].shape == (G_DIM_V[2],) and f2["cx"].shape == (5, CX_DIM_V[2])
    assert f2["g"][G_DIM_V[1]] == 1.0  # strength present
    c1 = CX_DIM_V[1]
    assert f2["cx"][1, c1] == 1.0  # Baron is an xMult joker
    assert list(f2["cx"][2, c1 : c1 + 2]) == [
        1.0,
        -1.0,
    ]  # swap: + Baron, - Green Joker (scaling)
    assert f2["cx"][3, c1 + 3] == 0.0
    with torch.no_grad():
        l1, v1 = old(to_torch_batch(collate([f1]), "cpu"))
        l2, v2 = new(to_torch_batch(collate([f2]), "cpu"))
    assert torch.allclose(l1, l2, atol=1e-5) and torch.allclose(v1, v2, atol=1e-5)


def test_predrawn_drop_is_used_once_and_marks_expert_unknown():
    from typing import Any, cast

    import numpy as np
    from balatro_rl.actions import Action, Decision
    from balatro_rl.rl_policy import NetPolicy
    from balatro_rl.state import parse

    class Net:
        meta = {"cfg": {"feat_version": 3}}

        def forward(self, f):
            return np.zeros(len(f["cid"])), 0.0

    p = NetPolicy(
        cast(Any, Net()),  # a stand-in for NumpyPolicy: meta and forward only
        phases=("SHOP",),
        greedy=False,
        record=True,
        seed=0,
        drop_p=1.0,
    )
    assert p.predraw_drop("SHOP") is True
    assert p.predraw_drop("BLIND_SELECT") is False and p._pre_drop is None
    g = {
        "state": "SHOP",
        "money": 4,
        "ante_num": 1,
        "round_num": 1,
        "hand": {"cards": []},
    }
    c = [
        Action("leave", [("next_round", {})], "leave"),
        Action("reroll", [("reroll", {})], "reroll"),
    ]
    dec = Decision("SHOP", parse(g), c, {}, {})
    p.predraw_drop("SHOP")
    p.choose(dec)
    assert p.steps[-1]["drop"] is True and p.steps[-1]["expert"] == -1
    assert p._pre_drop is None  # consumed
