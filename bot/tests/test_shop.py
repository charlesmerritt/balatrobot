"""Shop valuation unit tests (cheap, no game instance)."""

from balatro_rl.shop import BuildEval, Valuer, blind_targets, project
from balatro_rl.state import Joker
from helpers import cards, full_deck_specs, joker, make_run


def shop_run(jokers=(), money=10, ante=1, levels=None):
    return make_run(
        "",
        full_deck_specs(),
        jokers=jokers,
        money=money,
        ante=ante,
        state="SHOP",
        levels=levels,
    )


def test_jokers_add_value_and_planets_level_main_hand():
    run = shop_run()
    ev = BuildEval(cards(full_deck_specs()), n=16, seed=1)
    V = Valuer(run, ev)
    ((v_jolly, k, _),) = V.joker_options(joker("j_jolly"), 3)
    assert k is None and v_jolly > 0.1
    # a pure-economy joker with no scoring effect is worth less than Jolly early
    ((v_credit, _, _),) = V.joker_options(joker("j_credit_card"), 1)
    assert v_credit < v_jolly
    assert V.planet_value("c_mercury") > V.planet_value("c_neptune")


def test_full_slots_offer_swaps():
    jk = [
        joker("j_joker"),
        joker("j_jolly"),
        joker("j_zany"),
        joker("j_mad"),
        joker("j_credit_card"),
    ]
    run = shop_run(jokers=jk, money=20)
    ev = BuildEval(cards(full_deck_specs()), n=12, seed=1)
    V = Valuer(run, ev)
    opts = V.joker_options(joker("j_duo"), 8)
    assert opts and all(k is not None for _, k, _ in opts)
    best = max(opts, key=lambda o: o[0])
    assert best[1] == 4  # replace the credit card


def test_scaling_jokers_are_projected():
    j = Joker(id=1, key="j_constellation", label="", effect="(Currently X1 Mult)")
    p = project(j, ante=2)
    assert p.key == "j_hologram" and "X1.5" in p.effect


def test_targets_follow_blinds():
    run = shop_run(ante=2)
    t = blind_targets(run)
    assert abs(sum(w for _, w, _ in t) - 1) < 1e-9
    assert t[0][0] == run.blinds["big"].score
    assert t[-1][0] == 2 * 5000  # ante 4 boss (two antes ahead)


def test_expected_top_order_statistics():
    import itertools

    from balatro_rl.shop import _expected_top

    vals = [0.1, 0.5, 0.2, 0.9, 0.3]
    # without replacement, n=3, best one: brute force
    combos = list(itertools.combinations(vals, 3))
    want = sum(max(c) for c in combos) / len(combos)
    assert abs(_expected_top(vals, 3, 1, False) - want) < 1e-12
    want2 = sum(sum(sorted(c)[-2:]) for c in combos) / len(combos)
    assert abs(_expected_top(vals, 3, 2, False) - want2) < 1e-12
    # with replacement, n=2
    prods = list(itertools.product(vals, repeat=2))
    want3 = sum(max(c) for c in prods) / len(prods)
    assert abs(_expected_top(vals, 2, 1, True) - want3) < 1e-12
    want4 = sum(sum(c) for c in prods) / len(prods)
    assert abs(_expected_top(vals, 2, 2, True) - want4) < 1e-12


def test_pack_values_are_simulated():
    run = shop_run()
    ev = BuildEval(cards(full_deck_specs()), n=12, seed=1)
    V = Valuer(run, ev)
    b = V.pack_value("p_buffoon_normal_1")
    assert b > 0.05
    assert V.pack_value("p_buffoon_jumbo_1") >= b
    c = V.pack_value("p_celestial_normal_1")
    assert c > 0
