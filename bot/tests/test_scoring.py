"""Scoring rules from G.FUNCS.evaluate_play / Card:calculate_joker (hand-derived)."""

import math

from balatro_rl.scoring import ScoreInput, parse_joker_value, score_play
from balatro_rl.state import Consumable
from helpers import cards, hands, joker


def score(played, held="", jokers=(), **kw):
    inp = ScoreInput(
        played=cards(played),
        held=cards(held) if held else [],
        jokers=list(jokers),
        hands=kw.pop("hands", None) or hands(),
        **kw,
    )
    return score_play(inp)


def test_base_hands():
    assert score("KD KS").min == (10 + 10 + 10) * 2
    assert score("KD KS 3C").min == 60  # kicker doesn't score
    assert score("2H 4H 6H 8H TH").min == (35 + 30) * 4
    assert score("AH").min == (5 + 11) * 1
    lvl = hands({"Pair": 3})  # +15 chips +1 mult per level
    assert score("KD KS", hands=lvl).min == (40 + 20) * 4


def test_enhancements_editions_seals():
    assert score("KD+BONUS KS").min == (10 + 40 + 10) * 2
    assert score("KD+MULT KS").min == 30 * (2 + 4)
    assert score("KD+GLASS KS").min == 30 * 4
    assert score("KD+STONE").min == (5 + 50) * 1
    assert score("KD~FOIL KS").min == 80 * 2
    assert score("KD~HOLO KS").min == 30 * 12
    assert score("KD~POLYCHROME KS").min == 30 * 3
    assert score("KD#RED KS").min == 40 * 2  # red seal retriggers
    assert score("KD! KS").min == 20 * 2  # debuffed card scores nothing


def test_order_mult_then_xmult_within_card():
    # Mult card + polychrome: +4 then x1.5 (edition after playing_card)
    assert score("KD+MULT~POLYCHROME KS").min == math.floor(30 * ((2 + 4) * 1.5))


def test_held_cards():
    assert score("KD KS", held="5H+STEEL").min == math.floor(30 * 3.0)
    assert score("KD KS", held="5H+STEEL#RED").min == math.floor(30 * 2 * 1.5 * 1.5)
    assert score("KD KS", held="5H+STEEL!").min == 60  # debuffed steel: nothing
    mime = [joker("j_mime")]
    assert score("KD KS", held="5H+STEEL", jokers=mime).min == math.floor(
        30 * 2 * 1.5 * 1.5
    )
    # Mime only retriggers cards that did something
    assert score("KD KS", held="5H", jokers=mime).min == 60


def test_plus_jokers():
    assert score("KD KS", jokers=[joker("j_joker")]).min == 30 * 6
    assert score("KD KS", jokers=[joker("j_jolly")]).min == 30 * 10
    assert score("KD KS KC 2D 2H", jokers=[joker("j_jolly"), joker("j_mad")]).min == (
        40 + 34
    ) * (4 + 8 + 10)
    assert score("KD KS", jokers=[joker("j_sly")]).min == 80 * 2
    assert score("KD KS", jokers=[joker("j_half")]).min == 30 * 22
    assert score("KD KS", jokers=[joker("j_abstract"), joker("j_egg")]).min == 30 * (
        2 + 6
    )
    assert score("KD KS", jokers=[joker("j_stuntman")]).min == 280 * 2


def test_per_card_jokers():
    assert score("KD KS", jokers=[joker("j_greedy_joker")]).min == 30 * 5
    assert score("KD KS", jokers=[joker("j_scary_face")]).min == 90 * 2
    assert score("AD AS", jokers=[joker("j_scholar")]).min == (32 + 40) * 10
    assert score("TD TS", jokers=[joker("j_walkie_talkie")]).min == (30 + 20) * 10
    assert score("8D 8S", jokers=[joker("j_fibonacci")]).min == 26 * 18
    assert score("KD QS JS", jokers=[joker("j_photograph")]).min == math.floor(
        15 * 2
    )  # high card K, x2
    # photograph only on the first face card: two faces in a pair -> x2 once
    assert score("KD KS", jokers=[joker("j_photograph")]).min == 30 * 4
    # Sock and Buskin retriggers faces (Scary Face then counts twice)
    js = [joker("j_scary_face"), joker("j_sock_and_buskin")]
    assert score("KD KS", jokers=js).min == (10 + 4 * 40) * 2


def test_retrigger_jokers():
    assert (
        score("KD KS", jokers=[joker("j_hanging_chad")]).min == (10 + 10 * 3 + 10) * 2
    )
    assert score("2D 2S", jokers=[joker("j_hack")]).min == (10 + 8) * 2
    assert score("KD KS", jokers=[joker("j_selzer")]).min == 50 * 2
    assert score("KD KS", jokers=[joker("j_dusk")], hands_left=1).min == 50 * 2
    assert score("KD KS", jokers=[joker("j_dusk")], hands_left=2).min == 30 * 2


def test_hiker_counts_on_retriggers():
    # first pass +10, hiker adds 5, red-seal pass +15
    assert score("KD#RED", jokers=[joker("j_hiker")]).min == (5 + 10 + 15) * 1


def test_held_jokers():
    assert score("2D 2S", held="KH KC", jokers=[joker("j_baron")]).min == math.floor(
        14 * 2 * 1.5 * 1.5
    )
    assert score("2D 2S", held="QH", jokers=[joker("j_shoot_the_moon")]).min == 14 * 15
    # raised fist: lowest held rank, last one on ties; 2x its nominal
    assert score(
        "KD KS", held="9H 3C 3D", jokers=[joker("j_raised_fist")]
    ).min == 30 * (2 + 6)
    assert score("KD KS", held="AH", jokers=[joker("j_raised_fist")]).min == 30 * (
        2 + 22
    )
    assert score("KD KS", held="5S 7C", jokers=[joker("j_blackboard")]).min == 30 * 6
    assert score("KD KS", held="5S 7H", jokers=[joker("j_blackboard")]).min == 60
    assert score("KD KS", held="", jokers=[joker("j_blackboard")]).min == 30 * 6


def test_joker_editions_and_order():
    # holo (+10) before joker_main, polychrome after it
    js = [joker("j_joker", edition="HOLO")]
    assert score("KD KS", jokers=js).min == 30 * 16
    js = [joker("j_joker", edition="POLYCHROME")]
    assert score("KD KS", jokers=js).min == math.floor(30 * (6 * 1.5))
    js = [joker("j_duo"), joker("j_joker")]  # x2 then +4
    assert score("KD KS", jokers=js).min == 30 * 8
    js = [joker("j_joker"), joker("j_duo")]  # +4 then x2
    assert score("KD KS", jokers=js).min == 30 * 12
    # debuffed jokers do nothing (edition included)
    js = [joker("j_joker", edition="FOIL", debuff=True)]
    assert score("KD KS", jokers=js).min == 60


def test_blueprint_brainstorm_baseball():
    js = [joker("j_blueprint"), joker("j_joker")]
    assert score("KD KS", jokers=js).min == 30 * 10
    js = [joker("j_joker"), joker("j_blueprint")]  # nothing to the right
    assert score("KD KS", jokers=js).min == 30 * 6
    js = [joker("j_duo"), joker("j_brainstorm")]
    assert score("KD KS", jokers=js).min == 30 * 8
    js = [joker("j_blueprint"), joker("j_four_fingers")]  # not blueprint-compatible
    assert score("KD KS", jokers=js).min == 60
    # baseball: x1.5 per uncommon joker, applied right after that joker
    js = [joker("j_fibonacci"), joker("j_baseball")]  # fibonacci is uncommon
    assert score("8D 8S", jokers=js).min == math.floor(26 * (18 * 1.5))
    js = [joker("j_mime"), joker("j_baseball")]  # even with no effect of its own
    assert score("KD KS", jokers=js).min == 90


def test_scaling_jokers_before_phase():
    green = joker(
        "j_green_joker",
        "+1 Mult per hand played -1 Mult per discard (Currently +3 Mult)",
    )
    assert score("KD KS", jokers=[green]).min == 30 * (2 + 4)
    bus = joker("j_ride_the_bus", "(Currently +2 Mult)")
    assert score("9D 9S", jokers=[bus]).min == 28 * 5
    assert score("KD KS", jokers=[bus]).min == 60  # face resets to 0
    runner = joker("j_runner", "(Currently +15 Chips)")
    assert score("2H 3D 4C 5S 6H", jokers=[runner]).min == (50 + 30) * 4
    sq = joker("j_square", "(Currently 4 Chips)")
    assert score("KD KS 2H 3C", jokers=[sq]).min == 38 * 2


def test_parse_values_and_float_rebuild():
    v = parse_joker_value("j_constellation", "(Currently X1.2 Mult)")["x"]
    assert v == 1 + 0.1 + 0.1 and v != 1.2
    assert (
        parse_joker_value("j_ramen", "X1.57 Mult, loses X0.01 Mult per card discarded")[
            "x"
        ]
        < 1.5701
    )
    assert parse_joker_value("j_popcorn", "+12 Mult -4 Mult per round played") == {
        "mult": 12.0
    }
    assert (
        parse_joker_value(
            "j_ancient", "Each played card with Club suit gives X1.5 Mult"
        )["suit"]
        == "C"
    )
    assert parse_joker_value("j_idol", "Each played King of Clubs gives X2 Mult") == {
        "rank": "K",
        "suit": "C",
    }
    assert parse_joker_value("j_loyalty_card", "X4 Mult every 6 hands played Active!")[
        "active"
    ]


def test_bosses():
    assert (
        score("KD KS", boss="The Flint").min == (5 + 20) * 1
    )  # base halved, then cards
    assert score("KD KS", boss="The Psychic").min == 0
    assert score("KD KS", boss="The Psychic").debuffed
    assert score("2H 4H 6H 8H TH", boss="The Psychic").min == 260
    lvl = hands({"Pair": 2})
    assert score("KD KS", boss="The Arm", hands=lvl).min == 60  # levelled down first
    played = hands()
    played["Pair"] = played["Pair"].__class__(10, 2, 1, 1, 1)
    assert score("KD KS", boss="The Eye", hands=played).min == 0
    assert score("KD KS KC", boss="The Mouth", hands=played).min == 0
    assert score("KD KS", boss="The Mouth", hands=played).min == 60


def test_observatory_and_plasma():
    cons = [Consumable(id=0, key="c_mercury", set="PLANET", label="Mercury", effect="")]
    r = score("KD KS", consumables=cons, used_vouchers=frozenset({"v_observatory"}))
    assert r.min == 30 * 3
    r = score("KD KS", deck_name="PLASMA")
    assert r.min == 16 * 16


def test_random_bounds():
    r = score("KD+LUCKY KS")
    assert r.random and not r.exact
    assert (r.min, r.max) == (60, 30 * 22)
    assert r.min < r.exp < r.max
    r = score("KD KS", jokers=[joker("j_misprint")])
    assert (r.min, r.max) == (60, 30 * 25)
    r = score("KH KS", jokers=[joker("j_bloodstone")])
    assert (r.min, r.max) == (60, 90)
    r = score("KD KS", jokers=[joker("j_space")])
    assert (r.min, r.max) == (60, 45 * 3)
    oops = [joker("j_space"), joker("j_oops")]
    assert (
        score("KD KS", jokers=oops).exp > score("KD KS", jokers=[joker("j_space")]).exp
    )


def test_hook_enumerates_discards():
    r = score("2D 2S", held="KH 5C 6C", jokers=[joker("j_baron")], boss="The Hook")
    # the king survives in 1 of 3 pairs
    assert r.min == 14 * 2 and r.max == 14 * 3
    r = score("2D 2S", held="KH 5C 6C", boss="The Hook")
    assert r.exact and r.min == 28
