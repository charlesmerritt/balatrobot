"""Hand evaluation rules, from the SMODS-patched Lua evaluator."""

import pytest
from balatro_rl.poker import HandRules, evaluate, get_straight
from helpers import cards

FF = HandRules(four_fingers=True)
SC = HandRules(shortcut=True)


@pytest.mark.parametrize(
    "hand,name,scoring",
    [
        ("KH", "High Card", [0]),
        ("2C 9D KS 4H", "High Card", [2]),
        ("KD KS", "Pair", [0, 1]),
        ("KD 3S KS", "Pair", [0, 2]),
        ("KD KS 3S 3C", "Two Pair", [0, 1, 2, 3]),
        ("KD KS KC 3C", "Three of a Kind", [0, 1, 2]),
        ("KD KS KC 3C 3D", "Full House", [0, 1, 2, 3, 4]),
        ("KD KS KC KH 3D", "Four of a Kind", [0, 1, 2, 3]),
        ("2H 4H 6H 8H TH", "Flush", [0, 1, 2, 3, 4]),
        ("2H 3D 4C 5S 6H", "Straight", [0, 1, 2, 3, 4]),
        ("AH 2D 3C 4S 5H", "Straight", [0, 1, 2, 3, 4]),  # ace low
        ("TH JD QC KS AH", "Straight", [0, 1, 2, 3, 4]),  # ace high
        ("QH KD AC 2S 3H", "High Card", [2]),  # no wrap-around
        ("9S TS JS QS KS", "Straight Flush", [0, 1, 2, 3, 4]),
        ("KD KS KC KH KD", "Five of a Kind", [0, 1, 2, 3, 4]),
        ("KH KH KH 3H 3H", "Flush House", [0, 1, 2, 3, 4]),
        ("KH KH KH KH KH", "Flush Five", [0, 1, 2, 3, 4]),
    ],
)
def test_basic_hands(hand, name, scoring):
    ev = evaluate(cards(hand))
    assert ev.name == name
    assert ev.scoring == scoring


def test_high_card_tie_breaks_by_suit_nominal():
    # 10 / J / Q / K all have nominal 10; face_nominal then suit decide
    assert evaluate(cards("TS KD JH")).scoring == [1]
    assert evaluate(cards("KD KS")).name == "Pair"
    assert evaluate(cards("KD QS")).scoring == [0]
    assert evaluate(cards("9D 9S 2H")).scoring == [0, 1]


def test_contains_flags():
    ev = evaluate(cards("KD KS KC 3C 3D"))
    assert (
        "Full House" in ev
        and "Two Pair" in ev
        and "Pair" in ev
        and "Three of a Kind" in ev
    )
    assert "Four of a Kind" not in ev and "Flush" not in ev
    ev = evaluate(cards("KD KS KC KH 3D"))
    assert "Two Pair" not in ev  # a quad is a single group
    assert "Pair" in ev and "Three of a Kind" in ev


def test_four_fingers():
    ev = evaluate(cards("2H 5H 9H KH 3S"), FF)
    assert ev.name == "Flush" and ev.scoring == [0, 1, 2, 3]
    ev = evaluate(cards("2H 3D 4C 5S KH"), FF)
    assert ev.name == "Straight" and ev.scoring == [0, 1, 2, 3]
    # 4-card straight flush, 5th card not scoring
    ev = evaluate(cards("2H 3H 4H 5H KS"), FF)
    assert ev.name == "Straight Flush" and ev.scoring == [0, 1, 2, 3]
    # without four fingers a 4-card hand cannot be a flush
    assert evaluate(cards("2H 5H 9H KH")).name == "High Card"


def test_shortcut():
    ev = evaluate(cards("3H 5D 6C 8S TH"), SC)
    assert ev.name == "Straight"
    assert evaluate(cards("3H 5D 6C 8S TH")).name == "High Card"
    # Q -> (K, A): 10 J Q A + 9 with a gap at K
    assert evaluate(cards("9H TD JC QS AH"), SC).name == "Straight"
    # can't skip over the ace edge: K A 3 4 5 is not a straight
    assert evaluate(cards("KH AD 3C 4S 5H"), SC).name == "High Card"
    # ace low can skip: A 3 4 5 6
    assert evaluate(cards("AH 3D 4C 5S 6H"), SC).name == "Straight"


def test_longest_straight_first():
    st = get_straight(cards("2H 3D 4C 5S 6H"), FF)
    assert len(st[0]) == 5


def test_smeared_and_wild():
    sm = HandRules(smeared=True)
    assert evaluate(cards("2H 5D 9H KD 3H"), sm).name == "Flush"
    assert evaluate(cards("2H 5D 9H KD 3H")).name == "High Card"
    assert evaluate(cards("2S 5C 9S KC 3S"), sm).name == "Flush"
    # wild counts for any suit, but not while debuffed
    assert evaluate(cards("2H 5H 9H KH 3S+WILD")).name == "Flush"
    assert evaluate(cards("2H 5H 9H KH 3S+WILD!")).name == "High Card"
    # a debuffed wild still counts by its own suit
    assert evaluate(cards("2H 5H 9H KH 3H+WILD!")).name == "Flush"


def test_stone_cards():
    # stone never pairs, always scores, has no suit
    ev = evaluate(cards("KH KS 7D+STONE"))
    assert ev.name == "Pair" and ev.scoring == [0, 1, 2]
    ev = evaluate(cards("7D+STONE 7D+STONE"))
    assert ev.name == "High Card" and ev.scoring == [0, 1]
    assert evaluate(cards("2H 5H 9H KH 3H+STONE")).name == "High Card"


def test_splash_and_debuff():
    ev = evaluate(cards("KH KS 3D 9C"), HandRules(splash=True))
    assert ev.name == "Pair" and ev.scoring == [0, 1, 2, 3]
    # debuffed cards still count towards the hand type
    ev = evaluate(cards("KH KS! 3D"))
    assert ev.name == "Pair" and ev.scoring == [0, 1]
