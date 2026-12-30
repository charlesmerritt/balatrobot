"""Tests for src/lua/endpoints/buy.lua"""

import httpx
import pytest

from tests.lua.conftest import (
    api,
    assert_error_response,
    assert_gamestate_response,
    load_fixture,
)


class TestBuyEndpoint:
    """Test basic buy endpoint functionality."""

    @pytest.mark.flaky(reruns=2)
    def test_buy_no_args(self, client: httpx.Client) -> None:
        """Test buy endpoint with no arguments."""
        gamestate = load_fixture(client, "buy", "state-SHOP--shop.cards[0].set-JOKER")
        assert gamestate["state"] == "SHOP"
        assert gamestate["shop"]["cards"][0]["set"] == "JOKER"
        assert_error_response(
            api(client, "buy", {}),
            "BAD_REQUEST",
            "Invalid arguments. You must provide one of: card, voucher, pack",
        )

    @pytest.mark.flaky(reruns=2)
    def test_buy_multi_args(self, client: httpx.Client) -> None:
        """Test buy endpoint with multiple arguments."""
        gamestate = load_fixture(client, "buy", "state-SHOP--shop.cards[0].set-JOKER")
        assert gamestate["state"] == "SHOP"
        assert gamestate["shop"]["cards"][0]["set"] == "JOKER"
        assert_error_response(
            api(client, "buy", {"card": 0, "voucher": 0}),
            "BAD_REQUEST",
            "Invalid arguments. Cannot provide more than one of: card, voucher, or pack",
        )

    def test_buy_no_card_in_shop_area(self, client: httpx.Client) -> None:
        """Test buy endpoint with no card in shop area."""
        gamestate = load_fixture(client, "buy", "state-SHOP--shop.count-0")
        assert gamestate["state"] == "SHOP"
        assert gamestate["shop"]["count"] == 0
        assert_error_response(
            api(client, "buy", {"card": 0}),
            "BAD_REQUEST",
            "No jokers/consumables/cards in the shop. Reroll to restock the shop",
        )

    def test_buy_invalid_card_index(self, client: httpx.Client) -> None:
        """Test buy endpoint with invalid card index."""
        gamestate = load_fixture(client, "buy", "state-SHOP--shop.cards[0].set-JOKER")
        assert gamestate["state"] == "SHOP"
        assert gamestate["shop"]["cards"][0]["set"] == "JOKER"
        assert_error_response(
            api(client, "buy", {"card": 999}),
            "BAD_REQUEST",
            "Card index out of range. Index: 999, Available cards: 2",
        )

    def test_buy_invalid_voucher_index(self, client: httpx.Client) -> None:
        """Test buy endpoint with invalid voucher index."""
        gamestate = load_fixture(
            client, "buy", "state-SHOP--voucher.cards[0].set-VOUCHER"
        )
        assert gamestate["state"] == "SHOP"
        assert gamestate["vouchers"]["cards"][0]["set"] == "VOUCHER"
        assert_error_response(
            api(client, "buy", {"voucher": 999}),
            "BAD_REQUEST",
            "Voucher index out of range. Index: 999, Available: 1",
        )

    def test_buy_invalid_pack_index(self, client: httpx.Client) -> None:
        """Test buy endpoint with invalid pack index."""
        gamestate = load_fixture(
            client,
            "buy",
            "state-SHOP--packs.cards[0].label-Buffoon+Pack--packs.cards[1].label-Standard+Pack",
        )
        assert gamestate["state"] == "SHOP"
        assert gamestate["packs"]["cards"][0]["label"] == "Buffoon Pack"
        assert_error_response(
            api(client, "buy", {"pack": 999}),
            "BAD_REQUEST",
            "Pack index out of range. Index: 999, Available: 2",
        )

    def test_buy_insufficient_funds(self, client: httpx.Client) -> None:
        """Test buy endpoint when player has insufficient funds."""
        gamestate = load_fixture(client, "buy", "state-SHOP--money-0")
        assert gamestate["state"] == "SHOP"
        assert gamestate["money"] == 0
        assert_error_response(
            api(client, "buy", {"card": 0}),
            "BAD_REQUEST",
            "Card is not affordable. Cost: 5, Available money: 0",
        )

    def test_buy_joker_slots_full(self, client: httpx.Client) -> None:
        """Test buy endpoint when player has the maximum number of consumables."""
        gamestate = load_fixture(
            client, "buy", "state-SHOP--jokers.count-5--shop.cards[0].set-JOKER"
        )
        assert gamestate["state"] == "SHOP"
        assert gamestate["jokers"]["count"] == 5
        assert gamestate["shop"]["cards"][0]["set"] == "JOKER"
        assert_error_response(
            api(client, "buy", {"card": 0}),
            "BAD_REQUEST",
            "Cannot purchase joker card, joker slots are full. Current: 5, Limit: 5",
        )

    def test_buy_consumable_slots_full(self, client: httpx.Client) -> None:
        """Test buy endpoint when player has the maximum number of consumables."""
        gamestate = load_fixture(
            client,
            "buy",
            "state-SHOP--consumables.count-2--shop.cards[1].set-PLANET",
        )
        assert gamestate["state"] == "SHOP"
        assert gamestate["consumables"]["count"] == 2
        assert gamestate["shop"]["cards"][1]["set"] == "PLANET"
        assert_error_response(
            api(client, "buy", {"card": 1}),
            "BAD_REQUEST",
            "Cannot purchase consumable card, consumable slots are full. Current: 2, Limit: 2",
        )

    def test_buy_vouchers_slot_empty(self, client: httpx.Client) -> None:
        """Test buy endpoint when player has the maximum number of vouchers."""
        gamestate = load_fixture(client, "buy", "state-SHOP--voucher.count-0")
        assert gamestate["state"] == "SHOP"
        assert gamestate["vouchers"]["count"] == 0
        assert_error_response(
            api(client, "buy", {"voucher": 0}),
            "BAD_REQUEST",
            "No vouchers to redeem. Defeat boss blind to restock",
        )

    def test_buy_packs_slot_empty(self, client: httpx.Client) -> None:
        """Test buy endpoint when player has the maximum number of vouchers."""
        gamestate = load_fixture(client, "buy", "state-SHOP--packs.count-0")
        assert gamestate["state"] == "SHOP"
        assert gamestate["packs"]["count"] == 0
        assert_error_response(
            api(client, "buy", {"pack": 0}),
            "BAD_REQUEST",
            "No packs to open",
        )

    def test_buy_joker_success(self, client: httpx.Client) -> None:
        """Test buying a joker card from shop."""
        gamestate = load_fixture(client, "buy", "state-SHOP--shop.cards[0].set-JOKER")
        assert gamestate["state"] == "SHOP"
        assert gamestate["shop"]["cards"][0]["set"] == "JOKER"
        response = api(client, "buy", {"card": 0})
        gamestate = assert_gamestate_response(response)
        assert gamestate["jokers"]["cards"][0]["set"] == "JOKER"

    def test_buy_consumable_success(self, client: httpx.Client) -> None:
        """Test buying a consumable card (Planet/Tarot/Spectral) from shop."""
        gamestate = load_fixture(client, "buy", "state-SHOP--shop.cards[1].set-PLANET")
        assert gamestate["state"] == "SHOP"
        assert gamestate["shop"]["cards"][1]["set"] == "PLANET"
        response = api(client, "buy", {"card": 1})
        gamestate = assert_gamestate_response(response)
        assert gamestate["consumables"]["cards"][0]["set"] == "PLANET"

    def test_buy_voucher_success(self, client: httpx.Client) -> None:
        """Test buying a voucher from shop."""
        gamestate = load_fixture(
            client, "buy", "state-SHOP--voucher.cards[0].set-VOUCHER"
        )
        assert gamestate["state"] == "SHOP"
        assert gamestate["vouchers"]["cards"][0]["set"] == "VOUCHER"
        response = api(client, "buy", {"voucher": 0})
        gamestate = assert_gamestate_response(response)
        assert gamestate["used_vouchers"] is not None
        assert len(gamestate["used_vouchers"]) > 0

    def test_buy_packs_success(self, client: httpx.Client) -> None:
        """Test buying a pack from shop."""
        gamestate = load_fixture(
            client,
            "buy",
            "state-SHOP--packs.cards[0].label-Buffoon+Pack--packs.cards[1].label-Standard+Pack",
        )
        assert gamestate["state"] == "SHOP"
        assert gamestate["packs"]["cards"][0]["label"] == "Buffoon Pack"
        assert gamestate["packs"]["cards"][1]["label"] == "Standard Pack"
        response = api(client, "buy", {"pack": 0})
        gamestate = assert_gamestate_response(response)
        assert gamestate["pack"] is not None
        assert len(gamestate["pack"]["cards"]) > 0

    def test_buy_pack_then_skip_after_earlier_packs(self, client: httpx.Client) -> None:
        """Skipping right after buy must not crash the game.

        Replays a seeded game from bot training that crashed here
        (card.lua: booster_obj is nil): a pack call ended a booster before its
        cards were created. buy used to return before the new pack's cards
        existed, and skip used to return before the pack its tag opens. The
        replay closes the tag's pack, which the training game never saw.
        """
        calls = [
            ("start", {"deck": "CHECKERED", "seed": "REKYEC5C", "stake": "WHITE"}),
            ("select", {}),
            ("play", {"cards": [0, 2, 3, 4, 5]}),
            ("cash_out", {}),
            ("buy", {"pack": 0}),
            ("pack", {"card": 0}),
            ("buy", {"pack": 0}),
            ("pack", {"card": 1}),
            ("next_round", {}),
            ("select", {}),
            ("play", {"cards": [0, 1, 3, 5, 7]}),
            ("cash_out", {}),
            ("buy", {"card": 0}),
            ("next_round", {}),
            ("select", {}),
            ("play", {"cards": [2, 3, 4, 5, 7]}),
            ("cash_out", {}),
            ("next_round", {}),
            ("skip", {}),  # earns a pack tag: skip answers with its pack open
            ("pack", {"skip": True}),
            ("select", {}),
            ("play", {"cards": [0, 1, 5, 6]}),
            ("play", {"cards": [0, 2, 3, 4, 5]}),
            ("cash_out", {}),
            ("buy", {"card": 0}),
        ]
        assert_gamestate_response(api(client, "menu", {}))
        for method, params in calls:
            assert_gamestate_response(api(client, method, params))
        gamestate = assert_gamestate_response(api(client, "buy", {"pack": 0}))
        assert gamestate["state"] == "SMODS_BOOSTER_OPENED"
        assert len(gamestate["pack"]["cards"]) == 3
        gamestate = assert_gamestate_response(api(client, "pack", {"skip": True}))
        assert gamestate["state"] == "SHOP"

    def test_buy_with_credit_card_joker(self, client: httpx.Client) -> None:
        """Test buying when player has Credit Card joker (can go negative)."""
        # Get to shop state with $0
        gamestate = load_fixture(client, "buy", "state-SHOP--money-0")
        assert gamestate["state"] == "SHOP"
        assert gamestate["money"] == 0

        # Add Credit Card joker (gives +$20 credit, can go to -$20)
        response = api(client, "add", {"key": "j_credit_card"})
        gamestate = assert_gamestate_response(response)
        assert any(j["key"] == "j_credit_card" for j in gamestate["jokers"]["cards"])

        # Should be able to buy a card costing <= $20 even with $0 (due to credit)
        card_cost = gamestate["shop"]["cards"][0]["cost"]["buy"]
        assert card_cost <= 20  # Credit Card gives $20 credit

        response = api(client, "buy", {"card": 0})
        gamestate = assert_gamestate_response(response)
        # Money should be negative now
        assert gamestate["money"] < 0


class TestBuyEndpointValidation:
    """Test buy endpoint parameter validation."""

    def test_invalid_card_type_string(self, client: httpx.Client) -> None:
        """Test that buy fails when card parameter is a string instead of integer."""
        gamestate = load_fixture(client, "buy", "state-SHOP--shop.cards[0].set-JOKER")
        assert gamestate["state"] == "SHOP"
        assert gamestate["shop"]["cards"][0]["set"] == "JOKER"
        assert_error_response(
            api(client, "buy", {"card": "INVALID_STRING"}),
            "BAD_REQUEST",
            "Field 'card' must be an integer",
        )

    def test_invalid_voucher_type_string(self, client: httpx.Client) -> None:
        """Test that buy fails when voucher parameter is a string instead of integer."""
        gamestate = load_fixture(client, "buy", "state-SHOP--shop.cards[0].set-JOKER")
        assert gamestate["state"] == "SHOP"
        assert gamestate["shop"]["cards"][0]["set"] == "JOKER"
        assert_error_response(
            api(client, "buy", {"voucher": "INVALID_STRING"}),
            "BAD_REQUEST",
            "Field 'voucher' must be an integer",
        )

    def test_invalid_pack_type_string(self, client: httpx.Client) -> None:
        """Test that buy fails when pack parameter is a string instead of integer."""
        gamestate = load_fixture(client, "buy", "state-SHOP--shop.cards[0].set-JOKER")
        assert gamestate["state"] == "SHOP"
        assert gamestate["shop"]["cards"][0]["set"] == "JOKER"
        assert_error_response(
            api(client, "buy", {"pack": "INVALID_STRING"}),
            "BAD_REQUEST",
            "Field 'pack' must be an integer",
        )


class TestBuyAndUse:
    """Test buying a consumable and using it at once."""

    def test_buy_and_use(self, client: httpx.Client) -> None:
        """Test that full consumable slots don't matter, and that nothing is kept."""
        before = load_fixture(client, "buy", "state-SHOP--shop.cards[1].set-PLANET")
        assert before["shop"]["cards"][1]["set"] == "PLANET"
        assert_gamestate_response(api(client, "set", {"money": 100}))
        for _ in range(2):
            before = assert_gamestate_response(api(client, "add", {"key": "c_fool"}))
        assert before["consumables"]["count"] == before["consumables"]["limit"]
        price = before["shop"]["cards"][1]["cost"]["buy"]
        after = assert_gamestate_response(api(client, "buy", {"card": 1, "use": True}))
        assert after["money"] == before["money"] - price
        assert after["shop"]["count"] == before["shop"]["count"] - 1
        assert after["consumables"]["count"] == before["consumables"]["count"]
        levels = [sum(h["level"] for h in s["hands"].values()) for s in (before, after)]
        assert levels[1] == levels[0] + 1

    def test_buy_and_use_a_joker(self, client: httpx.Client) -> None:
        """Test that only a consumable can be used."""
        gamestate = load_fixture(client, "buy", "state-SHOP--shop.cards[0].set-JOKER")
        assert gamestate["shop"]["cards"][0]["set"] == "JOKER"
        assert_gamestate_response(api(client, "set", {"money": 100}))
        assert_error_response(
            api(client, "buy", {"card": 0, "use": True}),
            "BAD_REQUEST",
            "Only a consumable can be bought with 'use'",
        )


class TestBuyNegative:
    """Test that a Negative joker needs no free slot."""

    def test_buy_negative_joker_with_full_slots(self, client: httpx.Client) -> None:
        """Seed AP6W9RDC has a Negative joker in its first shop."""
        api(client, "menu", {})
        new_run = {"deck": "RED", "stake": "WHITE", "seed": "AP6W9RDC"}
        for method, params in (
            ("start", new_run),
            ("select", {}),
            ("set", {"chips": 1000, "money": 100}),
            ("play", {"cards": [0]}),
            ("cash_out", {}),
            *[("add", {"key": "j_joker"})] * 5,
        ):
            before = assert_gamestate_response(api(client, method, params))
        assert before["shop"]["cards"][0]["modifier"]["edition"] == "NEGATIVE"
        after = assert_gamestate_response(api(client, "buy", {"card": 0}))
        assert (after["jokers"]["count"], after["jokers"]["limit"]) == (6, 6)


class TestBuyEndpointStateRequirements:
    """Test buy endpoint state requirements."""

    def test_buy_from_BLIND_SELECT(self, client: httpx.Client) -> None:
        """Test that buy fails when not in SHOP state."""
        gamestate = load_fixture(client, "buy", "state-BLIND_SELECT")
        assert gamestate["state"] == "BLIND_SELECT"
        assert_error_response(
            api(client, "buy", {"card": 0}),
            "INVALID_STATE",
            "Method 'buy' requires one of these states: SHOP",
        )
