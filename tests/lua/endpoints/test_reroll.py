"""Tests for src/lua/endpoints/reroll.lua"""

import httpx

from tests.lua.conftest import (
    api,
    assert_error_response,
    assert_gamestate_response,
    load_fixture,
)


class TestRerollEndpoint:
    """Test basic reroll endpoint functionality."""

    def test_reroll_from_shop(self, client: httpx.Client) -> None:
        """Test rerolling shop from SHOP state."""
        before = load_fixture(client, "reroll", "state-SHOP")
        assert before["state"] == "SHOP"
        response = api(client, "reroll", {})
        after = assert_gamestate_response(response, state="SHOP")
        assert before["shop"] != after["shop"]

    def test_reroll_insufficient_funds(self, client: httpx.Client) -> None:
        """Test reroll endpoint when player has insufficient funds."""
        gamestate = load_fixture(client, "reroll", "state-SHOP--money-0")
        assert gamestate["state"] == "SHOP"
        assert gamestate["money"] == 0
        assert_error_response(
            api(client, "reroll", {}),
            "NOT_ALLOWED",
            "Not enough dollars to reroll",
        )

    def test_reroll_with_credit_card_joker(self, client: httpx.Client) -> None:
        """Test rerolling when player has Credit Card joker (can go negative)."""
        # Get to shop state with $0
        gamestate = load_fixture(client, "reroll", "state-SHOP--money-0")
        assert gamestate["state"] == "SHOP"
        assert gamestate["money"] == 0

        # Add Credit Card joker (gives +$20 credit)
        response = api(client, "add", {"key": "j_credit_card"})
        gamestate = assert_gamestate_response(response)
        assert any(j["key"] == "j_credit_card" for j in gamestate["jokers"]["cards"])

        # Should be able to reroll (costs $5 by default) even with $0
        response = api(client, "reroll", {})
        gamestate = assert_gamestate_response(response)
        # Money should be negative now
        assert gamestate["money"] < 0


class TestRerollBoss:
    """Test rerolling the boss at blind select."""

    def test_reroll_boss_without_a_voucher(self, client: httpx.Client) -> None:
        """Test that the boss can't be rerolled without Director's Cut or Retcon."""
        gamestate = load_fixture(client, "reroll", "state-BLIND_SELECT")
        assert gamestate["state"] == "BLIND_SELECT"
        assert_error_response(
            api(client, "reroll", {}), "NOT_ALLOWED", "The boss can't be rerolled"
        )

    def test_reroll_boss_once(self, client: httpx.Client) -> None:
        """Test Director's Cut: $10 for another boss, once an ante.

        Seed 1YUNGXIW has Director's Cut in its first shop.
        """
        api(client, "menu", {})
        new_run = {"deck": "RED", "stake": "WHITE", "seed": "1YUNGXIW"}
        for method, params in (
            ("start", new_run),
            ("select", {}),
            ("set", {"chips": 1000, "money": 100}),
            ("play", {"cards": [0]}),
            ("cash_out", {}),
            ("buy", {"voucher": 0}),
            ("next_round", {}),
        ):
            before = assert_gamestate_response(api(client, method, params))
        assert "v_directors_cut" in before["used_vouchers"]
        after = assert_gamestate_response(api(client, "reroll", {}))
        assert after["state"] == "BLIND_SELECT"
        assert after["money"] == before["money"] - 10
        assert after["blinds"]["boss"]["name"] != before["blinds"]["boss"]["name"]
        assert_error_response(
            api(client, "reroll", {}), "NOT_ALLOWED", "The boss can't be rerolled"
        )


class TestRerollEndpointStateRequirements:
    """Test reroll endpoint state requirements."""

    def test_reroll_from_SELECTING_HAND(self, client: httpx.Client) -> None:
        """Test that reroll fails during a round."""
        load_fixture(client, "reroll", "state-BLIND_SELECT")
        assert_gamestate_response(api(client, "select", {}))
        assert_error_response(
            api(client, "reroll", {}),
            "INVALID_STATE",
            "Method 'reroll' requires one of these states: SHOP, BLIND_SELECT",
        )
