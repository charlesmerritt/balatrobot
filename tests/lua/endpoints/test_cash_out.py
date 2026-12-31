"""Tests for src/lua/endpoints/cash_out.lua"""

import httpx

from tests.lua.conftest import (
    api,
    assert_error_response,
    assert_gamestate_response,
    load_fixture,
)


class TestCashOutEndpoint:
    """Test basic cash_out endpoint functionality."""

    def test_cash_out_from_ROUND_EVAL(self, client: httpx.Client) -> None:
        """Test cashing out from ROUND_EVAL state."""
        gamestate = load_fixture(client, "cash_out", "state-ROUND_EVAL")
        assert gamestate["state"] == "ROUND_EVAL"
        response = api(client, "cash_out", {})
        assert_gamestate_response(response, state="SHOP")

    def test_cash_out_into_coupon_tag_shop(self, client: httpx.Client) -> None:
        """cash_out answers once a shop tag has applied, so prices are final.

        Seed TAGS0007 offers a Coupon Tag (initial shop cards free) on its Small
        Blind. The tag applies in a delayed animation after the shop opens;
        cash_out used to answer before it, showing the old prices, and a buy
        sent at once was then charged nothing, so buy waited forever for the
        old price to come off.
        """
        api(client, "menu", {})
        gamestate = assert_gamestate_response(
            api(client, "start", {"deck": "RED", "stake": "WHITE", "seed": "TAGS0007"})
        )
        assert gamestate["blinds"]["small"]["tag_name"] == "Coupon Tag"
        api(client, "skip", {})
        api(client, "select", {})
        api(client, "set", {"chips": 10**9})
        assert_gamestate_response(
            api(client, "play", {"cards": [0]}), state="ROUND_EVAL"
        )
        gamestate = assert_gamestate_response(api(client, "cash_out", {}), state="SHOP")
        assert [c["cost"]["buy"] for c in gamestate["shop"]["cards"]] == [0, 0]
        money = gamestate["money"]
        gamestate = assert_gamestate_response(
            api(client, "buy", {"card": 0}), state="SHOP"
        )
        assert gamestate["money"] == money
        assert gamestate["jokers"]["count"] + gamestate["consumables"]["count"] == 1


class TestCashOutEndpointStateRequirements:
    """Test cash_out endpoint state requirements."""

    def test_cash_out_from_BLIND_SELECT(self, client: httpx.Client):
        """Test that cash_out fails when not in ROUND_EVAL state."""
        gamestate = load_fixture(client, "cash_out", "state-BLIND_SELECT")
        assert gamestate["state"] == "BLIND_SELECT"
        assert_error_response(
            api(client, "cash_out", {}),
            "INVALID_STATE",
            "Method 'cash_out' requires one of these states: ROUND_EVAL",
        )
