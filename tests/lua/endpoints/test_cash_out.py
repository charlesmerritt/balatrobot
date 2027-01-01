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


class TestCashOutPaysThisRound:
    """Test that a cash_out sent as soon as play answers pays the round just won."""

    def test_cash_out_three_rounds(self, client: httpx.Client) -> None:
        """play used to answer before a later round's total was set, and the last one's was paid."""
        load_fixture(client, "cash_out", "state-BLIND_SELECT")
        blind_reward = {"SMALL": 3, "BIG": 4, "BOSS": 5}
        for blind in ("SMALL", "BIG", "BOSS"):
            assert_gamestate_response(api(client, "select", {}))
            before = assert_gamestate_response(
                api(client, "set", {"chips": 10000, "money": 0})
            )
            hands_left = before["round"]["hands_left"] - 1
            assert_gamestate_response(api(client, "play", {"cards": [0]}))
            after = assert_gamestate_response(api(client, "cash_out", {}))
            assert after["money"] == blind_reward[blind] + hands_left, blind
            assert_gamestate_response(api(client, "next_round", {}))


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
