"""Tests for src/lua/endpoints/skip.lua"""

import httpx

from tests.lua.conftest import (
    api,
    assert_error_response,
    assert_gamestate_response,
    load_fixture,
)


class TestSkipEndpoint:
    """Test basic skip endpoint functionality."""

    def test_skip_small_blind(self, client: httpx.Client) -> None:
        """Test skipping Small blind in BLIND_SELECT state."""
        gamestate = load_fixture(
            client, "skip", "state-BLIND_SELECT--blinds.small.status-SELECT"
        )
        assert gamestate["state"] == "BLIND_SELECT"
        assert gamestate["blinds"]["small"]["status"] == "SELECT"
        response = api(client, "skip", {})
        gamestate = assert_gamestate_response(response, state="BLIND_SELECT")
        assert gamestate["blinds"]["small"]["status"] == "SKIPPED"
        assert gamestate["blinds"]["big"]["status"] == "SELECT"

    def test_skip_big_blind(self, client: httpx.Client) -> None:
        """Test skipping Big blind in BLIND_SELECT state."""
        gamestate = load_fixture(
            client, "skip", "state-BLIND_SELECT--blinds.big.status-SELECT"
        )
        assert gamestate["state"] == "BLIND_SELECT"
        assert gamestate["blinds"]["big"]["status"] == "SELECT"
        response = api(client, "skip", {})
        gamestate = assert_gamestate_response(response, state="BLIND_SELECT")
        assert gamestate["blinds"]["big"]["status"] == "SKIPPED"
        assert gamestate["blinds"]["boss"]["status"] == "SELECT"

    def test_skip_into_pack_tag(self, client: httpx.Client) -> None:
        """Skipping for a pack tag answers with the free pack open and ready.

        Seed TAGS0014 offers a Charm Tag (free Mega Arcana Pack) on its Small
        Blind. skip used to answer in BLIND_SELECT before the tag fired; the
        pack then opened under the next call, and a pack call made before its
        cards existed crashed the game. Closing the pack must return to blind
        select, not wait for the shop.
        """
        api(client, "menu", {})
        gamestate = assert_gamestate_response(
            api(
                client,
                "start",
                {"deck": "CHECKERED", "stake": "WHITE", "seed": "TAGS0014"},
            )
        )
        assert gamestate["blinds"]["small"]["tag_name"] == "Charm Tag"
        gamestate = assert_gamestate_response(
            api(client, "skip", {}), state="SMODS_BOOSTER_OPENED"
        )
        assert len(gamestate["pack"]["cards"]) == 5
        assert len(gamestate["hand"]["cards"]) == 8
        gamestate = assert_gamestate_response(
            api(client, "pack", {"skip": True}), state="BLIND_SELECT"
        )
        assert gamestate["blinds"]["big"]["status"] == "SELECT"
        assert (
            len(gamestate["hand"]["cards"]) == 0
        )  # the pack's hand is back in the deck
        assert_gamestate_response(api(client, "select", {}), state="SELECTING_HAND")

    def test_skip_into_pack_tag_then_pick(self, client: httpx.Client) -> None:
        """Picking both choices from a tag's Mega pack returns to blind select."""
        api(client, "menu", {})
        api(
            client, "start", {"deck": "CHECKERED", "stake": "WHITE", "seed": "TAGS0014"}
        )
        gamestate = assert_gamestate_response(
            api(client, "skip", {}), state="SMODS_BOOSTER_OPENED"
        )
        for _ in range(2):  # a Mega pack: pick two
            for i in range(len(gamestate["pack"]["cards"])):
                response = api(client, "pack", {"card": i})
                if "result" in response:
                    gamestate = response["result"]
                    break
                # refused: needs target cards (BAD_REQUEST) or can't be used now (NOT_ALLOWED)
                assert response["error"]["data"]["name"] in (
                    "BAD_REQUEST",
                    "NOT_ALLOWED",
                )
            else:
                gamestate = assert_gamestate_response(
                    api(client, "pack", {"skip": True})
                )
            if gamestate["state"] != "SMODS_BOOSTER_OPENED":
                break
        assert gamestate["state"] == "BLIND_SELECT"
        # the pack's hand is back in the deck: a select sent while it was still
        # in the hand drew onto a full hand and crashed the game (game.lua:3418)
        assert len(gamestate["hand"]["cards"]) == 0
        assert_gamestate_response(api(client, "select", {}), state="SELECTING_HAND")

    def test_skip_big_boss(self, client: httpx.Client) -> None:
        """Test skipping Boss in BLIND_SELECT state."""
        gamestate = load_fixture(
            client, "skip", "state-BLIND_SELECT--blinds.boss.status-SELECT"
        )
        assert gamestate["state"] == "BLIND_SELECT"
        assert gamestate["blinds"]["boss"]["status"] == "SELECT"
        assert_error_response(
            api(client, "skip", {}),
            "NOT_ALLOWED",
            "Cannot skip Boss blind",
        )


class TestSkipEndpointStateRequirements:
    """Test skip endpoint state requirements."""

    def test_skip_from_MENU(self, client: httpx.Client):
        """Test that skip fails when not in BLIND_SELECT state."""
        response = api(client, "menu", {})
        assert_gamestate_response(response, state="MENU")
        assert_error_response(
            api(client, "skip", {}),
            "INVALID_STATE",
            "Method 'skip' requires one of these states: BLIND_SELECT",
        )
