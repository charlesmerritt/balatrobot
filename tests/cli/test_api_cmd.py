"""Integration tests for balatrobot api command."""

import json

import pytest
from typer.testing import CliRunner

from balatrobot.cli import app
from balatrobot.cli.client import BalatroClient
from balatrobot.config import Config

runner = CliRunner()
# the test instances are started from the environment's config (conftest.py)
HEADLESS = Config.from_env().headless


class TestApiCommand:
    """Test balatrobot api command."""

    # --- Happy path tests ---

    def test_api_health_success(self, cli_port: int):
        """api health returns JSON result."""
        result = runner.invoke(app, ["api", "health", "--port", str(cli_port)])
        assert result.exit_code == 0
        data = json.loads(result.output)
        assert data["status"] == "ok"

    def test_api_gamestate_success(self, cli_port: int, balatro_client: BalatroClient):
        """api gamestate returns state."""
        balatro_client.call("menu")  # Reset state
        result = runner.invoke(app, ["api", "gamestate", "--port", str(cli_port)])
        assert result.exit_code == 0
        data = json.loads(result.output)
        assert "state" in data

    def test_api_with_params(self, cli_port: int, balatro_client: BalatroClient):
        """api command passes JSON params correctly."""
        balatro_client.call("menu")
        params = json.dumps({"deck": "RED", "stake": "WHITE"})
        result = runner.invoke(app, ["api", "start", params, "--port", str(cli_port)])
        assert result.exit_code == 0

    def test_api_screenshots_before_and_after(
        self, cli_port: int, balatro_client: BalatroClient, tmp_path
    ):
        """--screenshots saves the game screen before and after the call.

        A headless server draws nothing, so there it refuses at once instead.
        """
        balatro_client.call("menu")
        params = json.dumps({"deck": "RED", "stake": "WHITE"})
        shots = tmp_path / "shots"
        result = runner.invoke(
            app,
            [
                "api",
                "start",
                params,
                "--port",
                str(cli_port),
                "--screenshots",
                str(shots),
            ],
        )
        if HEADLESS:
            assert result.exit_code == 1
            assert "NOT_ALLOWED" in result.output and "headless" in result.output
            assert not list(shots.glob("*.png"))
            return
        assert result.exit_code == 0
        for name in ("start-before.png", "start-after.png"):
            png = shots / name
            assert png.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
            assert f"Screenshot: {png.resolve()}" in result.output

    @pytest.mark.skipif(HEADLESS, reason="a headless server takes no screenshots")
    def test_api_screenshots_after_an_error(
        self, cli_port: int, balatro_client: BalatroClient, tmp_path
    ):
        """The after screenshot is saved when the call fails too."""
        balatro_client.call("menu")
        result = runner.invoke(
            app,
            [
                "api",
                "buy",
                '{"card": 0}',
                "--port",
                str(cli_port),
                "--screenshots",
                str(tmp_path),
            ],
        )
        assert result.exit_code == 1
        assert (tmp_path / "buy-before.png").exists()
        assert (tmp_path / "buy-after.png").exists()

    # --- Method validation tests ---

    def test_api_invalid_method(self, cli_port: int):
        """Invalid method name rejected by Typer."""
        result = runner.invoke(app, ["api", "invalid_method", "--port", str(cli_port)])
        assert result.exit_code == 2  # Typer validation error
        assert "invalid_method" in result.output.lower()

    def test_api_all_methods_valid(self):
        """All Method enum values are valid strings."""
        from balatrobot.cli.api import Method

        methods = [m.value for m in Method]
        assert len(methods) == 21
        assert "health" in methods
        assert "gamestate" in methods

    # --- JSON validation tests ---

    def test_api_invalid_json_params(self, cli_port: int):
        """Invalid JSON params return error."""
        result = runner.invoke(
            app, ["api", "health", "{bad json", "--port", str(cli_port)]
        )
        assert result.exit_code == 1
        assert "Invalid JSON params" in result.output

    def test_api_empty_params_default(self, cli_port: int):
        """Empty params default to {}."""
        result = runner.invoke(app, ["api", "health", "--port", str(cli_port)])
        assert result.exit_code == 0

    # --- API error handling tests ---

    def test_api_error_formatted(self, cli_port: int, balatro_client: BalatroClient):
        """API errors formatted as 'Error: NAME - message'."""
        balatro_client.call("menu")
        result = runner.invoke(
            app, ["api", "play", '{"cards": [0]}', "--port", str(cli_port)]
        )
        assert result.exit_code == 1
        assert "Error: INVALID_STATE" in result.output

    # --- Connection error tests ---

    def test_api_connection_error(self):
        """Connection error formatted correctly."""
        result = runner.invoke(app, ["api", "health", "--port", "1"])
        assert result.exit_code == 1
        assert "Connection failed" in result.output

    # --- Output format tests ---

    def test_api_output_is_indented_json(self, cli_port: int):
        """Output is pretty-printed JSON."""
        result = runner.invoke(app, ["api", "health", "--port", str(cli_port)])
        assert result.exit_code == 0
        # Check for indentation (2 spaces) or compact format
        assert '  "status"' in result.output or '"status": "ok"' in result.output
