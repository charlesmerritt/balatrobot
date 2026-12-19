"""Minimal keep-alive JSON-RPC client for the BalatroBot HTTP API."""

import http.client
import json
import random
import time
from typing import Any, Protocol


class BalatroError(Exception):
    """JSON-RPC error returned by the game (bad request, invalid state, ...)."""

    def __init__(self, method: str, params: dict, error: dict) -> None:
        self.method = method
        self.params = params
        self.code = error.get("code")
        self.name = (error.get("data") or {}).get("name", "")
        self.message = error.get("message", "")
        super().__init__(f"{method}({params}) -> {self.name}: {self.message}")


class GameClient(Protocol):
    """What a GameRunner needs of a client (Client, or a test fake)."""

    def call(self, method: str, params: dict | None = None) -> Any: ...

    def new_run(self, deck: str, stake: str, *, seed: str | None = None) -> dict: ...


class Client:
    """Synchronous client holding one persistent HTTP connection."""

    def __init__(self, port: int, host: str = "127.0.0.1", timeout: float = 30.0):
        self.host = host
        self.port = port
        self.timeout = timeout
        self._conn: http.client.HTTPConnection | None = None
        self._id = 0
        self._rng = random.Random()  # OS entropy

    def _connection(self) -> http.client.HTTPConnection:
        if self._conn is None:
            self._conn = http.client.HTTPConnection(
                self.host, self.port, timeout=self.timeout
            )
        return self._conn

    def close(self) -> None:
        if self._conn is not None:
            self._conn.close()
            self._conn = None

    def call(self, method: str, params: dict | None = None) -> Any:
        """Call a method; raise BalatroError on JSON-RPC errors.

        Transport failures (timeouts, resets) raise ConnectionError so the
        caller can restart the instance.
        """
        params = params or {}
        self._id += 1
        body = json.dumps(
            {"jsonrpc": "2.0", "method": method, "params": params, "id": self._id}
        )
        try:
            conn = self._connection()
            conn.request("POST", "/", body, {"Content-Type": "application/json"})
            raw = conn.getresponse().read()
        except (TimeoutError, OSError, http.client.HTTPException) as e:
            self.close()
            raise ConnectionError(f"{method} on port {self.port}: {e!r}") from e
        resp = json.loads(raw)
        if "error" in resp:
            raise BalatroError(method, params, resp["error"])
        return resp["result"]

    def new_run(
        self, deck: str, stake: str, attempts: int = 40, seed: str | None = None
    ) -> dict:
        """Return to the menu if needed and start a fresh unseeded run.

        Right after boot (or after `menu`) the main menu is still being built
        and `start` fails with an INTERNAL_ERROR, so retry briefly.
        """
        last: Exception | None = None
        for _ in range(attempts):
            try:
                if self.call("gamestate")["state"] != "MENU":
                    self.call("menu")
                    # `menu` resets G.TIMERS.TOTAL to 12 and headless mode
                    # steps a fixed dt, while the game derives an unseeded
                    # run's seed from TIMERS.TOTAL at `start` (via
                    # cursor_hover.time). A fixed wait gives only a few dozen
                    # distinct seeds; a random wait (like a human clicking at
                    # a random moment) spreads them. We never pass/read seeds.
                    time.sleep(1.0 + self._rng.uniform(0.0, 2.5))
                params = {"deck": deck, "stake": stake}
                if seed is not None:
                    params["seed"] = (
                        seed  # CSPRNG seed (seeds.py), never chosen by outcome
                    )
                return self.call("start", params)
            except BalatroError as e:
                last = e
                time.sleep(1.0)
        raise RuntimeError(f"could not start a run on port {self.port}: {last}")

    def healthy(self) -> bool:
        try:
            return self.call("health").get("status") == "ok"
        except (ConnectionError, BalatroError, ValueError):
            return False
