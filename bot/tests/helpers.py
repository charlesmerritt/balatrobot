"""What tests share: experiments that train in a second or two, and jackdaw with faults or behind HTTP."""

from __future__ import annotations

import contextlib
import copy
import json
import random
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Any

from balatro_rl.client import Client
from balatro_rl.config import Experiment, build
from balatro_rl.engines import Backend, Jackdaw
from balatro_rl.seeds import ALPHABET
from jackdaw.bridge.backend import NOT_ALLOWED, RPCError

TINY: dict[str, Any] = {
    "name": "tiny",
    "decisions": 4 * 128,
    "model": {"template": "entity_tiny"},
    "update": {"template": "smoke"},
    "evaluation": {"every": 2, "games": 4, "envs": 4},
}


def some_seeds(n: int, rng: int = 0) -> list[str]:
    """Game seeds that are the same in every test run."""
    r = random.Random(rng)
    return ["".join(r.choices(ALPHABET, k=8)) for _ in range(n)]


def tiny(**changes: Any) -> Experiment:
    """TINY with whole sections or values replaced."""
    return build({**copy.deepcopy(TINY), **changes})


class Faulty(Jackdaw):
    """jackdaw going wrong after some requests, as a connection or a mod can."""

    def __init__(
        self,
        *,
        dies_after: int | None = None,
        dies_with: type[BaseException] = ConnectionError,
        miscounts_after: int | None = None,
        slow_after: dict[str, str] | None = None,
    ) -> None:
        super().__init__()
        self.dies_after, self.miscounts_after = dies_after, miscounts_after
        self.dies_with = dies_with
        # {request: the one that is refused three times right after it}
        self.slow_after, self.refusals = slow_after or {}, (0, "")
        self.requests = 0
        # jackdaw answers when the game has settled; with this off, its lockstep reads an answer again
        self.simulator = not slow_after

    def handle(self, method: str, params: dict[str, Any] | None) -> dict[str, Any]:
        if self.dies_after is not None and self.requests >= self.dies_after:
            raise self.dies_with("the game closed")
        left, slow = self.refusals
        if left and method == slow:
            self.refusals = (left - 1, slow)
            raise RPCError(NOT_ALLOWED, "cannot be used now")
        out = super().handle(method, params)
        if method in self.slow_after:
            self.refusals = (3, self.slow_after[method])
        self.requests += method not in ("menu", "gamestate")
        wrong = self.miscounts_after
        if wrong is not None and self.requests > wrong and "money" in out:
            return {**out, "money": out["money"] + 1}
        return out


@contextlib.contextmanager
def over_http(backend: Backend) -> Iterator[Client]:
    """A client of jackdaw behind the same HTTP and JSON-RPC as BalatroBot."""

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            ask = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            answer: dict[str, Any] = {"jsonrpc": "2.0", "id": ask["id"]}
            try:
                answer["result"] = backend.handle(ask["method"], ask["params"])
            except RPCError as e:
                error = {"code": e.code, "message": e.message, "data": e.data}
                answer["error"] = error
            body = json.dumps(answer).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: Any) -> None:
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    client = Client(server.server_port)
    try:
        yield client
    finally:
        client.close()
        server.shutdown()
        server.server_close()
