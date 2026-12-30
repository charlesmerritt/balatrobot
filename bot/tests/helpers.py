"""What tests share: experiments that train in a second or two, and jackdaw with faults or behind HTTP."""

from __future__ import annotations

import contextlib
import copy
import json
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Any

from balatro_rl.client import Client
from balatro_rl.config import Experiment, build
from balatro_rl.engines import Backend, Jackdaw
from balatro_rl.templates import Engine
from jackdaw.bridge.backend import RPCError

TINY: dict[str, Any] = {
    "name": "tiny",
    "decisions": 4 * 128,
    "model": {"template": "entity_tiny"},
    "update": {"template": "smoke"},
    "evaluation": {"every": 2, "games": 4, "envs": 4},
}


def tiny(**changes: Any) -> Experiment:
    """TINY with whole sections or values replaced."""
    return build({**copy.deepcopy(TINY), **changes})


class Faulty(Jackdaw):
    """jackdaw going wrong after some requests, the way a run in Balatro can. Its records say Balatro."""

    engine = Engine.BALATRO

    def __init__(
        self, *, dies_after: int | None = None, miscounts_after: int | None = None
    ) -> None:
        super().__init__()
        self.dies_after, self.miscounts_after = dies_after, miscounts_after
        self.requests = 0

    def handle(self, method: str, params: dict[str, Any] | None) -> dict[str, Any]:
        if self.dies_after is not None and self.requests >= self.dies_after:
            raise ConnectionError("the game closed")
        out = super().handle(method, params)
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
