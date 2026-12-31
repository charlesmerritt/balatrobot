"""Throughput benchmark: N native instances each playing dumb games."""

import sys
import threading
import time

from balatro_rl.client import Client
from balatro_rl.pool import make_pool


def dumb_games(port: int, seconds: float, out: list) -> None:
    c = Client(port)
    actions = 0
    games = 0
    t_end = time.monotonic() + seconds
    while time.monotonic() < t_end:
        gs = c.new_run("RED", "WHITE")
        while gs["state"] != "GAME_OVER" and time.monotonic() < t_end:
            s = gs["state"]
            if s == "BLIND_SELECT":
                gs = c.call("select")
            elif s == "SELECTING_HAND":
                gs = c.call(
                    "play", {"cards": list(range(min(5, len(gs["hand"]["cards"]))))}
                )
            elif s == "ROUND_EVAL":
                gs = c.call("cash_out")
            elif s == "SHOP":
                gs = c.call("next_round")
            else:
                gs = c.call("gamestate")
            actions += 1
        games += 1
    out.append((actions, games))


n = int(sys.argv[1])
secs = float(sys.argv[2]) if len(sys.argv) > 2 else 30
pool = make_pool(n, prefix="bench")
t = time.monotonic()
starters = [threading.Thread(target=i.start) for i in pool]
[s.start() for s in starters]
[s.join() for s in starters]
print(
    f"started {n} in {time.monotonic() - t:.1f}s; alive={sum(i.alive() for i in pool)}"
)
out: list = []
ths = [threading.Thread(target=dumb_games, args=(i.port, secs, out)) for i in pool]
t = time.monotonic()
[x.start() for x in ths]
[x.join() for x in ths]
el = time.monotonic() - t
acts = sum(a for a, _ in out)
print(
    f"n={n} actions={acts} games={sum(g for _, g in out)} -> {acts / el:.1f} actions/s total, {acts / el / n:.2f}/s per instance"
)
for i in pool:
    i.stop()
