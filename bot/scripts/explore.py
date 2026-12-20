"""Random-action explorer: plays games with random legal-ish actions and dumps
gamestate samples per phase to data/samples/ (for writing parsers/tests)."""

import json
import random
import sys
import threading
from pathlib import Path

from balatro_rl.client import BalatroError, Client
from balatro_rl.pool import make_pool

OUT = Path(__file__).resolve().parents[1] / "data/samples"
OUT.mkdir(parents=True, exist_ok=True)
lock = threading.Lock()
counts: dict[str, int] = {}
errors: dict[str, int] = {}


def dump(tag: str, gs: dict) -> None:
    with lock:
        n = counts.get(tag, 0)
        counts[tag] = n + 1
    if n < 25:
        (OUT / f"{tag}_{threading.get_ident() % 1000}_{n}.json").write_text(
            json.dumps(gs, indent=1)
        )


def step(c: Client, gs: dict, rng: random.Random) -> dict:
    s = gs["state"]
    if s == "BLIND_SELECT":
        dump("blind_select", gs)
        if rng.random() < 0.15:
            try:
                return c.call("skip")
            except BalatroError:
                pass
        return c.call("select")
    if s == "SELECTING_HAND":
        dump("hand", gs)
        cards = gs["hand"]["cards"]
        cons = gs["consumables"]["cards"]
        if cons and rng.random() < 0.3:
            k = rng.randrange(len(cons))
            tgt = rng.sample(range(len(cards)), min(len(cards), rng.randint(1, 2)))
            try:
                return c.call("use", {"consumable": k, "cards": tgt})
            except BalatroError:
                try:
                    return c.call("use", {"consumable": k})
                except BalatroError:
                    pass
        idx = rng.sample(range(len(cards)), min(len(cards), rng.randint(1, 5)))
        if gs["round"]["discards_left"] > 0 and rng.random() < 0.4:
            return c.call("discard", {"cards": idx})
        return c.call("play", {"cards": idx})
    if s == "ROUND_EVAL":
        dump("round_eval", gs)
        return c.call("cash_out")
    if s == "SHOP":
        dump("shop", gs)
        opts = []
        for i, card in enumerate(gs["shop"]["cards"]):
            if card["cost"]["buy"] <= gs["money"]:
                opts.append(("buy", {"card": i}))
        for i, card in enumerate(gs["vouchers"]["cards"]):
            if card["cost"]["buy"] <= gs["money"]:
                opts.append(("buy", {"voucher": i}))
        for i, card in enumerate(gs["packs"]["cards"]):
            if card["cost"]["buy"] <= gs["money"]:
                opts.append(("buy", {"pack": i}))
        if gs["round"]["reroll_cost"] <= gs["money"]:
            opts.append(("reroll", {}))
        if gs["jokers"]["cards"] and rng.random() < 0.1:
            opts.append(("sell", {"joker": 0}))
        if rng.random() < 0.35 or not opts:
            return c.call("next_round")
        m, p = rng.choice(opts)
        try:
            return c.call(m, p)
        except BalatroError as e:
            with lock:
                errors[f"{m}:{e.name}:{e.message[:60]}"] = (
                    errors.get(f"{m}:{e.name}:{e.message[:60]}", 0) + 1
                )
            return c.call("next_round")
    if s == "SMODS_BOOSTER_OPENED":
        dump("pack", gs)
        pack = gs["pack"]["cards"]
        hand = gs["hand"]["cards"] if gs.get("hand") else []
        k = rng.randrange(len(pack))
        tgt = (
            rng.sample(range(len(hand)), min(len(hand), rng.randint(1, 2)))
            if hand
            else []
        )
        for params in ({"card": k}, {"card": k, "targets": tgt}, {"skip": True}):
            try:
                return c.call("pack", params)
            except BalatroError as e:
                with lock:
                    key = f"pack:{e.name}:{e.message[:70]}"
                    errors[key] = errors.get(key, 0) + 1
        return c.call("gamestate")
    return c.call("gamestate")


def worker(port: int, games: int, seed: int) -> None:
    rng = random.Random(seed)
    c = Client(port)
    for _ in range(games):
        gs = c.new_run("RED", "WHITE")
        while gs["state"] != "GAME_OVER":
            gs = step(c, gs, rng)
        dump("game_over", gs)


n, games = int(sys.argv[1]), int(sys.argv[2])
pool = make_pool(n, prefix="explore")
ts = [threading.Thread(target=i.start) for i in pool]
[t.start() for t in ts]
[t.join() for t in ts]
ws = [
    threading.Thread(target=worker, args=(i.port, games, k)) for k, i in enumerate(pool)
]
[w.start() for w in ws]
[w.join() for w in ws]
for i in pool:
    i.stop()
print("samples:", counts)
print("errors:", json.dumps(errors, indent=1))
