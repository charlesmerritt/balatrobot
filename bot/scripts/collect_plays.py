"""Collect real `play` outcomes to validate the scoring engine.

A minimal greedy player: plays the best-scoring subset (by the engine's
expected score), discards the cards outside it when the best play can't
clear the blind, and shops semi-randomly (prefers jokers not seen much yet,
plus planets, tarots, packs and vouchers) so the logs cover many jokers.

For every `play` one JSONL record is written to data/plays/plays_<tag>.jsonl:
    {"pre": <gamestate before, seed/examples stripped>,
     "played": [sorted hand indices actually played],
     "post": {state, round, money, won, jokers, hands},
     "delta": post.round.chips - pre.round.chips,
     "pred": {exp, min, max, exact, hand, warnings}}

Fairness: decisions use `state.parse(mask_hidden=True)`; the unmasked
pre-state is only logged for offline validation. No set/add/load/save/seed.

Usage: uv run scripts/collect_plays.py N_INSTANCES TARGET_PLAYS [MAX_MINUTES] [DECKS]
(DECKS: comma list, default RED, e.g. RED,PLASMA,CHECKERED)
"""

from __future__ import annotations

import json
import random
import signal
import sys
import threading
import time
import traceback
from collections import Counter
from pathlib import Path

from balatro_rl.client import BalatroError, Client
from balatro_rl.pool import NativeInstance, make_pool
from balatro_rl.scoring import NO_SCORE_EFFECT, best_play
from balatro_rl.state import parse

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/plays"
SAMPLES = ROOT / "data/samples"
OUT.mkdir(parents=True, exist_ok=True)
SAMPLES.mkdir(parents=True, exist_ok=True)

lock = threading.Lock()
stats: Counter = Counter()
joker_seen: Counter = Counter()  # joker key -> plays logged with it
sample_counts: Counter = Counter()
errors: Counter = Counter()
stop_flag = threading.Event()
DECKS = ["RED"]


def strip(gs: dict) -> dict:
    gs = dict(gs)
    gs.pop("seed", None)
    hands = gs.get("hands")
    if isinstance(hands, dict):
        gs["hands"] = {
            k: {kk: vv for kk, vv in v.items() if kk != "example"}
            for k, v in hands.items()
        }
    return gs


def dump_sample(tag: str, gs: dict, limit: int = 12) -> None:
    with lock:
        n = sample_counts[tag]
        sample_counts[tag] += 1
    if n < limit:
        (SAMPLES / f"{tag}_c{n}.json").write_text(json.dumps(strip(gs), indent=1))


def post_summary(gs: dict) -> dict:
    return {
        "state": gs.get("state"),
        "round": gs.get("round"),
        "money": gs.get("money"),
        "won": gs.get("won"),
        "jokers": [
            {"key": c.get("key"), "effect": (c.get("value") or {}).get("effect")}
            for c in (gs.get("jokers") or {}).get("cards", [])
        ],
        "hands": {
            k: {"chips": v.get("chips"), "mult": v.get("mult"), "level": v.get("level")}
            for k, v in (gs.get("hands") or {}).items()
        },
    }


class Worker:
    def __init__(self, inst: NativeInstance, seed: int, out_path: Path, target: int):
        self.inst = inst
        self.rng = random.Random(seed)
        self.out = out_path
        self.target = target
        self.client = Client(inst.port, timeout=60)

    # ---------------- play phase ----------------
    def hand_phase(self, gs: dict) -> dict:
        c = self.client
        # The response of `select` (and of some other actions) can predate
        # queued events, e.g. Certificate adds a card and re-sorts the hand
        # after `select` has returned. Always decide on a fresh state.
        gs = c.call("gamestate")
        if gs.get("state") != "SELECTING_HAND":
            return gs
        run = parse(gs)
        # Certificate's extra card can arrive even after this refetch: on the
        # first hand of a round wait until the hand exceeds hand size.
        if (
            run.has_joker("j_certificate")
            and run.round.hands_played == 0
            and run.round.discards_used == 0
        ):
            for _ in range(20):
                if len(run.hand) > run.hand_limit:
                    break
                time.sleep(0.1)
                gs = c.call("gamestate")
                run = parse(gs)
        # Use held consumables now and then (tarots/planets -> deck variety).
        if run.consumables and self.rng.random() < 0.5:
            k = self.rng.randrange(len(run.consumables))
            n = len(run.hand)
            tgt = sorted(self.rng.sample(range(n), min(n, self.rng.randint(1, 3))))
            for params in (
                {"consumable": k, "cards": tgt},
                {"consumable": k},
                {"consumable": k, "cards": tgt[:1]},
            ):
                try:
                    return c.call("use", params)
                except BalatroError:
                    continue
            try:
                return c.call("sell", {"consumable": k})
            except BalatroError:
                pass
        blind = run.current_blind
        need = (blind.score if blind else 0) - run.round.chips
        idx, res = best_play(run)
        hands_left = run.round.hands_left
        if (
            res.exp < need
            and run.round.discards_left > 0
            and hands_left >= 1
            and self.rng.random() < 0.85
        ):
            keep = self.keep_set(run, idx, res)
            others = [
                i
                for i in range(len(run.hand))
                if i not in keep and not run.hand[i].forced
            ]
            others.sort(key=lambda i: run.hand[i].nominal)
            disc = others[:5]
            if disc:
                try:
                    return c.call("discard", {"cards": disc})
                except BalatroError as e:
                    self.err("discard", e)
        return self.play(gs, run, list(idx), res)

    @staticmethod
    def keep_set(run, idx, res) -> set[int]:
        """Cheap draw heuristic: chase a flush/straight, else keep sets."""
        hand = run.hand
        known = [i for i, c in enumerate(hand) if c.known and not c.is_stone]
        if res.hand_name in (
            "Straight",
            "Flush",
            "Full House",
            "Four of a Kind",
            "Straight Flush",
        ):
            return set(idx)
        by_suit: dict[str, list[int]] = {}
        for i in known:
            by_suit.setdefault(hand[i].suit, []).append(i)
        best_suit: list[int] = []  # the first longest, as max(key=len) picks
        for cards in by_suit.values():
            if len(cards) > len(best_suit):
                best_suit = cards
        if len(best_suit) >= 4 or (
            len(best_suit) == 3 and run.round.discards_left >= 2
        ):
            ordered = sorted(best_suit, key=lambda i: hand[i].nominal, reverse=True)
            return set(ordered[:5])
        ranks: dict[int, list[int]] = {}
        for i in known:
            ranks.setdefault(hand[i].rank_id, []).append(i)
        for lo in range(10, 0, -1):  # 4 distinct ranks inside a 5-wide window
            window = [r if r != 1 else 14 for r in range(lo, lo + 5)]
            have = [r for r in window if r in ranks]
            if len(have) >= 4:
                return {ranks[r][0] for r in have}
        sets = {i for r, ix in ranks.items() if len(ix) >= 2 for i in ix}
        if sets:
            return sets
        top = sorted(known, key=lambda i: -hand[i].nominal)[:2]
        return set(top)

    def play(self, gs: dict, run, idx: list[int], res) -> dict:
        forced = [i for i, cc in enumerate(run.hand) if cc.forced]
        played = sorted(set(idx) | set(forced))[: run.highlighted_limit]
        pre = strip(gs)
        post = self.client.call(
            "play", {"cards": [i for i in played if i not in forced]}
        )
        delta = (post.get("round") or {}).get("chips", 0) - (gs.get("round") or {}).get(
            "chips", 0
        )
        rec = {
            "pre": pre,
            "played": played,
            "post": post_summary(post),
            "delta": delta,
            "pred": {
                "exp": res.exp,
                "min": res.min,
                "max": res.max,
                "exact": res.exact,
                "hand": res.hand_name,
                "warnings": res.warnings,
                "idx": list(idx),
            },
        }
        with lock:
            with open(self.out, "a") as f:
                f.write(json.dumps(rec) + "\n")
            stats["plays"] += 1
            for j in run.jokers:
                joker_seen[j.key] += 1
            if stats["plays"] >= self.target:
                stop_flag.set()
        return post

    # ---------------- shop ----------------
    def shop_phase(self, gs: dict) -> dict:
        c = self.client
        dump_sample("shop", gs)
        for _ in range(12):
            run = parse(gs)
            money = run.money
            opts = []
            joker_full = len(run.jokers) >= run.joker_limit
            for it in run.shop:
                if it.cost > money:
                    continue
                if it.set == "JOKER":
                    w = 3.0 / (1 + joker_seen[it.key] / 30)
                    if it.key not in NO_SCORE_EFFECT:
                        w *= 2.0
                    if joker_full:
                        w *= 0.5
                    opts.append((w, "joker", it))
                elif it.set == "PLANET":
                    opts.append((1.5, "card", it))
                elif it.set in ("TAROT", "SPECTRAL"):
                    if len(run.consumables) < run.consumable_limit:
                        opts.append((0.6, "card", it))
                else:
                    opts.append((0.3, "card", it))
            for it in run.vouchers:
                if it.cost <= money:
                    opts.append((0.7, "voucher", it))
            for it in run.packs:
                if it.cost <= money:
                    opts.append((1.0, "pack", it))
            if money >= run.round.reroll_cost + 6:
                opts.append((0.6, "reroll", None))
            opts.append((1.2, "leave", None))
            tot = sum(w for w, _, _ in opts)
            r = self.rng.random() * tot
            for w, kind, it in opts:
                r -= w
                if r <= 0:
                    break
            try:
                if kind == "leave":
                    break
                if kind == "reroll":
                    gs = c.call("reroll")
                    continue
                assert it is not None  # every other option carries its item
                if kind == "joker":
                    if joker_full:
                        # selling a ready Invisible Joker hangs `sell` (it
                        # duplicates a joker, so the count never drops)
                        sellable = [
                            i
                            for i, j in enumerate(run.jokers)
                            if not j.eternal
                            and j.key
                            not in ("j_invisible", "j_diet_cola", "j_luchador")
                        ]
                        if not sellable:
                            continue
                        useless = [
                            i for i in sellable if run.jokers[i].key in NO_SCORE_EFFECT
                        ]
                        gs = c.call(
                            "sell", {"joker": self.rng.choice(useless or sellable)}
                        )
                    gs = c.call("buy", {"card": it.index})
                elif kind == "card":
                    gs = c.call("buy", {"card": it.index})
                    r2 = parse(gs)
                    if r2.consumables and r2.consumables[-1].set == "PLANET":
                        try:
                            gs = c.call("use", {"consumable": len(r2.consumables) - 1})
                        except BalatroError as e:
                            self.err("use_planet", e)
                elif kind == "voucher":
                    gs = c.call("buy", {"voucher": it.index})
                elif kind == "pack":
                    gs = c.call("buy", {"pack": it.index})
                    if gs.get("state") == "SMODS_BOOSTER_OPENED":
                        gs = self.pack_phase(gs)
            except BalatroError as e:
                self.err(f"shop_{kind}", e)
                gs = c.call("gamestate")
            if gs.get("state") != "SHOP":
                return gs
        return c.call("next_round")

    def pack_phase(self, gs: dict) -> dict:
        c = self.client
        dump_sample("pack", gs)
        for _ in range(6):
            if gs.get("state") != "SMODS_BOOSTER_OPENED":
                return gs
            run = parse(gs)
            pack = run.pack
            if not pack:
                return c.call("pack", {"skip": True})
            order = list(range(len(pack)))
            self.rng.shuffle(order)
            # prefer jokers we have room for
            order.sort(
                key=lambda i: (
                    0
                    if pack[i].set == "JOKER" and len(run.jokers) < run.joker_limit
                    else 1
                )
            )
            n = len(run.hand)
            tried = False
            for k in order[:3]:
                if pack[k].set == "JOKER" and len(run.jokers) >= run.joker_limit:
                    continue
                tgt = (
                    sorted(self.rng.sample(range(n), min(n, self.rng.randint(1, 2))))
                    if n
                    else []
                )
                for params in (
                    {"card": k},
                    {"card": k, "targets": tgt},
                    {"card": k, "targets": tgt[:1]},
                ):
                    try:
                        gs = c.call("pack", params)
                        tried = True
                        break
                    except BalatroError as e:
                        self.err("pack", e)
                if tried:
                    break
            if not tried:
                try:
                    gs = c.call("pack", {"skip": True})
                except BalatroError as e:
                    self.err("pack_skip", e)
                    gs = c.call("gamestate")
        return gs

    def err(self, where: str, e: Exception) -> None:
        msg = getattr(e, "message", str(e))[:70]
        with lock:
            errors[f"{where}:{getattr(e, 'name', '')}:{msg}"] += 1

    # ---------------- loop ----------------
    def step(self, gs: dict) -> dict:
        s = gs.get("state")
        c = self.client
        if s == "BLIND_SELECT":
            return c.call("select")
        if s == "SELECTING_HAND":
            return self.hand_phase(gs)
        if s == "ROUND_EVAL":
            dump_sample("round_eval", gs)
            return c.call("cash_out")
        if s == "SHOP":
            return self.shop_phase(gs)
        if s == "SMODS_BOOSTER_OPENED":
            return self.pack_phase(gs)
        time.sleep(0.2)
        return c.call("gamestate")

    def run_games(self, deadline: float) -> None:
        while not stop_flag.is_set() and time.monotonic() < deadline:
            try:
                gs = self.client.new_run(self.rng.choice(DECKS), "WHITE")
                steps = 0
                while gs.get("state") != "GAME_OVER" and not stop_flag.is_set():
                    gs = self.step(gs)
                    steps += 1
                    if steps > 3000:
                        raise RuntimeError("game too long")
                with lock:
                    stats["games"] += 1
                    stats[f"ante_{gs.get('ante_num')}"] += 1
                    if gs.get("won"):
                        stats["won"] += 1
            except (ConnectionError, RuntimeError) as e:
                self.err("infra", e)
                with lock:
                    stats["restarts"] += 1
                try:
                    self.inst.restart()
                    self.client = Client(self.inst.port, timeout=60)
                except Exception as e2:  # noqa: BLE001
                    self.err("restart", e2)
                    time.sleep(5)
            except Exception as e:  # noqa: BLE001
                self.err("crash", e)
                traceback.print_exc()
                time.sleep(1)


def main() -> None:
    # Background jobs inherit SIGINT=ignored; stop cleanly on SIGTERM instead.
    signal.signal(signal.SIGTERM, lambda *_: stop_flag.set())
    n = int(sys.argv[1])
    target = int(sys.argv[2])
    minutes = float(sys.argv[3]) if len(sys.argv) > 3 else 120
    if len(sys.argv) > 4:
        DECKS[:] = sys.argv[4].split(",")
    tag = time.strftime("%Y%m%d_%H%M%S")
    pool = make_pool(n, prefix="collect")
    ts = [threading.Thread(target=i.start) for i in pool]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    alive = [i for i in pool if i.alive()]
    print(f"started {len(alive)}/{n} instances", flush=True)
    deadline = time.monotonic() + minutes * 60
    workers = [
        Worker(
            inst, k * 7919 + int(time.time()), OUT / f"plays_{tag}_{k}.jsonl", target
        )
        for k, inst in enumerate(alive)
    ]
    ths = [
        threading.Thread(target=w.run_games, args=(deadline,), daemon=True)
        for w in workers
    ]
    for t in ths:
        t.start()
    try:
        while any(t.is_alive() for t in ths) and not stop_flag.is_set():
            stop_flag.wait(30)
            with lock:
                print(
                    time.strftime("%H:%M:%S"),
                    dict(stats),
                    f"jokers={len(joker_seen)}",
                    flush=True,
                )
    finally:
        stop_flag.set()
        for t in ths:
            t.join(timeout=90)
        for i in pool:
            i.stop()
    print("stats:", dict(stats))
    print("jokers:", dict(joker_seen.most_common()))
    print("errors:", json.dumps(dict(errors.most_common(40)), indent=1))


if __name__ == "__main__":
    main()
