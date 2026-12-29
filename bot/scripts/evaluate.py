"""Evaluate a policy on unseeded games with parallel native instances.

    uv run scripts/evaluate.py --policy expert --games 200 --instances 8 --deck RED
    uv run scripts/evaluate.py --games 600 --instances 12 --deck RED,BLUE,PLASMA  # interleaved
    uv run scripts/evaluate.py --policy net:runs/bc/bc1/policy.npz --games 100   # greedy network

With several decks, game slots are assigned round-robin (slot i -> deck
i mod n), so stopping early leaves the decks with equal counts; each deck
gets its own summary (`<name>_<deck>`).

One worker *process* per instance (the planner is CPU-bound; threads would
share the GIL). Each worker starts its own instance, plays games until the
requested number of valid games is reached, restarts its instance after an
infra failure (the game is re-played, not counted) and stops the instance on
exit. Stop early with SIGTERM (the partial results are still summarized).

Outputs:
- runs/eval/<name>.jsonl      one record per game (GameResult)
- runs/eval/<name>.summary.json
- runs/eval_log.jsonl         one summary line per evaluation
- runs/decisions/<name>/w<k>.jsonl  decision logs (with --log-decisions)
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import os
import queue
import signal
import sys
import time
import traceback
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return 0.0, 0.0
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def load_cfg(spec: str) -> dict:
    """--expert-cfg: '' -> {}, a JSON object, or the name of runs/cfg/<name>.json."""
    spec = (spec or "").strip()
    if not spec:
        return {}
    if spec.startswith("{"):
        return json.loads(spec)
    return json.loads((ROOT / "runs/cfg" / f"{spec}.json").read_text())


def make_policy(name: str):
    from balatro_rl.actions import ExpertPolicy

    if name == "expert":
        return ExpertPolicy()
    if name.startswith("net:"):
        # net:<weights.npz>[:sample] - the network decides every phase listed
        # in its meta (default: all); greedy unless ":sample"
        from balatro_rl.rl_policy import NetPolicy

        parts = name.split(":")
        return NetPolicy.from_file(
            parts[1], greedy=not (len(parts) > 2 and parts[2] == "sample")
        )
    raise SystemExit(f"unknown policy {name}")


def worker(
    k: int, args, counters, lock, results: mp.Queue, stop_ev, work: mp.Queue
) -> None:
    signal.signal(signal.SIGTERM, lambda *_: stop_ev.set())
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    from balatro_rl.client import Client
    from balatro_rl.expert import Expert
    from balatro_rl.pool import NativeInstance, inst_name, set_port_range
    from balatro_rl.runner import Aborted, GameRunner, InfraError
    from balatro_rl.seeds import random_seed

    pb = args.port_base
    set_port_range(pb + 250 * k, pb + 250 * (k + 1))

    inst = NativeInstance(
        name=inst_name("", args.name, k),
        quiet_dt=args.speed,
        idle_sleep=0.03 if args.speed else 0.0,
    )
    log_f = None
    if args.log_decisions:
        d = ROOT / "runs/decisions" / args.name
        d.mkdir(parents=True, exist_ok=True)
        log_f = open(d / f"w{k}.jsonl", "a", buffering=1 << 16)
    try:
        for attempt in range(3):
            try:
                inst.start()
                break
            except Exception as e:  # noqa: BLE001
                results.put({"type": "log", "msg": f"w{k} start failed: {e}"})
                time.sleep(3)
        else:
            return
        client = Client(inst.port, timeout=args.timeout)
        rs = (os.getpid() * 7919 + int(time.time() * 1000)) % (1 << 30)
        policy = make_policy(args.policy)
        while not stop_ev.is_set():
            if counters["infra"].value > max(20, args.games // 3):
                break
            try:
                slot, seed, deck, tries = work.get(timeout=1.0)
            except queue.Empty:
                if counters["running"].value == 0:
                    break  # nothing queued, nothing that could be re-queued
                continue
            with lock:
                counters["running"].value += 1
            # random mode: a fresh CSPRNG seed per attempt (never re-used,
            # never chosen by outcome); dev mode: the slot's fixed seed
            game_seed = (
                seed
                if seed is not None
                else (random_seed() if args.seeds == "random" else None)
            )
            gid = f"{args.name}-{slot:05d}"
            expert = Expert(
                seed=rs,
                plan_budget=args.budget,
                n_build=args.n_build,
                prior_bonus=args.prior,
                hl_weight=args.hl_weight,
                shop_cfg=args.shop_cfg,
            )
            if (
                getattr(policy, "feat_version", 0) >= 3
            ):  # every legal move a candidate (ADR 0003)
                from balatro_rl.legal import WideGenerator

                expert = WideGenerator(expert)
            rs += 1
            runner = GameRunner(
                client, expert, policy, log_file=log_f, stop=stop_ev.is_set
            )
            try:
                res = runner.play(deck, args.stake, gid, seed=game_seed)
                with lock:
                    counters["running"].value -= 1
                    counters["valid"].value += 1
                results.put({"type": "game", "rec": res.to_json()})
            except Aborted:
                with lock:
                    counters["running"].value -= 1
                break
            except Exception as e:  # noqa: BLE001 - infra (or an expert bug): re-queue the slot
                msg = (
                    str(e)[:300]
                    if isinstance(e, (InfraError, ConnectionError, RuntimeError))
                    else "crash: " + traceback.format_exc()[-1500:]
                )
                # a fixed seed that keeps failing is given up after --seed-tries games
                # (0 = never); its slot then stays without a result
                tries += 1
                if not args.seed_tries or tries < args.seed_tries:
                    work.put((slot, seed, deck, tries))
                with lock:
                    counters["running"].value -= 1
                    counters["infra"].value += 1
                if msg.startswith("crash"):
                    with open(ROOT / "runs/logs" / f"{args.name}.crash.log", "a") as cf:
                        cf.write(
                            f"=== {gid} seed={game_seed}\n{traceback.format_exc()}\n"
                        )
                results.put(
                    {
                        "type": "infra",
                        "game_id": gid,
                        "worker": k,
                        "seed": game_seed,
                        "deck": deck,
                        "msg": msg,
                    }
                )
                ok = False
                for _ in range(2):
                    try:
                        inst.restart()
                        client = Client(inst.port, timeout=args.timeout)
                        ok = True
                        break
                    except Exception as e2:  # noqa: BLE001
                        results.put(
                            {"type": "log", "msg": f"w{k} restart failed: {e2}"}
                        )
                        time.sleep(5)
                if not ok:
                    break
    finally:
        inst.stop()
        if log_f is not None:
            log_f.close()
        results.put({"type": "done", "worker": k})


def summarize(
    name: str,
    args,
    games: list[dict],
    infra: list[dict],
    t_start: float,
    deck: str | None = None,
) -> dict:
    n = len(games)
    wins = sum(1 for g in games if g["won"])
    lo, hi = wilson(wins, n)
    death = Counter(g["ante"] for g in games if not g["won"])
    antes = [g["ante"] for g in games]
    blinds = Counter(g["death"].get("blind") for g in games if not g["won"])
    return {
        "name": name,
        "policy": args.policy,
        "deck": deck or args.deck,
        "stake": args.stake,
        "games": n,
        "wins": wins,
        "win_rate": round(wins / n, 4) if n else 0.0,
        "ci95": [round(lo, 4), round(hi, 4)],
        "death_ante": {str(a): death[a] for a in sorted(death)},
        "death_blind": dict(blinds.most_common(12)),
        "mean_ante": round(sum(antes) / n, 3) if n else 0.0,
        "max_ante": max(antes) if antes else 0,
        "infra_failures": len(infra),
        "minutes": round((time.time() - t_start) / 60, 1),
        "mean_game_s": round(sum(g["seconds"] for g in games) / n, 1) if n else 0.0,
        "mean_decide_s": round(sum(g["decide_seconds"] for g in games) / n, 1)
        if n
        else 0.0,
        "budget": args.budget,
        "n_build": args.n_build,
        "prior": args.prior,
        "hl_weight": args.hl_weight,
        "note": args.note,
        "expert_cfg": args.shop_cfg,
        "speed_patch": args.speed,
        "seeds": args.seeds,
        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", default="expert")
    ap.add_argument("--games", type=int, default=200)
    ap.add_argument("--instances", type=int, default=8)
    ap.add_argument("--deck", default="RED")
    ap.add_argument("--stake", default="WHITE")
    ap.add_argument("--name", default=None)
    ap.add_argument(
        "--budget", type=float, default=0.8, help="planner seconds per decision"
    )
    ap.add_argument(
        "--n-build", type=int, default=16, help="sampled rounds per build evaluation"
    )
    ap.add_argument("--timeout", type=float, default=60.0)
    ap.add_argument(
        "--prior",
        type=float,
        default=None,
        help="planner bonus for the rollout policy's action (default 0.01; 0 = v3)",
    )
    ap.add_argument(
        "--hl-weight",
        type=float,
        default=0.003,
        help="planner value per hand left (v4: 0.001; lost the A/B)",
    )
    ap.add_argument(
        "--no-speed",
        dest="speed",
        action="store_false",
        help="disable runtime patch 3 (quiet LONG DT + idle sleep); on by default since 2026-10-25 18:20",
    )
    ap.add_argument("--log-decisions", action="store_true")
    ap.add_argument(
        "--expert-cfg",
        default="",
        help="JSON dict of shop.Valuer switches (default {} = v3/v4 expert); "
        "a bare name loads runs/cfg/<name>.json",
    )
    ap.add_argument(
        "--port-base",
        type=int,
        default=14000,
        help="first port of this run's range (250 per worker); concurrent runs need disjoint ranges, "
        "e.g. 14000 and 16000 with <= 8 workers each",
    )
    ap.add_argument("--note", default="")
    ap.add_argument(
        "--seeds",
        default="random",
        help="random (fresh CSPRNG seed per game; use for headline numbers), "
        "dev (fixed logged dev set, paired A/B only), unseeded (game's own start), "
        "file:<path> (a fixed set from `python -m balatro_rl.seeds --new <path>`)",
    )
    ap.add_argument(
        "--seed-tries",
        type=int,
        default=0,
        help="give a fixed seed up after this many infra failures and log each failure in "
        "runs/eval/<name>.infra.jsonl (0 = replay it until it finishes)",
    )
    args = ap.parse_args()
    args.shop_cfg = load_cfg(args.expert_cfg)
    if args.instances > 16:
        raise SystemExit("at most 16 instances")
    decks = [d.strip().upper() for d in args.deck.split(",") if d.strip()]
    name = (
        args.name
        or f"{args.policy}_{args.deck.lower()}_{time.strftime('%Y%m%d_%H%M%S')}"
    )
    args.name = name
    out_dir = ROOT / "runs/eval"
    out_dir.mkdir(parents=True, exist_ok=True)
    games_path = out_dir / f"{name}.jsonl"

    ctx = mp.get_context("fork")
    stop_ev = ctx.Event()
    lock = ctx.Lock()
    counters = {
        k: ctx.Value("i", 0, lock=False)
        for k in ("valid", "running", "infra", "started")
    }
    results: mp.Queue = ctx.Queue()
    work: mp.Queue = ctx.Queue()
    if args.seeds == "dev":
        from balatro_rl.seeds import dev_seeds

        for i, sd in enumerate(dev_seeds(args.games)):
            work.put((i + 1, sd, decks[i % len(decks)], 0))
    elif args.seeds.startswith("file:"):
        # a fixed set written once by `python -m balatro_rl.seeds --new <path>`, for a
        # pre-registered paired comparison on seeds no tuning has seen
        from balatro_rl.seeds import read_seeds

        for i, sd in enumerate(read_seeds(args.seeds[5:], args.games)):
            work.put((i + 1, sd, decks[i % len(decks)], 0))
    elif args.seeds in ("random", "unseeded"):
        for i in range(args.games):
            work.put((i + 1, None, decks[i % len(decks)], 0))
    else:
        raise SystemExit(f"bad --seeds {args.seeds}")
    signal.signal(signal.SIGTERM, lambda *_: stop_ev.set())
    signal.signal(signal.SIGINT, lambda *_: stop_ev.set())
    procs = [
        ctx.Process(
            target=worker,
            args=(k, args, counters, lock, results, stop_ev, work),
            daemon=False,
        )
        for k in range(args.instances)
    ]
    t_start = time.time()
    for p in procs:
        p.start()
        time.sleep(
            2.0
        )  # Lovely wipes its shared dump dir at init: staggered starts avoid the race
    print(
        f"[{name}] {args.instances} workers, {args.games} games, deck {args.deck}",
        flush=True,
    )
    games: list[dict] = []
    infra: list[dict] = []
    done = 0
    last_print = 0.0
    with open(games_path, "a") as gf:
        while done < len(procs):
            try:
                m = results.get(timeout=5)
            except queue.Empty:
                if not any(p.is_alive() for p in procs):
                    break
                continue
            if m["type"] == "game":
                rec = m["rec"]
                games.append(rec)
                gf.write(json.dumps(rec) + "\n")
                gf.flush()
            elif m["type"] == "infra":
                infra.append(m)
                if args.seed_tries:
                    with open(out_dir / f"{name}.infra.jsonl", "a") as f:
                        f.write(json.dumps({k: m[k] for k in ("seed", "worker", "msg")}) + "\n")
                print(
                    f"  infra {m['game_id']} w{m['worker']}: {m['msg'][:400]}",
                    flush=True,
                )
            elif m["type"] == "log":
                print("  " + m["msg"], flush=True)
            elif m["type"] == "done":
                done += 1
            if time.time() - last_print > 60 or (
                m["type"] == "game" and len(games) % 10 == 0
            ):
                last_print = time.time()
                n = len(games)
                w = sum(1 for g in games if g["won"])
                da = Counter(g["ante"] for g in games if not g["won"])
                print(
                    f"{time.strftime('%H:%M:%S')} games={n} wins={w} ({(w / n if n else 0):.1%}) infra={len(infra)} "
                    f"death={dict(sorted(da.items()))} mean_s={sum(g['seconds'] for g in games) / max(1, n):.0f}"
                    + (
                        ""
                        if len(decks) == 1
                        else " "
                        + " ".join(
                            f"{d}:{sum(1 for g in games if g['deck'] == d and g['won'])}/{sum(1 for g in games if g['deck'] == d)}"
                            for d in decks
                        )
                    ),
                    flush=True,
                )
    for p in procs:
        p.join(timeout=60)
        if p.is_alive():
            p.terminate()
    if len(decks) == 1:
        summ = summarize(name, args, games, infra, t_start)
        (out_dir / f"{name}.summary.json").write_text(json.dumps(summ, indent=1))
        with open(ROOT / "runs/eval_log.jsonl", "a") as f:
            f.write(json.dumps(summ) + "\n")
        print(json.dumps(summ, indent=1), flush=True)
    else:
        for d in decks:
            dn = f"{name}_{d.lower()}"
            summ = summarize(
                dn,
                args,
                [g for g in games if g["deck"] == d],
                [m for m in infra if m.get("deck") == d],
                t_start,
                deck=d,
            )
            (out_dir / f"{dn}.summary.json").write_text(json.dumps(summ, indent=1))
            with open(ROOT / "runs/eval_log.jsonl", "a") as f:
                f.write(json.dumps(summ) + "\n")
            print(json.dumps(summ), flush=True)


if __name__ == "__main__":
    main()
