"""Watch a trained policy play one game, in a visible Balatro window or move by move in jackdaw.

    uv run scripts/watch.py --run checkered            # its newest checkpoint, on its deck and stake
    uv run scripts/watch.py --run checkered --seed 7K2M9QAB
    uv run scripts/watch.py --run checkered --engine jackdaw        # no game needed: only the moves

Every decision is printed and appended to <out>/plays.jsonl, which the dashboard's "Watch a game" panel
reads. The game stays open at the result screen until its window is closed (or for --linger seconds).
There are no automatic restarts or further games. SIGTERM stops the bot and closes its game.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import threading
import time
from pathlib import Path

from balatro_rl import checkpoint
from balatro_rl.client import Client
from balatro_rl.engines import Backend, Balatro, Jackdaw
from balatro_rl.player import Decision, Player
from balatro_rl.pool import NativeInstance, set_port_range
from balatro_rl.seeds import parse_seeds, random_seed
from balatro_rl.templates import Deck, Engine, Stake

ROOT = Path(__file__).resolve().parents[1]


def play_record(d: Decision, i: int) -> dict:
    """One line of plays.jsonl: the state at the decision, and the choice."""
    v = d.view
    rec = {
        "i": i,
        "t": round(time.time(), 2),
        "ante": v.get("ante_num"),
        "round": v.get("round_num"),
        "phase": v.get("state"),
        "money": v.get("money"),
        "by": "strategy" if d.is_strategy else "tactics",
        "label": d.label,
        "n": d.choices,
        "p": round(d.probability, 3),
        "jokers": [c.get("label") for c in (v.get("jokers") or {}).get("cards") or []],
    }
    blinds = v.get("blinds") or {}
    now = [
        b
        for b in blinds.values()
        if isinstance(b, dict) and b.get("status") == "CURRENT"
    ]
    if now and not d.is_strategy:
        r = v.get("round") or {}
        rec |= {
            "blind": now[0].get("name"),
            "score": [r.get("chips", 0), now[0].get("score")],
            "hands_left": r.get("hands_left"),
        }
    return rec


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--run", required=True, help="a run in runs/rl/")
    ap.add_argument("--engine", type=Engine, choices=Engine, default=Engine.BALATRO)
    ap.add_argument("--runs", type=Path, default=ROOT / "runs")
    ap.add_argument("--checkpoint", default="ckpt.pt", help="which of its files")
    ap.add_argument("--deck", help="default: the run's own")
    ap.add_argument("--stake", help="default: the run's own")
    ap.add_argument("--delay", type=float, default=1.5, help="seconds before each move")
    ap.add_argument(
        "--linger",
        type=float,
        default=-1,
        help="close the game this many seconds after it ends (default: with its window)",
    )
    ap.add_argument("--out", default="", help="default: runs/watch/<name>")
    ap.add_argument("--instance", default="", help="default: the session's name")
    ap.add_argument("--seed", default="", help="default: a fresh random one")
    args = ap.parse_args()
    if args.delay < 0:
        ap.error("--delay must be 0 or more")

    stop = threading.Event()
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda *_: stop.set())
    name = f"watch_{time.strftime('%Y%m%d_%H%M%S')}_{os.getpid()}"
    out = Path(args.out) if args.out else args.runs / "watch" / name
    out.mkdir(parents=True, exist_ok=True)

    ck = checkpoint.load(args.runs / "rl" / args.run / args.checkpoint)
    setup = ck.experiment.stages[-1].setup
    deck = Deck(args.deck.upper()) if args.deck else setup.decks[0]
    stake = Stake(args.stake.upper()) if args.stake else setup.stakes[0]
    seed = parse_seeds([args.seed])[0] if args.seed else random_seed()

    os.environ["BALATROBOT_GAMESPEED"] = "2"
    os.environ["BALATROBOT_RENDER_ON_API"] = "0"
    set_port_range(24000, 24100)
    inst = client = None
    count = 0

    def show(d: Decision) -> None:
        nonlocal count
        count += 1
        rec = play_record(d, count)
        with open(out / "plays.jsonl", "a") as f:
            f.write(json.dumps(rec) + "\n")
        print(
            f"Ante {rec['ante']} | {rec['phase']} | ${rec['money']} | "
            f"{rec['p']:.0%} of {rec['n']} | {rec['label']}",
            flush=True,
        )
        stop.wait(args.delay)

    try:
        print(f"One {deck}/{stake} game in {args.engine} with {args.run} v{ck.version}")
        backend: Backend = Jackdaw()
        if args.engine is Engine.BALATRO:
            inst = NativeInstance(
                name=args.instance or name, headless=False, fast=False, quiet_dt=True
            )
            inst.start()
            if stop.is_set():
                return
            client = Client(inst.port, timeout=60.0)
            backend = Balatro(client)
        session = {
            "bot_pid": os.getpid(),
            "engine": args.engine.value,
            "game_pid": inst.proc.pid if inst and inst.proc else None,
            "port": inst.port if inst else None,
            "deck": deck.value,
            "stake": stake.value,
            "policy": "ppo",
            "run": args.run,
            "version": ck.version,
            "started": round(time.time(), 1),
            "headless": inst is None,
            "seed": seed if args.seed else None,
        }
        (out / "session.json").write_text(json.dumps(session, indent=2) + "\n")
        print(f"Session files: {out}", flush=True)
        player = Player(
            ck.policy,
            ck.experiment.rules,
            backend,
            bundles=out,
            on_decision=show,
        )
        started = time.monotonic()
        game = player.play(deck, stake, seed, stop=stop.is_set)
        if stop.is_set():
            return
        ended = time.monotonic()
        result = game.to_json() | {
            "reason": game.outcome,
            "seconds": round(ended - started, 1),
            "ended": round(time.time(), 1),
        }
        (out / "result.json").write_text(json.dumps(result, indent=2) + "\n")
        print(
            f"Game {game.outcome}, ante {game.record.ante}. {game.detail}", flush=True
        )
        while inst is not None and inst.alive() and not stop.wait(1.0):
            if 0 <= args.linger <= time.monotonic() - ended:
                break
    finally:
        if client is not None:
            client.close()
        if inst is not None:
            inst.stop()


if __name__ == "__main__":
    main()
