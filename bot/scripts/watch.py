"""Watch one visible game: the heuristic expert, or a PPO run's newest policy.

    .venv/bin/python scripts/watch.py                # the expert
    .venv/bin/python scripts/watch.py --run ppo2     # ppo2's latest weights (greedy), on ppo2's deck / stake

With --run the network decides the shop, booster packs and blind selection
exactly as in a greedy eval game, and the planner plays the hands. Every
decision is printed and appended to <out>/plays.jsonl (the dashboard's
"Watch a game" panel reads it): who decided, the network's probability for
its choice, and the expert's choice where the two disagree.

The game stays open at the result screen until its window is closed (or for
--linger seconds). There are no automatic restarts or additional games.
SIGTERM stops the bot and closes its game instance.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from balatro_rl.actions import Decision, ExpertPolicy
from balatro_rl.client import Client
from balatro_rl.expert import Expert
from balatro_rl.pool import NativeInstance, set_port_range
from balatro_rl.rl_policy import NetPolicy
from balatro_rl.runner import Aborted, GameRunner, InfraError
from balatro_rl.seeds import random_seed


def play_record(
    decision: Decision, idx: int, policy, expert: ExpertPolicy, i: int
) -> dict:
    """One line of plays.jsonl: the state at the decision and the choice made."""
    run = decision.run
    p = getattr(policy, "last_p", None)
    rec = {
        "i": i,
        "t": round(time.time(), 2),
        "ante": run.ante,
        "round": run.round_num,
        "phase": decision.phase,
        "money": run.money,
        "by": "policy" if p is not None else "expert",
        "label": decision.candidates[idx].label,
        "n": len(decision.candidates),
        "jokers": [j.label for j in run.jokers],
    }
    if p is not None:
        rec["p"] = round(p, 3)
        e = expert.choose(decision)
        if e != idx:
            rec["expert"] = decision.candidates[e].label
    blind = run.current_blind
    if blind is not None:
        rec.update(
            blind=blind.name,
            score=[run.round.chips, blind.score],
            hands_left=run.round.hands_left,
        )
    return rec


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--run",
        default="",
        help="play with runs/rl/<run>'s latest PPO weights instead of the expert",
    )
    ap.add_argument(
        "--deck", default=None, help="default: the run's deck, else CHECKERED"
    )
    ap.add_argument(
        "--stake", default=None, help="default: the run's stake, else WHITE"
    )
    ap.add_argument(
        "--delay", type=float, default=1.5, help="seconds before each decision"
    )
    ap.add_argument(
        "--linger",
        type=float,
        default=-1,
        help="close the game this many seconds after it ends "
        "(default: when its window is closed)",
    )
    ap.add_argument(
        "--out", default="", help="session directory (default runs/watch/<name>)"
    )
    ap.add_argument(
        "--instance", default="", help="game instance name (default: the session name)"
    )
    ap.add_argument(
        "--seed", default="", help="play this seed (default: a fresh random one)"
    )
    args = ap.parse_args()
    if args.delay < 0:
        ap.error("--delay must be nonnegative")

    stop = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    signal.signal(signal.SIGINT, lambda *_: stop.set())
    name = f"watch_{time.strftime('%Y%m%d_%H%M%S')}_{os.getpid()}"
    out = Path(args.out) if args.out else ROOT / "runs/watch" / name
    out.mkdir(parents=True, exist_ok=True)

    cfg, version = {}, None
    if args.run:
        run_dir = ROOT / "runs/rl" / args.run
        cfg = json.loads((run_dir / "config.json").read_text())
        latest = json.loads((run_dir / "latest.json").read_text())
        version = latest["version"]
        base = NetPolicy.from_file(
            run_dir / latest["path"], greedy=True, version=version
        )
        expert = Expert(
            plan_budget=cfg.get("budget", 0.8),
            n_build=cfg.get("n_build", 16),
            shop_cfg=cfg.get("shop_cfg") or {},
        )
        who = f"{args.run} v{version}"
    else:
        base = ExpertPolicy()
        expert = Expert(plan_budget=0.8, n_build=24)
        who = "the heuristic expert"
    deck = args.deck or cfg.get("deck") or "CHECKERED"
    stake = args.stake or cfg.get("stake") or "WHITE"
    seed = args.seed.strip().upper() or random_seed()

    os.environ["BALATROBOT_GAMESPEED"] = "2"
    os.environ["BALATROBOT_RENDER_ON_API"] = "0"
    set_port_range(24000, 24100)
    inst = NativeInstance(
        name=args.instance or name, headless=False, fast=False, quiet_dt=True
    )
    client = None
    plays = open(out / "plays.jsonl", "a", buffering=1)

    class WatchPolicy:
        def __init__(self):
            self.name = base.name
            self.expert = ExpertPolicy()
            self.i = 0

        def choose(self, decision):
            idx = base.choose(decision)
            self.i += 1
            rec = play_record(decision, idx, base, self.expert, self.i)
            plays.write(json.dumps(rec) + "\n")
            tag = f"PPO {rec['p']:.0%}" if "p" in rec else "expert"
            alt = f"  (expert: {rec['expert']})" if "expert" in rec else ""
            print(
                f"Ante {rec['ante']} | {decision.phase} | ${rec['money']} | {tag} | {rec['label']}{alt}",
                flush=True,
            )
            if stop.wait(args.delay):
                raise Aborted()
            return idx

    try:
        print(f"Starting one visible {deck}/{stake} game with {who}", flush=True)
        inst.start()
        assert inst.proc is not None  # start() launched the game
        if stop.is_set():
            return
        (out / "session.json").write_text(
            json.dumps(
                {
                    "bot_pid": os.getpid(),
                    "game_pid": inst.proc.pid,
                    "port": inst.port,
                    "deck": deck,
                    "stake": stake,
                    "policy": "ppo" if args.run else "expert",
                    "run": args.run or None,
                    "version": version,
                    "started": round(time.time(), 1),
                    "headless": False,
                    "seed": seed if args.seed else None,
                },
                indent=2,
            )
            + "\n"
        )
        print(
            f"READY bot_pid={os.getpid()} game_pid={inst.proc.pid} port={inst.port}",
            flush=True,
        )
        print(f"Session files: {out}", flush=True)
        client = Client(inst.port, timeout=60.0)
        with (out / "decisions.jsonl").open("w", buffering=1) as decisions:
            runner = GameRunner(
                client,
                expert,
                WatchPolicy(),
                log_file=decisions,
                time_limit=7200.0,
                stop=stop.is_set,
            )
            result = runner.play(deck, stake, name, seed=seed)
        (out / "result.json").write_text(
            json.dumps({**result.to_json(), "ended": round(time.time(), 1)}, indent=2)
            + "\n"
        )
        ended = time.monotonic()
        if args.linger >= 0:
            print(
                f"Game {result.reason}, ante {result.ante}. Closing in {args.linger:.0f} s.",
                flush=True,
            )
        else:
            print(
                f"Game {result.reason}, ante {result.ante}. Close the window to finish.",
                flush=True,
            )
        while inst.alive() and not stop.wait(1.0):
            if 0 <= args.linger <= time.monotonic() - ended:
                break
    except Aborted:
        print("Watch session stopped", flush=True)
    except InfraError as exc:
        print(
            f"Game connection stopped: {exc}. No restart will be attempted.", flush=True
        )
    finally:
        plays.close()
        if client is not None:
            client.close()
        inst.stop()


if __name__ == "__main__":
    main()
