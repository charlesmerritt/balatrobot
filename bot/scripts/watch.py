"""Watch the heuristic expert play one visible game.

    .venv/bin/python scripts/watch.py

The game stays open at the result screen until its window is closed. There
are no automatic restarts or additional games. SIGTERM stops the bot and
closes its game instance.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import signal
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from balatro_rl.actions import ExpertPolicy  # noqa: E402
from balatro_rl.client import Client  # noqa: E402
from balatro_rl.expert import Expert  # noqa: E402
from balatro_rl.pool import NativeInstance, set_port_range  # noqa: E402
from balatro_rl.runner import Aborted, GameRunner, InfraError  # noqa: E402
from balatro_rl.seeds import random_seed  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--deck", default="CHECKERED")
    ap.add_argument("--stake", default="WHITE")
    ap.add_argument("--delay", type=float, default=1.5, help="seconds before each decision")
    args = ap.parse_args()
    if args.delay < 0:
        ap.error("--delay must be nonnegative")

    stop = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    signal.signal(signal.SIGINT, lambda *_: stop.set())
    name = f"watch_{time.strftime('%Y%m%d_%H%M%S')}_{os.getpid()}"
    out = ROOT / "runs/watch" / name
    out.mkdir(parents=True)
    os.environ["BALATROBOT_GAMESPEED"] = "2"
    os.environ["BALATROBOT_RENDER_ON_API"] = "0"
    set_port_range(24000, 24100)
    inst = NativeInstance(name=name, headless=False, fast=False, quiet_dt=True)
    client = None

    class WatchPolicy(ExpertPolicy):
        def choose(self, decision):
            idx = super().choose(decision)
            act = decision.candidates[idx]
            run = decision.run
            print(f"Ante {run.ante} | {decision.phase} | ${run.money} | {act.label}", flush=True)
            if stop.wait(args.delay):
                raise Aborted()
            return idx

    try:
        print(f"Starting one visible {args.deck}/{args.stake} game with the heuristic expert", flush=True)
        inst.start()
        if stop.is_set():
            return
        (out / "session.json").write_text(json.dumps({
            "bot_pid": os.getpid(), "game_pid": inst.proc.pid,
            "port": inst.port, "deck": args.deck, "stake": args.stake,
            "policy": "expert", "headless": False,
        }, indent=2) + "\n")
        print(f"READY bot_pid={os.getpid()} game_pid={inst.proc.pid} port={inst.port}", flush=True)
        print(f"Session files: {out}", flush=True)
        client = Client(inst.port, timeout=60.0)
        with (out / "decisions.jsonl").open("w", buffering=1) as decisions:
            runner = GameRunner(client, Expert(plan_budget=0.8, n_build=24), WatchPolicy(),
                                log_file=decisions, time_limit=7200.0, stop=stop.is_set)
            result = runner.play(args.deck, args.stake, name, seed=random_seed())
        (out / "result.json").write_text(json.dumps(result.to_json(), indent=2) + "\n")
        print(f"Game {result.reason}, ante {result.ante}. Close the window to finish.", flush=True)
        while inst.alive() and not stop.wait(1.0):
            pass
    except Aborted:
        print("Watch session stopped", flush=True)
    except InfraError as exc:
        print(f"Game connection stopped: {exc}. No restart will be attempted.", flush=True)
    finally:
        if client is not None:
            client.close()
        inst.stop()


if __name__ == "__main__":
    main()
