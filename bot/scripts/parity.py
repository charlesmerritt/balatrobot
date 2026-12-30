"""Where balatrobot, the simulator and the real game differ, as a ranked list of things to improve.

    uv run scripts/parity.py report                    # no game needed: API contract and missing moves
    uv run scripts/parity.py lockstep --games 50       # the real game and the simulator, step by step
    uv run scripts/parity.py snapshot <endpoints dir>  # save another version's API to compare with

`lockstep` starts headless game instances. Every request goes to both engines and the answers are compared
field by field; a new difference stops that game and leaves a file that `jackdaw lockstep replay <file>`
reproduces without the game. Results go to runs/parity/.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs/parity"


def setups(decks: str, stakes: str) -> list:
    from balatro_rl.templates import Deck, Stake

    ds = list(Deck) if decks == "all" else [Deck(d) for d in decks.upper().split(",")]
    ss = (
        list(Stake)
        if stakes == "all"
        else [Stake(s) for s in stakes.upper().split(",")]
    )
    return [(d, s) for d in ds for s in ss]


def report(args: argparse.Namespace) -> None:
    from balatro_rl.parity import contract
    from balatro_rl.parity.coverage import probe

    here, sim = contract.read_api(), contract.simulator_api()
    differences = contract.compare(here, sim)
    print("Requests a trained bot relies on:", "all there" if not differences else "")
    for d in differences:
        print(f"  {d}")
    print("Endpoints rewritten since 1.5.2 (checked by lockstep only):")
    print(f"  {', '.join(contract.rewritten(here, sim)) or 'none'}")
    print("Endpoints that rpc.discover doesn't describe:")
    print(f"  {', '.join(contract.undocumented(here)) or 'none'}")

    cov = probe(setups(args.decks, args.stakes), args.games)
    print(
        f"\nMoves the game allows and the API can't make, over {cov.decisions:,} decisions of "
        f"{cov.games} semi-random runs (deepest ante {max(cov.antes, default=0)}):"
    )
    for gap, k, share in cov.ranked():
        print(f"  {share:6.2%}  {gap.move:<24} {gap.phase:<15} {gap.reason}")
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"report_{time.strftime('%Y%m%d_%H%M%S')}.json"
    result = {
        "contract": [str(d) for d in differences],
        "rewritten": contract.rewritten(here, sim),
        "undocumented": contract.undocumented(here),
        "coverage": cov.to_json(),
    }
    path.write_text(json.dumps(result, indent=1) + "\n")
    print(f"\n{path}")
    if differences:
        raise SystemExit(1)


def lockstep(args: argparse.Namespace) -> None:
    from balatro_rl.client import Client
    from balatro_rl.live import RealGame
    from balatro_rl.parity import lockstep as run_parity
    from balatro_rl.pool import NativeInstance, inst_name, set_port_range
    from balatro_rl.seeds import random_seed
    from jackdaw.bridge.lockstep import Job

    stamp = time.strftime("%Y%m%d_%H%M%S")
    out = OUT / f"lockstep_{stamp}"
    out.mkdir(parents=True)
    combos = setups(args.decks, args.stakes)
    jobs = [
        Job(random_seed(), *(x.value for x in combos[i % len(combos)]))
        for i in range(args.games)
    ]
    set_port_range(args.port_base, args.port_base + 250 * args.instances)
    instances = [
        NativeInstance(name=inst_name("p", stamp, k), quiet_dt=True, idle_sleep=0.03)
        for k in range(args.instances)
    ]

    def show(result) -> None:
        with open(out / "games.jsonl", "a") as f:
            f.write(json.dumps(result.to_json()) + "\n")
        print(result.line(), flush=True)

    try:
        for inst in instances:
            inst.start()
        backends = [RealGame(Client(i.port, timeout=60.0)) for i in instances]
        summary = run_parity.run(backends, jobs, out, on_result=show)
    finally:
        for inst in instances:
            inst.stop()
    print("\n".join(["", *summary.lines()]))
    new = run_parity.findings(summary)
    print(f"\nNew differences: {len(new)}")
    for f in new:
        print(f"  {f['games']} games: {f['what']}\n    {f['bundle']}")
    totals = {**summary.totals(), "new": new}
    (out / "summary.json").write_text(json.dumps(totals, indent=1) + "\n")
    print(out)
    played = sum(r.outcome != "error" for r in summary.results)
    if played < len(jobs):
        print(f"only {played} of {len(jobs)} games were played")
    if new or played < len(jobs):
        raise SystemExit(1)


def snapshot(args: argparse.Namespace) -> None:
    from balatro_rl.parity import contract

    print(json.dumps(contract.read_api(args.endpoints), indent=1))


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest="command", required=True)
    for name, run, games in (("report", report, 200), ("lockstep", lockstep, 20)):
        p = sub.add_parser(name)
        p.set_defaults(run=run)
        p.add_argument("--games", type=int, default=games)
        p.add_argument("--decks", default="all", help="all, or RED,CHECKERED,...")
        p.add_argument("--stakes", default="WHITE", help="all, or WHITE,GOLD,...")
        if name == "lockstep":
            p.add_argument("--instances", type=int, default=2)
            p.add_argument("--port-base", type=int, default=18000)
    p = sub.add_parser("snapshot")
    p.set_defaults(run=snapshot)
    p.add_argument("endpoints", type=Path)
    args = ap.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
