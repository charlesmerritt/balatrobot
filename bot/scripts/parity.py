"""Where BalatroBot, jackdaw and Balatro differ, as a ranked list of things to improve.

    uv run scripts/parity.py report                 # no game needed: API contract and missing moves
    uv run scripts/parity.py lockstep               # Balatro and jackdaw, compared step by step
    uv run scripts/parity.py lockstep --games 0     # only the scripted cases, a few minutes
    uv run scripts/parity.py lockstep --engine jackdaw  # the same session without the game: a dry run
    uv run scripts/parity.py replay <file>          # reproduce a new difference without the game
    uv run scripts/parity.py snapshot <endpoints>   # save another version's API to compare with

`lockstep` starts headless game instances. It first plays a short scripted case for every request this
repository added to BalatroBot or fixed in it, then whole games. Every request goes to both engines and the
answers are compared field by field; a new difference stops that game and leaves a file for `replay`.
Results go to runs/parity/. Run it before trusting a long training run, and after every change to the mod.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from balatro_rl.templates import Engine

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

    here, upstream = contract.read_api(), contract.upstream_api()
    differences = contract.compare(here, contract.jackdaw_api())
    print("Requests a trained bot relies on:", "all there" if not differences else "")
    for d in differences:
        print(f"  {d}")
    print("Endpoints rewritten since 1.5.2 (checked by lockstep only):")
    print(f"  {', '.join(contract.rewritten(here, upstream)) or 'none'}")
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
        "rewritten": contract.rewritten(here, upstream),
        "undocumented": contract.undocumented(here),
        "coverage": cov.to_json(),
    }
    path.write_text(json.dumps(result, indent=1) + "\n")
    print(f"\n{path}")
    if differences:
        raise SystemExit(1)


def lockstep(args: argparse.Namespace) -> None:
    from balatro_rl.client import Client
    from balatro_rl.engines import Backend, Balatro, Jackdaw
    from balatro_rl.parity.cases import CaseResult
    from balatro_rl.parity.lockstep import run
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
    instances = []
    if args.engine is Engine.BALATRO:
        set_port_range(args.port_base, args.port_base + 250 * args.instances)
        instances = [
            NativeInstance(
                name=inst_name("p", stamp, k), quiet_dt=True, idle_sleep=0.03
            )
            for k in range(args.instances)
        ]

    def show(result) -> None:
        with open(out / "games.jsonl", "a") as f:
            f.write(json.dumps(result.to_json()) + "\n")
        if isinstance(result, CaseResult):
            print(f"{result.outcome:>10}  {result.case.name}", flush=True)
        else:
            print(result.line(), flush=True)

    backends: list[Backend] = [Jackdaw() for _ in range(args.instances)]

    def restart(k: int) -> None:
        if not instances:
            return
        instances[k].restart()  # on another port
        old = backends[k]
        assert isinstance(old, Balatro)
        old.client.close()
        old.connect(Client(instances[k].port, timeout=60.0))

    try:
        for inst in instances:
            inst.start()
        if instances:
            backends = [Balatro(Client(i.port, timeout=60.0)) for i in instances]
        report = run(backends, jobs, out, on_result=show, restart=restart)
    finally:
        for inst in instances:
            inst.stop()
    print("\n".join(["", *report.summary.lines()]))
    print("\nRequests both engines agreed on:")
    for (kind, phase), n in sorted(report.agreed.items()):
        print(f"  {n:6,}  {kind:<24} {phase}")
    early = report.early()
    print(f"\nAnswers that came before the game had settled: {early.total()}")
    for method, n in early.most_common():
        print(f"  {n:6,}  {method}")
    new = report.new_differences()
    print(f"\nNew differences: {len(new)}")
    for f in new:
        print(f"  {f['games']} times: {f['what']}\n    {f['bundle']}")
    print(f"\nRequests never answered: {len(report.unanswered)}")
    for f in report.unanswered:
        print(f"  {f['in']}: {f['what'][:300]}\n    {f['bundle']}")
    if report.unplayed:
        print(f"\nCases and games that say nothing: {len(report.unplayed)}")
        for line in report.unplayed:
            print(f"  {line[:300]}")
    (out / "summary.json").write_text(
        json.dumps({"engine": args.engine, **report.to_json()}, indent=1) + "\n"
    )
    print(out)
    if not report.clean:
        raise SystemExit(1)


def replay(args: argparse.Namespace) -> None:
    from balatro_rl.engines import KNOWN_DIFFERENCES
    from jackdaw.bridge.live import replay_bundle

    report = replay_bundle(args.bundle, KNOWN_DIFFERENCES)
    print("\n".join(report.lines()))
    raise SystemExit(report.exit_code())


def snapshot(args: argparse.Namespace) -> None:
    from balatro_rl.parity import contract

    print(json.dumps(contract.read_api(args.endpoints), indent=1))


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest="command", required=True)
    for name, run, games in (("report", report, 200), ("lockstep", lockstep, 50)):
        p = sub.add_parser(name)
        p.set_defaults(run=run)
        p.add_argument("--games", type=int, default=games)
        p.add_argument("--decks", default="all", help="all, or RED,CHECKERED,...")
        p.add_argument("--stakes", default="WHITE", help="all, or WHITE,GOLD,...")
        if name == "lockstep":
            p.add_argument("--instances", type=int, default=2)
            p.add_argument("--port-base", type=int, default=18000)
            p.add_argument(
                "--engine", type=Engine, choices=Engine, default=Engine.BALATRO
            )
    p = sub.add_parser("replay")
    p.set_defaults(run=replay)
    p.add_argument("bundle", type=Path)
    p = sub.add_parser("snapshot")
    p.set_defaults(run=snapshot)
    p.add_argument("endpoints", type=Path)
    args = ap.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
