"""Answer one question about training by training the same experiment in a few ways.

    uv run scripts/study.py --list
    uv run scripts/study.py rewards configs/checkered.toml --decisions 20_000_000
    uv run scripts/study.py previews configs/checkered.toml --hours 2
    uv run scripts/study.py rewards configs/checkered.toml --decisions 20_000_000 --check   # only the plan

Every arm is trained from the same training seeds, on the same number of decisions or for the same time, and
then plays the same fresh seeds in jackdaw. Runs appear in the dashboard as <name>-<arm>-s<seed>, and the
table is runs/studies/<name>/report.md. Ctrl-C saves and stops; the same command goes on from there.

A study is for choosing between templates. The winner's win rate still has to be measured in Balatro.
"""

from __future__ import annotations

import argparse
import signal
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    from balatro_rl.studies import STUDIES, Budget, Study

    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("study", nargs="?", type=Study, choices=Study)
    ap.add_argument("config", nargs="?", type=Path)
    ap.add_argument("--list", action="store_true", help="show the studies and stop")
    amount = ap.add_mutually_exclusive_group()
    amount.add_argument("--decisions", type=int, help="of training, for every run")
    amount.add_argument("--hours", type=float, help="of training, for every run")
    ap.add_argument("--training-seeds", type=int, default=3, help="runs of each arm")
    ap.add_argument("--games", type=int, default=2000, help="that each run plays")
    ap.add_argument("--set", action="append", default=[], metavar="SECTION.KEY=VALUE")
    ap.add_argument("--name", help="default: the study's")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--runs", type=Path, default=ROOT / "runs")
    ap.add_argument("--check", action="store_true", help="show the plan and stop")
    args = ap.parse_args()
    if args.list:
        for study, spec in STUDIES.items():
            print(f"{study}: {spec.question} (the same {spec.budget} for every arm)")
            for arm in spec.arms:
                print(f"    {arm.name:<18} {' '.join(arm.changes)}")
        return
    if args.study is None or args.config is None:
        ap.error("give a study and a config, or --list")
    if args.decisions is None and args.hours is None:
        ap.error("give --decisions or --hours")
    if min(args.decisions or args.hours or 0, args.games, args.training_seeds) <= 0:
        ap.error("the budget, --games and --training-seeds must be above 0")

    from balatro_rl.studies import experiments, read_config, report, run
    from balatro_rl.templates import ConfigError

    spec = STUDIES[args.study]
    budget = Budget.DECISIONS if args.hours is None else Budget.HOURS
    size = args.decisions if args.hours is None else args.hours
    name = args.name or args.study.value
    if budget is not spec.budget:
        print(f"note: this study is meant to give every arm the same {spec.budget}")
    try:
        raw = read_config(args.config, args.set)
        if args.check:
            exps = experiments(args.study, raw, name, budget, size, 0)
            for arm in spec.arms:
                print(f"{exps[arm.name].name}: {' '.join(arm.changes)}")
            n = len(spec.arms) * args.training_seeds
            print(f"{n} runs of {size:,} {budget} each")
            return
        stop = threading.Event()
        for sig in (signal.SIGTERM, signal.SIGINT):
            signal.signal(sig, lambda *_: stop.set())
        results = run(
            args.study,
            raw,
            args.runs,
            name,
            amount=size,
            budget=budget,
            training_seeds=args.training_seeds,
            games=args.games,
            stop=stop.is_set,
            echo=lambda line: print(line, flush=True),
            device=args.device,
            threads=args.threads,
        )
    except ConfigError as e:
        raise SystemExit(f"study.py: {e}") from None
    print(report(args.study, results, budget, size))


if __name__ == "__main__":
    main()
