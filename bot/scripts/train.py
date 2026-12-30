"""Train a policy in the simulator.

    uv run scripts/train.py configs/checkered.toml
    uv run scripts/train.py configs/checkered.toml --set reward.template=win_only --set name=win_only
    uv run scripts/train.py --name checkered --resume

A config names one template of each kind (reward, credit, model, ...) and what to change in it: see
configs/ and src/balatro_rl/templates.py; `--templates` lists them all. The run's files are in
runs/rl/<name>/, where scripts/dashboard.py shows them. Ctrl-C or SIGTERM finishes the current update,
saves and stops; `--resume` goes on from there with the saved config.
"""

from __future__ import annotations

import argparse
import signal
import sys
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def print_templates() -> None:
    from balatro_rl.templates import FAMILIES, to_plain

    for section, family in FAMILIES.items():
        print(f"\n[{section}]")
        for member in family.enum:
            mark = " (default)" if member is family.default else ""
            values = ", ".join(f"{k}={v}" for k, v in to_plain(family[member]).items())
            print(f'  template = "{member}"{mark}\n      {values}')


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("config", nargs="?", type=Path, help="a TOML file, see configs/")
    ap.add_argument(
        "--set",
        action="append",
        default=[],
        metavar="SECTION.KEY=VALUE",
        help="change one value of the config (may be repeated)",
    )
    ap.add_argument("--name", help="the run's name (default: the config's)")
    ap.add_argument("--resume", action="store_true", help="go on with a stopped run")
    ap.add_argument(
        "--init", type=Path, help="start from the weights in this checkpoint"
    )
    ap.add_argument("--device", default="auto", help="auto, cpu, cuda, cuda:1, ...")
    ap.add_argument(
        "--threads", type=int, default=0, help="simulator threads (0 = every core)"
    )
    ap.add_argument("--runs", type=Path, default=ROOT / "runs")
    ap.add_argument(
        "--check", action="store_true", help="show the full config and stop"
    )
    ap.add_argument(
        "--templates", action="store_true", help="list every template and stop"
    )
    ap.add_argument(
        "--dashboard", type=int, metavar="PORT", help="serve the page, read-only"
    )
    return ap


def main() -> None:
    ap = parser()
    args = ap.parse_args()
    if args.templates:
        print_templates()
        return

    import json

    from balatro_rl.config import load
    from balatro_rl.templates import ConfigError
    from balatro_rl.trainer import Trainer, resumed_experiment

    try:
        if args.resume:
            if not args.name or args.config or args.set:
                ap.error("--resume takes --name and the saved config, nothing else")
            exp = resumed_experiment(args.runs, args.name)
        elif args.config is None:
            ap.error("give a config, or --name NAME --resume")
        else:
            overrides = [*args.set, *([f'name="{args.name}"'] if args.name else [])]
            exp = load(args.config, overrides)
        if args.check:
            print(json.dumps(exp.to_plain(), indent=1))
            return
        trainer = Trainer(
            exp,
            args.runs,
            device=args.device,
            threads=args.threads,
            resume=args.resume,
            init=args.init,
            echo=lambda line: print(line, flush=True),
        )
    except (ConfigError, FileNotFoundError) as e:
        raise SystemExit(f"train.py: {e}") from None

    stop = threading.Event()
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda *_: stop.set())
    if args.dashboard:
        from balatro_rl.dashboard import serve_in_thread

        try:
            serve_in_thread(
                args.runs, port=args.dashboard, default_run=exp.name, controls=False
            )
            print(f"dashboard: http://127.0.0.1:{args.dashboard}/", flush=True)
        except OSError as e:
            print(f"no dashboard: {e}", file=sys.stderr, flush=True)
    trainer.run(stop.is_set)


if __name__ == "__main__":
    main()
