"""How often a trained policy wins, in jackdaw or in Balatro.

    uv run scripts/evaluate.py runs/rl/checkered/best.pt --games 2000
    uv run scripts/evaluate.py runs/rl/checkered/best.pt --engine balatro --games 500 --instances 8
    uv run scripts/evaluate.py A.pt --against B.pt --seeds dev --games 1000

Only Balatro (`--engine balatro`) gives a headline number; jackdaw is for tuning, and the two are
never pooled. Seeds are fresh random ones unless `--seeds` says otherwise: `dev`, the fixed development
set, or a file with one seed a line. `--against` plays both policies on the same seeds and tests the
difference. A game in Balatro is followed by jackdaw, which checks every step: a game it stops counts as not
won. A game whose instance broke down is played again on the same seed, up to three times.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from balatro_rl.templates import Engine

ROOT = Path(__file__).resolve().parents[1]


def pick_seeds(which: str, n: int) -> list[str]:
    from balatro_rl.seeds import dev_seeds, random_seed, read_seeds

    if which == "random":
        return [random_seed() for _ in range(n)]
    return dev_seeds(n) if which == "dev" else read_seeds(which, n)


class Instance:
    """A headless game and the policy playing on it (`player.Seat`)."""

    def __init__(self, k: int, ck, deck, stake, args, out: Path) -> None:
        from balatro_rl.pool import NativeInstance, inst_name

        name = inst_name("e", out.stem, k)
        self.inst = NativeInstance(name=name, quiet_dt=True, idle_sleep=0.03)
        self.ck, self.deck, self.stake, self.args = ck, deck, stake, args
        self.bundles = out.parent / "divergences"

    def play(self, seed: str):
        from balatro_rl.client import Client
        from balatro_rl.engines import Balatro
        from balatro_rl.player import Player

        client = Client(self.inst.port, timeout=60.0)
        try:
            player = Player(
                self.ck.policy,
                self.ck.experiment.rules,
                Balatro(client),
                device=self.args.device,
                bundles=self.bundles,
            )
            return player.play(self.deck, self.stake, seed)
        finally:
            client.close()

    def restart(self) -> None:
        self.inst.restart()


def play_in_balatro(ck, deck, stake, seeds: list[str], args, out: Path) -> list:
    """One BalatroBot instance per seat, each game on its own seed."""
    from balatro_rl.player import play_all
    from balatro_rl.pool import set_port_range

    set_port_range(args.port_base, args.port_base + 250 * args.instances)
    seats = [Instance(k, ck, deck, stake, args, out) for k in range(args.instances)]

    def show(game, done: int) -> None:
        with open(out, "a") as f:
            f.write(json.dumps(game.to_json()) + "\n")
        print(f"{done}/{len(seeds)} {game.record.seed} {game.outcome}", flush=True)

    try:
        for seat in seats:
            seat.inst.start()
        games, broken = play_all(seeds, seats, show)
    except RuntimeError as e:
        raise SystemExit(f"evaluate.py: {e}: see {out}") from None
    finally:
        for seat in seats:
            seat.inst.stop()
    if broken:
        print(f"{len(broken)} times a game broke down:")
        for line in broken[:5]:
            print(f"  {line[:200]}")
    stopped = [g for g in games if not g.finished]
    if stopped:
        print(f"{len(stopped)} games stopped early and count as not won:")
        for g in stopped[:10]:
            print(f"  {g.record.seed} {g.outcome}: {g.detail[:160]}")
    return [g.record for g in games]


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument(
        "--against", type=Path, help="another checkpoint, on the same seeds"
    )
    ap.add_argument("--engine", type=Engine, choices=Engine, default=Engine.JACKDAW)
    ap.add_argument("--games", type=int, default=1000)
    ap.add_argument("--seeds", default="random", help="random, dev or a file")
    ap.add_argument("--deck", help="default: the first run's")
    ap.add_argument("--stake", help="default: the first run's")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--envs", type=int, default=128, help="jackdaw: runs at once")
    ap.add_argument("--instances", type=int, default=4, help="Balatro: games at once")
    ap.add_argument("--port-base", type=int, default=14000)
    ap.add_argument("--name", help="name of the result files in runs/eval/")
    args = ap.parse_args()
    if not 1 <= args.instances <= 8:
        ap.error("--instances must be 1 to 8")

    from balatro_rl import checkpoint
    from balatro_rl.evaluate import play_seeds, summary
    from balatro_rl.stats import mcnemar
    from balatro_rl.templates import Deck, Stake

    seeds = pick_seeds(args.seeds, args.games)
    out_dir = ROOT / "runs/eval"
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = [p for p in (args.checkpoint, args.against) if p]
    loaded = [checkpoint.load(p, args.device) for p in paths]
    # the first policy's deck and stake, for both: a comparison needs the same games
    setup = loaded[0].experiment.stages[-1].setup
    deck = Deck(args.deck.upper()) if args.deck else setup.decks[0]
    stake = Stake(args.stake.upper()) if args.stake else setup.stakes[0]
    results = []
    for path, ck in zip(paths, loaded, strict=True):
        stamp = time.strftime("%Y%m%d_%H%M%S")
        name = args.name or f"{ck.experiment.name}_v{ck.version}_{args.engine}_{stamp}"
        out = out_dir / f"{name}{'_against' if results else ''}.jsonl"
        if out.exists():
            raise SystemExit(f"{out} exists: choose another --name")
        if args.engine is Engine.BALATRO:
            records = play_in_balatro(ck, deck, stake, seeds, args, out)
        else:
            spec = ck.experiment.env_spec(ck.experiment.stages[-1])
            records = play_seeds(
                ck.policy, spec, deck, stake, seeds, envs=args.envs, device=args.device
            )
            out.write_text("".join(json.dumps(r.to_json()) + "\n" for r in records))
        s = summary(records) | {
            "name": name,
            "checkpoint": str(path),
            "seeds": args.seeds,
        }
        s |= {"ci95": s["wilson95"], "policy": "net", "time": time.strftime("%F %T")}
        with open(ROOT / "runs/eval_log.jsonl", "a") as f:
            f.write(json.dumps(s) + "\n")
        lo, hi = s["wilson95"]
        print(
            f"{path}: {s['wins']} of {s['games']} won in {s['engine']} "
            f"({s['win_rate']:.1%}, 95% interval {lo:.1%} to {hi:.1%}), {deck} deck, "
            f"{stake} stake, mean ante {s['mean_ante']}"
        )
        results.append(records)
    if len(results) == 2:
        a, b = ([r.won for r in records] for records in results)
        t = mcnemar(a, b)
        print(
            f"won only by the first: {t['only_a']}, only by the second: {t['only_b']}; "
            f"exact McNemar test p = {t['p']:.4f}"
        )


if __name__ == "__main__":
    main()
