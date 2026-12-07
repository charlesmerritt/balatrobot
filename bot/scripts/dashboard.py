"""Training dashboard and control panel for PPO runs.

    uv run python scripts/dashboard.py                    # newest run at http://127.0.0.1:8765
    uv run python scripts/dashboard.py --run ppo2 --port 8800 --goal 0.6 --window 1000
    ssh -L 8765:127.0.0.1:8765 <host>                     # then open it locally for a remote headless box

The page: a learning curve (pooled greedy win rate against training games, trend and verdict), numbered
changes (hyperparameters, code, logged procedure changes), why runs are lost, PPO diagnostics, and a
control panel: resume / stop training, change the number of actors live, play specific seeds (probe or
training games), watch a game, log changes, and OpenRouter reasoning rounds over the failure cases
(OPENROUTER_API_KEY in this process's environment or in bot/.env).

Run it on its own and start training from its control panel: the trainer it starts outlives it, and the
dashboard can be restarted without touching training. `scripts/train.py --dashboard PORT` also serves the
page from a trainer, read-only (off by default). The control panel exists only on a loopback address; with
--host 0.0.0.0 the page is read-only.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from balatro_rl.dashboard import make_server


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--run",
        default=None,
        help="run shown first (default: the most recently active)",
    )
    ap.add_argument(
        "--host",
        default="127.0.0.1",
        help="bind address (0.0.0.0 exposes it to the network)",
    )
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument(
        "--window",
        type=int,
        default=500,
        help="greedy eval games pooled for the headline (0 = all)",
    )
    ap.add_argument(
        "--goal",
        type=float,
        default=0.6,
        help="target win rate drawn on the meter and chart",
    )
    ap.add_argument(
        "--baseline",
        type=float,
        default=None,
        help="fixed baseline win rate (default: the largest expert evaluation in runs/eval_log.jsonl)",
    )
    ap.add_argument("--runs", default=str(ROOT / "runs"), help="runs root")
    args = ap.parse_args()
    srv = make_server(
        Path(args.runs),
        host=args.host,
        port=args.port,
        default_run=args.run,
        window=args.window,
        goal=args.goal,
        baseline=args.baseline,
    )
    url = f"http://{args.host}:{srv.server_port}/" + (
        f"?run={args.run}" if args.run else ""
    )
    print(f"dashboard: {url}  (Ctrl-C to stop)", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()


if __name__ == "__main__":
    main()
