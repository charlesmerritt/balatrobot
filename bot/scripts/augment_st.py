"""Add build-strength info (features v2) to old decision logs, in place.

    uv run python scripts/augment_st.py RUN [RUN ...] [--procs 3]

For every SHOP / BLIND_SELECT / SMODS_BOOSTER_OPENED decision with >= 2
candidates that has no `info["st"]` yet, rebuilds the Run from the logged
summary (`replay.run_of`), evaluates the current build with the expert's
`BuildEval` (n=16, cached per build) and stores `info["st"]` and
`info["st_main"]` exactly as `Expert.decide` does online. Only adds keys;
everything else in the record is unchanged. Each file is rewritten via a
temporary file.
"""

from __future__ import annotations

import argparse
import glob
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

PHASES = ("SHOP", "BLIND_SELECT", "SMODS_BOOSTER_OPENED")


def build_key(s: dict) -> str:
    return json.dumps(
        [
            s.get("jokers"),
            s.get("levels"),
            s.get("unseen") if not s.get("hand") else [s.get("unseen"), s.get("hand")],
            s.get("vouchers"),
            s.get("hand_limit"),
            s.get("joker_limit"),
            s.get("deck_name"),
            s.get("blinds"),
            s.get("ante"),
        ],
        sort_keys=True,
    )


def work(fn: str) -> tuple[str, int, int]:
    from balatro_rl.expert import Expert
    from balatro_rl.replay import run_of
    from balatro_rl.shop import BuildEval, Valuer, deck_of

    cache: dict[str, tuple] = {}
    out_lines = []
    n_new = n_hit = 0
    with open(fn) as f:
        for line in f:
            try:
                d = json.loads(line)
            except json.JSONDecodeError:
                out_lines.append(line)
                continue
            info = d.get("info") or {}
            if d["phase"] in PHASES and len(d["c"]) > 1 and "st" not in info:
                s = d["s"]
                k = build_key(s)
                if k in cache:
                    n_hit += 1
                    st, main = cache[k]
                else:
                    run = run_of(s, d["phase"])
                    ev = BuildEval(deck_of(run), n=16, seed=len(cache))
                    V = Valuer(run, ev)
                    st, main = Expert.strength_info(run, V), V.main_type()
                    cache[k] = (st, main)
                    n_new += 1
                info["st"] = st
                info["st_main"] = main
                d["info"] = info
                out_lines.append(json.dumps(d) + "\n")
            else:
                out_lines.append(line)
    tmp = fn + ".tmp"
    with open(tmp, "w") as f:
        f.writelines(out_lines)
    Path(tmp).replace(fn)
    return fn, n_new, n_hit


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--procs", type=int, default=3)
    args = ap.parse_args()
    files = []
    for r in args.runs:
        files += sorted(glob.glob(str(ROOT / "runs/decisions" / r / "w*.jsonl")))
    t0 = time.time()
    with Pool(args.procs) as p:
        for fn, n_new, n_hit in p.imap_unordered(work, files):
            print(
                f"{fn}: {n_new} evaluated, {n_hit} cached, {time.time() - t0:.0f}s",
                flush=True,
            )


if __name__ == "__main__":
    main()
