"""Planner calibration: predicted P(clear) of chosen play/discard vs outcome.

uv run scripts/calibration.py NAME
"""

import glob
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
name = sys.argv[1]
games = {
    json.loads(line)["game_id"]: json.loads(line)
    for line in open(ROOT / "runs/eval" / f"{name}.jsonl")
}
bins = defaultdict(lambda: [0, 0])
for f in glob.glob(str(ROOT / "runs/decisions" / name / "*.jsonl")):
    recs = [json.loads(line) for line in open(f)]
    by_g = defaultdict(list)
    for r in recs:
        by_g[r["g"]].append(r)
    for g, rs in by_g.items():
        if g not in games:
            continue
        rs.sort(key=lambda r: r["t"])
        for k, r in enumerate(rs):
            if r["phase"] != "SELECTING_HAND":
                continue
            a = r["c"][r["i"]]
            p = a["f"].get("p_clear")
            if p is None or a["f"].get("certain") or a["f"].get("n_mc", 0) == 0:
                continue  # only Monte Carlo estimates
            # outcome: did a ROUND_EVAL follow before the next blind / end?
            cleared = None
            for q in rs[k + 1 :]:
                if q["phase"] == "ROUND_EVAL":
                    cleared = True
                    break
                if q["phase"] in ("BLIND_SELECT", "SHOP"):
                    cleared = True
                    break
            if cleared is None:
                cleared = bool(games[g]["won"])
            b = min(9, int(p * 10))
            bins[b][0] += 1
            bins[b][1] += int(cleared)
for b in sorted(bins):
    n, c = bins[b]
    print(f"p in [{b / 10:.1f},{(b + 1) / 10:.1f}): n={n:5d} actual={c / n:.3f}")
