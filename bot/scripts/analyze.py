"""Inspect an evaluation: per-game trajectories and death rounds.

    uv run scripts/analyze.py NAME [--game ID] [--deaths N] [--shops]

Reads runs/eval/NAME.jsonl and runs/decisions/NAME/*.jsonl.
"""

from __future__ import annotations

import argparse
import glob
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]


def load_decisions(name: str) -> dict[str, list[dict]]:
    by_game: dict[str, list[dict]] = defaultdict(list)
    for f in glob.glob(str(ROOT / "runs/decisions" / name / "*.jsonl")):
        for line in open(f):
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            by_game[r["g"]].append(r)
    for g in by_game.values():
        g.sort(key=lambda r: r["t"])
    return by_game


def round_table(decs: list[dict]) -> list[dict]:
    rounds = []
    cur: dict[str, Any] | None = None
    for r in decs:
        s = r["s"]
        if r["phase"] == "SELECTING_HAND":
            b = s["blind"] or {}
            key = (s["ante"], b.get("name"))
            if cur is None or cur["key"] != key:
                cur = {
                    "key": key,
                    "ante": s["ante"],
                    "blind": b.get("name"),
                    "score": b.get("score"),
                    "jokers": [j["key"] for j in s["jokers"]],
                    "money": s["money"],
                    "actions": [],
                    "chips": 0,
                }
                rounds.append(cur)
            a = r["c"][r["i"]]
            cur["actions"].append(
                (
                    s["chips"],
                    s["hands_left"],
                    s["discards_left"],
                    a["label"],
                    a["f"].get("p_clear"),
                )
            )
            cur["chips"] = s["chips"]
    return rounds


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--game", default=None)
    ap.add_argument("--deaths", type=int, default=6)
    ap.add_argument("--shops", action="store_true")
    args = ap.parse_args()
    games = [
        json.loads(line) for line in open(ROOT / "runs/eval" / f"{args.name}.jsonl")
    ]
    decs = load_decisions(args.name)
    print(f"{len(games)} games, {sum(g['won'] for g in games)} wins")
    print(
        "death ante:",
        dict(sorted(Counter(g["ante"] for g in games if not g["won"]).items())),
    )
    print(
        "death blind:",
        Counter(g["death"].get("blind") for g in games if not g["won"]).most_common(15),
    )
    jk = Counter(k for g in games for k in g["jokers"])
    print("final jokers:", jk.most_common(25))
    lv = Counter()
    for g in games:
        if g["levels"]:
            lv[max(g["levels"], key=lambda k: g["levels"][k])] += 1
    print("top levelled hand:", lv.most_common())
    kinds = Counter()
    for gd in decs.values():
        for r in gd:
            a = r["c"][r["i"]]
            kinds[(r["phase"], a["kind"])] += 1
    print("actions:", sorted(kinds.items()))
    errs = Counter(
        e.split(":")[0] + ":" + e.split(":")[2] for g in games for e in g["error_log"]
    )
    print("errors:", errs.most_common(10))
    sel = (
        [g for g in games if g["game_id"] == args.game]
        if args.game
        else [g for g in games if not g["won"]][: args.deaths]
    )
    for g in sel:
        print("=" * 100)
        print(
            g["game_id"],
            "won" if g["won"] else "lost",
            "ante",
            g["ante"],
            "death",
            g["death"],
            "jokers",
            g["jokers"],
            "levels",
            g["levels"],
        )
        gd = decs.get(g["game_id"], [])
        rt = round_table(gd)
        for rd in rt[-3:] if not args.game else rt:
            print(
                f"  ante {rd['ante']} {rd['blind']} need {rd['score']} ${rd['money']} jokers {rd['jokers']}"
            )
            for chips, h, d, lab, p in rd["actions"]:
                print(f"      chips {chips:>7} h{h} d{d}  {lab}  p={p}")
        if args.shops:
            for r in gd:
                if r["phase"] in ("SHOP", "SMODS_BOOSTER_OPENED"):
                    a = r["c"][r["i"]]
                    top = sorted(r["c"], key=lambda c: -c["f"].get("value", 0))[:3]
                    print(
                        f"   [{r['phase'][:4]} a{r['s']['ante']} ${r['s']['money']}] -> {a['label']} ({a['f'].get('value', 0):.3f}) | "
                        + "; ".join(
                            f"{c['label']}={c['f'].get('value', 0):.3f}" for c in top
                        )
                    )


if __name__ == "__main__":
    main()
