"""Replay logged plays (data/plays/*.jsonl) through the scoring engine.

    uv run python -m balatro_rl.validate [--show N] [--joker KEY]

Each record holds the pre-play gamestate, the played hand indices and the
real score (`delta` = round.chips after - before). Deterministic plays must
match exactly; plays with random effects must land inside [min, max].
"""

from __future__ import annotations

import argparse
import glob
import json
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from balatro_rl.scoring import ScoreResult, score_run
from balatro_rl.state import parse

PLAYS_DIR = Path(__file__).resolve().parents[2] / "data/plays"


@dataclass
class Replay:
    file: str
    line: int
    actual: int
    res: ScoreResult
    jokers: list[str]
    boss: str | None
    rec: dict = field(repr=False)

    @property
    def ok(self) -> bool:
        if self.res.exact:
            return self.res.min == self.actual
        return self.res.min <= self.actual <= self.res.max

    @property
    def deterministic(self) -> bool:
        return self.res.exact


def iter_records(paths: list[str] | None = None):
    files = paths or sorted(glob.glob(str(PLAYS_DIR / "*.jsonl")))
    for f in files:
        with open(f) as fh:
            for n, line in enumerate(fh):
                line = line.strip()
                if not line:
                    continue
                try:
                    yield f, n, json.loads(line)
                except json.JSONDecodeError:
                    continue  # partially written last line


def replay(rec: dict, f: str = "", n: int = 0) -> Replay:
    run = parse(rec["pre"], mask_hidden=False)
    res = score_run(run, rec["played"])
    return Replay(
        file=Path(f).name,
        line=n,
        actual=int(rec["delta"]),
        res=res,
        jokers=[j.key for j in run.jokers],
        boss=run.boss_name,
        rec=rec,
    )


@dataclass
class Report:
    total: int = 0
    det: int = 0
    det_ok: int = 0
    rnd: int = 0
    rnd_ok: int = 0
    per_joker: dict = field(default_factory=lambda: defaultdict(lambda: [0, 0, 0, 0]))
    per_boss: dict = field(default_factory=lambda: defaultdict(lambda: [0, 0]))
    per_mod: dict = field(default_factory=lambda: defaultdict(lambda: [0, 0]))
    warnings: Counter = field(default_factory=Counter)
    bad: list[Replay] = field(default_factory=list)

    @property
    def det_rate(self) -> float:
        return self.det_ok / self.det if self.det else 1.0

    @property
    def overall_rate(self) -> float:
        return (self.det_ok + self.rnd_ok) / self.total if self.total else 1.0

    def add(self, r: Replay) -> None:
        self.total += 1
        if r.deterministic:
            self.det += 1
            self.det_ok += r.ok
        else:
            self.rnd += 1
            self.rnd_ok += r.ok
        for k in set(r.jokers):
            row = self.per_joker[k]
            if r.deterministic:
                row[0] += 1
                row[1] += r.ok
            else:
                row[2] += 1
                row[3] += r.ok
        if r.boss:
            self.per_boss[r.boss][0] += 1
            self.per_boss[r.boss][1] += r.ok
        hand = r.rec["pre"]["hand"]["cards"]
        played = set(r.rec["played"])
        tags = set()
        for i, c in enumerate(hand):
            where = "played" if i in played else "held"
            mod = c.get("modifier") or {}
            if isinstance(mod, dict):
                for k in ("enhancement", "edition", "seal"):
                    if k in mod:
                        tags.add(f"{where} {k}={mod[k]}")
        for t in tags:
            self.per_mod[t][0] += 1
            self.per_mod[t][1] += r.ok
        for w in r.res.warnings:
            self.warnings[w] += 1
        if not r.ok:
            self.bad.append(r)

    def text(self, show: int = 10) -> str:
        out = [
            f"plays={self.total} deterministic={self.det} exact_match={self.det_ok} "
            f"({100 * self.det_rate:.2f}%)  random={self.rnd} in_bounds={self.rnd_ok}  "
            f"overall_ok={100 * self.overall_rate:.2f}%",
            "per joker: key det_ok/det rnd_ok/rnd",
        ]
        for k, (d, dok, r, rok) in sorted(
            self.per_joker.items(), key=lambda kv: -(kv[1][0] + kv[1][2])
        ):
            flag = "" if dok == d and rok == r else "  <--"
            out.append(f"  {k:24s} {dok:4d}/{d:<4d} {rok:4d}/{r:<4d}{flag}")
        out.append("per card modifier: ok/n")
        for k, (n, ok) in sorted(self.per_mod.items()):
            out.append(f"  {k:32s} {ok}/{n}")
        out.append("per boss: name ok/n")
        for k, (n, ok) in sorted(self.per_boss.items()):
            out.append(f"  {k:20s} {ok}/{n}")
        if self.warnings:
            out.append(f"warnings: {dict(self.warnings.most_common(15))}")
        for r in self.bad[:show]:
            rec = r.rec
            hand = rec["pre"]["hand"]["cards"]
            cards = [
                f"{hand[i]['key']}{'/' + str(hand[i]['modifier']) if hand[i]['modifier'] else ''}"
                f"{'/DBF' if (hand[i]['state'] or {}) and hand[i]['state'].get('debuff') else ''}"
                for i in rec["played"]
            ]
            out.append(
                f"MISMATCH {r.file}:{r.line} actual={r.actual} pred={r.res.min}..{r.res.max} "
                f"exp={r.res.exp:.0f} hand={r.res.hand_name} boss={r.boss} played={cards} "
                f"jokers={r.jokers} chips={r.res.chips} mult={r.res.mult} warn={r.res.warnings}"
            )
        return "\n".join(out)


def run_report(paths: list[str] | None = None, joker: str | None = None) -> Report:
    rep = Report()
    for f, n, rec in iter_records(paths):
        r = replay(rec, f, n)
        if joker and joker not in r.jokers:
            continue
        rep.add(r)
    return rep


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--show", type=int, default=10)
    ap.add_argument("--joker", default=None)
    ap.add_argument("files", nargs="*")
    a = ap.parse_args()
    print(run_report(a.files or None, a.joker).text(a.show))


if __name__ == "__main__":
    main()
