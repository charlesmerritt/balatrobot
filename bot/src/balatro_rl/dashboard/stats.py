"""Learning-curve and failure statistics for the dashboard (pure functions, stdlib only).

Single 60-game eval windows have a 95% interval of about +-12 points, so the page plots a rolling pool of the
last K greedy games against training progress (training games consumed), a least-squares trend with its
interval, and a first-K vs last-K comparison, and says in words whether the data shows learning.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from collections.abc import Callable
from statistics import mean, median
from typing import Any

Z = 1.96
BOSS_FREE = ("Small Blind", "Big Blind")


def is_boss(blind: str | None) -> bool:
    """A boss blind; a loss with no recorded blind (e.g. an infra timeout before any hand) is not one."""
    return bool(blind) and blind != "unknown" and blind not in BOSS_FREE


def wilson(k: int, n: int, z: float = Z) -> tuple[float, float]:
    if n == 0:
        return 0.0, 0.0
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def evaluations(games: list[dict]) -> list[list[dict]]:
    """The games of each evaluation, in the order of `games`. Its games are written at one time. A run that
    went on from an older checkpoint evaluates the same versions again: what it had played from there on
    before is of weights that are gone, and doesn't count."""
    found: dict[tuple, list[dict]] = {}
    for g in games:
        found.setdefault((g.get("run"), g.get("version"), g.get("ts")), []).append(g)
    first_again: dict[Any, int] = {}
    gone = set()
    for run, version, ts in reversed(sorted(found, key=lambda k: k[2] or 0)):
        if isinstance(version, int):
            if version >= first_again.get(run, version + 1):
                gone.add((run, version, ts))
            first_again[run] = min(version, first_again.get(run, version))
    return [e for k, e in found.items() if k not in gone]


def _pools(games: list[dict], k: int | None) -> list[list[dict]]:
    """The last `k` games at regular steps along `games`, or (None) one pool for each evaluation."""
    if k is None:
        return evaluations(games)
    n = len(games)
    if not n:
        return []
    first = min(n, k, 120)
    step = max(10, k // 25)
    ends = list(range(first, n + 1, step))
    if ends[-1] != n:
        ends.append(n)
    return [games[max(0, i - k) : i] for i in ends]


def _ends(games: list[dict], k: int | None) -> tuple[list[dict], list[dict]] | None:
    """The first and the last `k` games (at most half of them), or the first and the last evaluation."""
    if k is None:
        evals = evaluations(games)
        a, b = (evals[0], evals[-1]) if len(evals) > 1 else ([], [])
    else:
        k = min(k, len(games) // 2)
        a, b = games[:k], games[len(games) - k :]
    return (a, b) if min(len(a), len(b)) >= 30 else None


def rolling_curve(games: list[dict], k: int | None) -> list[dict]:
    """Pooled win rate of the last `k` games at regular steps along `games` (sorted by training progress `x`).

    Each point sits at the mean `x` of its pool (a trailing mean drawn at its end would lag the policy).
    Early points pool fewer games, and their wider interval shows it. In jackdaw every evaluation plays
    the same seeds: without `k`, each one is a point of its own.
    """
    out = []
    for pool in _pools(games, k):
        w = sum(1 for g in pool if g["won"])
        lo, hi = wilson(w, len(pool))
        vs = [g["version"] for g in pool if isinstance(g.get("version"), int)]
        out.append(
            {
                "x": round(mean(g["x"] for g in pool), 1),
                "x_end": pool[-1]["x"],
                "t": pool[-1].get("ts"),
                "n": len(pool),
                "wins": w,
                "p": w / len(pool),
                "lo": lo,
                "hi": hi,
                "run": pool[-1].get("run"),
                "v0": min(vs) if vs else None,
                "v1": max(vs) if vs else None,
            }
        )
    return out


def _t975(df: int) -> float:
    """The 97.5% point of Student's t, near enough for three degrees of freedom or more."""
    z = Z
    return z + (z**3 + z) / (4 * df) + (5 * z**5 + 16 * z**3 + 3 * z) / (96 * df**2)


def trend(games: list[dict], by_evaluation: bool = False) -> dict | None:
    """Least-squares line through the 0/1 outcomes against training progress: slope per 1,000 training games.

    `by_evaluation`: through the win rate of each evaluation. Games on the same seeds are no independent
    draws, so how the evaluations scatter says how sure the slope is."""
    games = [g for g in games if g.get("x") is not None]
    if by_evaluation:
        evals = evaluations(games)
        pts = [
            (mean(g["x"] for g in e), mean(bool(g["won"]) for g in e)) for e in evals
        ]
        games = [g for e in evals for g in e]
    else:
        pts = [(g["x"], 1.0 if g["won"] else 0.0) for g in games]
    n = len(pts)
    if len(games) < 30 or n < 5:
        return None
    mx = sum(x for x, _ in pts) / n
    my = sum(y for _, y in pts) / n
    sxx = sum((x - mx) ** 2 for x, _ in pts)
    if sxx <= 0:
        return None
    b = sum((x - mx) * (y - my) for x, y in pts) / sxx
    a = my - b * mx
    s2 = sum((y - a - b * x) ** 2 for x, y in pts) / max(1, n - 2)
    half = (_t975(n - 2) if by_evaluation else Z) * math.sqrt(s2 / sxx)
    return {
        "n": len(games),
        "a": a,
        "b": b,
        "per_1k": b * 1000,
        "lo": (b - half) * 1000,
        "hi": (b + half) * 1000,
        "x0": min(x for x, _ in pts),
        "x1": max(x for x, _ in pts),
    }


def compare(games: list[dict], k: int | None) -> dict | None:
    """The first `k` vs the last `k` games (k at most half of them), with a 95% interval on the difference.
    Without `k`, the first evaluation against the last: on the same seeds, so game by game."""
    ends = _ends(games, k)
    if ends is None:
        return None
    (pa, na), (pb, nb) = ((mean(bool(g["won"]) for g in e), len(e)) for e in ends)
    a, b = ends
    var = pa * (1 - pa) / na + pb * (1 - pb) / nb
    if k is None:
        # what two games on one seed have in common says nothing about the difference
        before = {g["seed"]: bool(g["won"]) for g in a if g.get("seed")}
        both = [
            (before[g["seed"]], bool(g["won"])) for g in b if g.get("seed") in before
        ]
        var -= 2 * sum((x - pa) * (y - pb) for x, y in both) / (na * nb)
    half = Z * math.sqrt(max(var, 0.0))  # rounding can take it just below
    return {
        "k": nb,
        "k_first": na,
        "first": pa,
        "last": pb,
        "diff": pb - pa,
        "lo": pb - pa - half,
        "hi": pb - pa + half,
    }


def verdict(tr: dict | None, n: int) -> dict:
    """Plain-language reading of the trend."""
    if tr is None:
        return {
            "key": "early",
            "text": f"Too few greedy games to read a trend yet ({n}).",
        }
    rng = f"{tr['per_1k'] * 100:+.1f} points per 1,000 training games (95% CI {tr['lo'] * 100:+.1f} to {tr['hi'] * 100:+.1f})"
    if tr["lo"] > 0:
        return {"key": "up", "text": f"Improving: {rng}."}
    if tr["hi"] < 0:
        return {"key": "down", "text": f"Getting worse: {rng}."}
    return {
        "key": "flat",
        "text": f"No clear trend yet: {rng}. Ups and downs inside the band are seed noise.",
    }


BLINDS = 24  # blinds in a won run (8 antes x small, big, boss)


def blinds_cleared(g: dict) -> int:
    """Blinds beaten before the run ended (24 for a win): a denser outcome than won / lost.

    A loss in ante a to its small blind cleared 3(a-1), to its big blind 3(a-1)+1, to its boss 3(a-1)+2.
    A loss with no recorded blind counts as a small-blind loss (the least credit).
    """
    if g.get("won"):
        return BLINDS
    a = g.get("ante")
    if not isinstance(a, int):
        return 0
    b = g.get("blind")
    pos = 1 if b == "Big Blind" else 2 if is_boss(b) else 0
    return 3 * (min(max(a, 1), 8) - 1) + pos


def survival(games: list[dict]) -> list[dict]:
    """Share of `games` that reached each ante (2..8), then the share won: a survival curve over the run."""
    n = len(games)
    out = []
    for k in range(2, 10):
        hit = sum(
            1
            for g in games
            if g.get("won") or (isinstance(g.get("ante"), int) and g["ante"] >= k)
        )
        lo, hi = wilson(hit, n)
        out.append(
            {
                "ante": k if k <= 8 else None,
                "label": f"A{k}" if k <= 8 else "Won",
                "n": n,
                "hits": hit,
                "p": hit / n if n else None,
                "lo": lo,
                "hi": hi,
            }
        )
    return out


def compare_survival(games: list[dict], k: int | None) -> dict | None:
    """Survival curves of the first `k` and the last `k` games, as `compare` takes them."""
    ends = _ends(games, k)
    if ends is None:
        last = evaluations(games)[-1:] if k is None else [games]
        return (
            {
                "k": len(last[0]),
                "k_first": None,
                "first": None,
                "last": survival(last[0]),
            }
            if games
            else None
        )
    return {
        "k": len(ends[1]),
        "k_first": len(ends[0]),
        "first": survival(ends[0]),
        "last": survival(ends[1]),
    }


def depth_curve(games: list[dict], k: int | None) -> list[dict]:
    """Mean blinds cleared by the last `k` games at the same points as `rolling_curve`, with a 95% interval."""
    out = []
    for pool in _pools(games, k):
        b = [blinds_cleared(g) for g in pool]
        m = mean(b)
        sd = (
            math.sqrt(sum((x - m) ** 2 for x in b) / (len(b) - 1))
            if len(b) > 1
            else 0.0
        )
        half = Z * sd / math.sqrt(len(b))
        out.append(
            {
                "x": round(mean(g["x"] for g in pool), 1),
                "t": pool[-1].get("ts"),
                "n": len(pool),
                "m": m,
                "lo": max(0.0, m - half),
                "hi": min(float(BLINDS), m + half),
                "run": pool[-1].get("run"),
            }
        )
    return out


def calibration(updates: list[dict]) -> dict | None:
    """Pool the critic's reliability tables (train.py `calib`) over `updates`.

    Each row: decision points `n`, mean predicted P(win) `pred`, observed win share `actual` with its Wilson
    interval. Decision points of one game are correlated, so the interval is optimistic.
    """
    rows = [u["calib"] for u in updates if isinstance(u.get("calib"), dict)]
    if not rows:
        return None

    def pool(key: str, size: int, label: Callable[[int], str]) -> list[dict]:
        out = []
        for i in range(size):
            n = sum(r[key][i][0] for r in rows if len(r.get(key) or []) > i)
            sp = sum(r[key][i][1] for r in rows if len(r.get(key) or []) > i)
            w = sum(r[key][i][2] for r in rows if len(r.get(key) or []) > i)
            lo, hi = wilson(w, n)
            out.append(
                {
                    "label": label(i),
                    "n": n,
                    "pred": sp / n if n else None,
                    "actual": w / n if n else None,
                    "lo": lo,
                    "hi": hi,
                }
            )
        return out

    bins = pool("bins", 10, lambda i: f"{i * 10}–{i * 10 + 10}%")
    ante = pool("ante", 8, lambda i: f"A{i + 1}")
    n = sum(b["n"] for b in bins)
    # expected calibration error: the decision-weighted gap between predicted and observed
    ece = (
        sum(b["n"] * abs(b["pred"] - b["actual"]) for b in bins if b["n"]) / n
        if n
        else None
    )
    vs = [u["version"] for u in updates if isinstance(u.get("version"), int)]
    return {
        "updates": len(rows),
        "versions": [min(vs), max(vs)] if vs else None,
        "decisions": n,
        "ece": ece,
        "bins": bins,
        "ante": ante,
    }


def _mean_jokers(games: list[dict]) -> float | None:
    """Over the games whose record says which jokers were held."""
    held = [len(g["jokers"]) for g in games if g.get("jokers") is not None]
    return mean(held) if held else None


def failure_digest(games: list[dict], top: int = 10) -> dict:
    """Why runs end, from finished-game records (won, ante, death{blind, score, chips, ...}, jokers, money, levels)."""
    n = len(games)
    losses = [g for g in games if not g.get("won")]
    wins = [g for g in games if g.get("won")]
    out: dict = {"games": n, "wins": len(wins), "losses": len(losses)}
    if not n:
        return out

    def frac(
        g: dict,
    ) -> float | None:  # share of the blind's score reached (after the last hand)
        d = g.get("death") or {}
        s = d.get("score")
        c = d.get("final_chips") if d.get("final_chips") is not None else d.get("chips")
        return (
            min(1.0, c / s)
            if isinstance(s, (int, float)) and s > 0 and isinstance(c, (int, float))
            else None
        )

    by_ante = Counter(
        str(min(max(int(g.get("ante") or 0), 1), 8))
        for g in losses
        if isinstance(g.get("ante"), int)
    )
    out["by_ante"] = {str(a): by_ante.get(str(a), 0) for a in range(1, 9)}
    groups: dict[str, list[dict]] = defaultdict(list)
    for g in losses:
        groups[(g.get("death") or {}).get("blind") or "unknown"].append(g)
    blinds = []
    for name, gs in sorted(groups.items(), key=lambda kv: -len(kv[1]))[:top]:
        fr = [f for f in (frac(g) for g in gs) if f is not None]
        antes = Counter(g.get("ante") for g in gs).most_common(1)
        blinds.append(
            {
                "blind": name,
                "boss": is_boss(name),
                "losses": len(gs),
                "share": len(gs) / len(losses),
                "median_frac": median(fr) if fr else None,
                "close": sum(1 for f in fr if f >= 0.75) / len(fr) if fr else None,
                "typical_ante": antes[0][0] if antes else None,
                "mean_jokers": _mean_jokers(gs),
            }
        )
    out["blinds"] = blinds
    fr_all = [f for f in (frac(g) for g in losses) if f is not None]
    if fr_all:
        out["median_frac"] = median(fr_all)
        out["close_losses"] = sum(1 for f in fr_all if f >= 0.75) / len(fr_all)
        out["blowouts"] = sum(1 for f in fr_all if f < 0.4) / len(fr_all)
    out["boss_deaths"] = (
        sum(1 for g in losses if is_boss((g.get("death") or {}).get("blind")))
        / len(losses)
        if losses
        else None
    )
    out["jokers"] = {
        "wins": _mean_jokers(wins),
        "losses": _mean_jokers(losses),
    }
    money = [g["money"] for g in losses if isinstance(g.get("money"), (int, float))]
    out["money_at_death"] = (
        {"mean": mean(money), "rich": sum(1 for m in money if m >= 20) / len(money)}
        if money
        else None
    )

    def main_hand(g: dict) -> str:
        lv = g.get("levels") or {}
        return max(lv, key=lambda h: lv[h]) if lv else "no leveled hand"

    hands: dict[str, list[bool]] = defaultdict(list)
    for g in (g for g in games if g.get("levels") is not None):
        hands[main_hand(g)].append(bool(g.get("won")))
    out["hands"] = sorted(
        (
            {"hand": h, "games": len(r), "win_rate": sum(r) / len(r)}
            for h, r in hands.items()
        ),
        key=lambda r: -float(r["games"]),
    )[:8]
    base = len(wins) / n
    jk: dict[str, list[bool]] = defaultdict(list)
    for g in games:
        for j in set(g.get("jokers") or []):
            jk[j].append(bool(g.get("won")))
    lift = [
        {
            "joker": j,
            "games": len(r),
            "win_rate": sum(r) / len(r),
            "lift": sum(r) / len(r) - base,
        }
        for j, r in jk.items()
        if len(r) >= max(12, n // 40)
    ]
    lift.sort(key=lambda r: r["lift"])
    out["jokers_worst"] = lift[:6]
    out["jokers_best"] = lift[::-1][:6]
    return out
