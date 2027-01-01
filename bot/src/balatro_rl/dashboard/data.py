"""One JSON snapshot of a PPO training run (scripts/train.py outputs) for the dashboard.

Read-only and safe to run beside a live trainer: JSONL files are consumed up to
their last complete line and re-read incrementally, missing files give empty
data, and runs written before the trainer logged timestamps get their clock
times reconstructed.

Inputs, all under the runs root (bot/runs):

    rl/<name>/config.json       args of the latest start/resume (`init` gives the parent run)
    rl/<name>/metrics.jsonl     one line per PPO update (critic calibration tables pooled server-side)
    rl/<name>/eval.jsonl        one line per greedy eval window (Wilson CI)
    rl/<name>/events.jsonl      start / resume / stop with hyperparameters (newer runs)
    rl/<name>/status.json       heartbeat of a live trainer (newer runs)
    rl/<name>/train.log         trainer stdout (log tail; stop detection for older runs)
    eval/rl_<name>_eval.jsonl   per-game greedy eval records (headline win rate)
    eval_log.jsonl              every evaluation summary (the old expert's give the baseline)
"""

from __future__ import annotations

import json
import math
import os
import re
import threading
import time
from collections import Counter
from collections.abc import Callable
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from balatro_rl.templates import Engine

from ..process import process_born
from . import stats

# hyperparameters of the old Balatro trainer worth annotating when they change between runs / resumes
HPARAMS = (
    "lr",
    "vlr",
    "epochs",
    "minibatch",
    "games_per_update",
    "clip",
    "vcoef",
    "ent",
    "kl_bc",
    "lam",
    "shaping",
    "max_grad",
    "value_warmup",
    "eval_every",
    "eval_window",
    "budget",
    "n_build",
    "shop_cfg",
    "feat_version",
    "phases",
)
# what jackdaw's trainer logs beside these (runlog.py, trainer.py)
TRAINER_FIELDS = (
    "decisions",
    "decisions_per_s",
    "batch_mean_blinds",
    "explained_strategy",
    "explained_tactics",
    "entropy_strategy",
    "entropy_tactics",
    "value_loss_strategy",
    "value_loss_tactics",
    "progress_scale",
    "progress_share",
)
PHASE_FIELDS = ("steps", "dev_rate", "ent", "kl_bc", "approx_kl")
CALIB_UPDATES = 25  # the critic's calibration pools this run's last n PPO updates
HEARTBEAT_STALE_S = 60.0  # train.py writes status.json every ~5 s
MAX_LINEAGE = 8
RECENT_GAMES = 40
LOG_LINES = 15
_PARENT_RE = re.compile(r"(?:^|/)runs/rl/([^/]+)/")


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return 0.0, 0.0
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


class JsonlTail:
    """A JSONL file parsed incrementally: each read() parses only newly appended complete lines.

    A trailing line without its newline (a writer mid-append) waits for the next read. A truncated or
    replaced file is re-read from the start. `keep` maps each record to what is stored (None drops it).
    """

    def __init__(self, path: Path, keep: Callable[[dict], dict | None] | None = None):
        self.path = path
        self.keep = keep
        self.offset = 0
        self.inode: int | None = None
        self.records: list[dict] = []

    def read(self) -> list[dict]:
        try:
            st = self.path.stat()
        except FileNotFoundError:
            self.offset, self.inode, self.records = 0, None, []
            return self.records
        if st.st_ino != self.inode or st.st_size < self.offset:
            self.offset, self.inode, self.records = 0, st.st_ino, []
        if st.st_size > self.offset:
            with open(self.path, "rb") as f:
                f.seek(self.offset)
                chunk = f.read(st.st_size - self.offset)
            end = chunk.rfind(b"\n")
            if end >= 0:
                for line in chunk[:end].splitlines():
                    try:
                        rec = json.loads(line)
                    except ValueError:
                        continue
                    if not isinstance(rec, dict):
                        continue
                    rec = self.keep(rec) if self.keep else rec
                    if rec is not None:
                        self.records.append(rec)
                self.offset += end + 1
        return self.records


def _read_json(path: Path) -> dict | None:
    try:
        d = json.loads(path.read_text())
    except (OSError, ValueError):
        return None
    return d if isinstance(d, dict) else None


def _mtime(path: Path) -> float | None:
    try:
        return path.stat().st_mtime
    except OSError:
        return None


def parse_clock(s: str | None) -> float | None:
    """'YYYY-mm-dd HH:MM:SS' local time -> epoch seconds."""
    try:
        return datetime.strptime(s or "", "%Y-%m-%d %H:%M:%S").timestamp()
    except ValueError:
        return None


def fill_clock_times(lines: list[dict], anchor: float) -> None:
    """Set `t` (epoch) on metrics lines: their `ts`, else their HH:MM:SS `time` placed on the first day
    at or after the previous line (or `anchor`, the run start), so midnight rollovers advance the date."""
    prev = anchor
    for ln in lines:
        if isinstance(ln.get("ts"), (int, float)):
            ln["t"] = prev = float(ln["ts"])
            continue
        try:
            hh, mm, ss = (int(x) for x in str(ln.get("time", "")).split(":"))
            d = datetime.fromtimestamp(prev).replace(
                hour=hh, minute=mm, second=ss, microsecond=0
            )
        except ValueError:
            ln["t"] = None
            continue
        while d.timestamp() < prev - 60:
            d += timedelta(days=1)
        ln["t"] = prev = d.timestamp()


def pid_alive(pid) -> bool:
    if not isinstance(pid, int) or pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def parent_run(init: str | None) -> str | None:
    """'runs/rl/ppo1/ckpt_final.pt' -> 'ppo1' (the run a PPO run was initialized from)."""
    m = _PARENT_RE.search(init or "")
    return m.group(1) if m else None


def _slim_metrics(m: dict) -> dict:
    r200 = m.get("recent200") or {}
    out = {
        k: m.get(k)
        for k in (
            "version",
            "time",
            "ts",
            "hours",
            "train_games",
            "eval_games",
            "infra",
            "batch_win_rate",
            "approx_kl",
            "clipfrac",
            "kl_bc",
            "ent",
            "vloss",
            "dev_rate",
            "games_per_hour",
            "update_s",
            "steps",
            "v_mean",
            "ev",
            "pg",
            *TRAINER_FIELDS,
        )
    }
    out["r200"] = r200.get("win_rate")
    ph = m.get("phase")
    if isinstance(ph, dict):
        out["phase"] = {
            k: {f: r.get(f) for f in PHASE_FIELDS}
            for k, r in ph.items()
            if isinstance(r, dict)
        }
    return out


def _slim_calib(m: dict) -> dict | None:
    """The critic's reliability table of one update (kept apart: the page reads only the pooled result)."""
    c = m.get("calib")
    if not isinstance(c, dict):
        return None
    return {"version": m.get("version"), "ts": m.get("ts"), "calib": c}


def _slim_game(r: dict) -> dict:
    death = r.get("death") or {}
    return {
        "id": r.get("game_id"),
        "won": bool(r.get("won")),
        "ante": r.get("ante"),
        "version": r.get("version"),
        "blind": death.get("blind"),
        "seconds": r.get("seconds"),
        "ts": r.get("ts"),
        "seed": r.get("seed"),
    }


def _slim_outcome(r: dict) -> dict:
    """What the failure analysis reads from a finished game (training, eval or probe record)."""
    death = r.get("death") or {}
    return {
        "won": bool(r.get("won")),
        "ante": r.get("ante"),
        "version": r.get("version"),
        "ts": r.get("ts"),
        "seed": r.get("seed"),
        "money": r.get("money"),
        # None: the record doesn't say
        "jokers": r.get("jokers"),
        "levels": r.get("levels"),
        "seeded": r.get("seeded"),
        "mode": r.get("mode"),
        "batch": r.get("batch"),
        "eval": r.get("eval"),
        "death": {
            k: death.get(k)
            for k in (
                "blind",
                "score",
                "chips",
                "final_chips",
                "hands_left",
                "discards_left",
            )
        },
    }


def _slim_summary(s: dict) -> dict:
    return {
        k: s.get(k)
        for k in (
            "name",
            "policy",
            "deck",
            "stake",
            "games",
            "wins",
            "win_rate",
            "ci95",
            "expert_cfg",
            "seeds",
            "time",
        )
    }


def _fmt_value(v) -> str:
    if isinstance(v, float):
        return f"{v:g}"
    if isinstance(v, (list, tuple)):
        return ",".join(str(x) for x in v)
    if isinstance(v, dict):
        return json.dumps(v, separators=(",", ":")) if v else "{}"
    return str(v)


def hparam_changes(old: dict | None, new: dict) -> list[list[str]]:
    if not old:
        return []
    # jackdaw's trainer names every setting by its section: reward.win, optimizer.lr, ...
    named = sorted(k for k in new if "." in k)
    return [
        [k, _fmt_value(old.get(k)), _fmt_value(new.get(k))]
        for k in (*HPARAMS, *named)
        if k in new and k in old and old.get(k) != new.get(k)
    ]


def _code_desc(c: dict) -> str:
    return c.get("commit", "?") + (
        f"+{c['fingerprint'][:6]}" if c.get("fingerprint") else ""
    )


def code_change(old: dict | None, new: dict | None) -> list[str] | None:
    """["code", old, new] when the training code differs between two start / resume events (else None)."""
    if (
        not old
        or not new
        or (old.get("commit"), old.get("fingerprint"))
        == (new.get("commit"), new.get("fingerprint"))
    ):
        return None
    return ["code", _code_desc(old), _code_desc(new)]


def _tail_lines(path: Path, n: int, max_bytes: int = 64_000) -> list[str]:
    try:
        with open(path, "rb") as f:
            f.seek(0, os.SEEK_END)
            size = f.tell()
            f.seek(max(0, size - max_bytes))
            data = f.read().decode("utf-8", "replace")
    except OSError:
        return []
    lines = data.splitlines()[1:] if size > max_bytes else data.splitlines()
    return lines[-n:]


def _in_force(events: list[dict]) -> Callable[[Any, Any], bool]:
    """Whether what a run recorded for a version at a time still holds: where the run went on from an
    older checkpoint, what had come after that one is of weights that are gone."""
    back = [
        (e["ts"], e["version"])
        for e in events
        if e.get("kind") == "resume"
        and isinstance(e.get("ts"), (int, float))
        and isinstance(e.get("version"), int)
    ]

    def holds(version: Any, ts: Any) -> bool:
        if not isinstance(version, int) or not isinstance(ts, (int, float)):
            return True
        return not any(ts <= t and version > v for t, v in back)

    return holds


class RunStore:
    """Snapshots of the runs under `root` (bot/runs), with parsed JSONL cached between requests."""

    def __init__(self, root: Path):
        self.root = Path(root)
        self._tails: dict[tuple, JsonlTail] = {}
        self._lock = threading.RLock()  # snapshot() calls the other readers

    # -- files ------------------------------------------------------------------

    def _records(
        self, path: Path, keep: Callable[[dict], dict | None] | None = None
    ) -> list[dict]:
        key = (path, keep)  # one file can be read in several shapes
        t = self._tails.get(key)
        if t is None:
            t = self._tails[key] = JsonlTail(path, keep)
        return t.read()

    def _run_dir(self, name: str) -> Path:
        return self.root / "rl" / name

    def config(self, name: str) -> dict:
        """runs/rl/<name>/config.json: the settings of the run's latest start / resume ({} if unreadable)."""
        return _read_json(self._run_dir(name) / "config.json") or {}

    def names(self) -> list[str]:
        d = self.root / "rl"
        if not d.is_dir():
            return []
        return sorted(p.name for p in d.iterdir() if (p / "config.json").is_file())

    # -- run list -----------------------------------------------------------------

    def runs(self) -> list[dict]:
        out: list[dict[str, Any]] = []
        for name in self.names():
            rd = self._run_dir(name)
            cfg = _read_json(rd / "config.json") or {}
            touched = max(
                t
                for t in (
                    _mtime(rd / f)
                    for f in (
                        "config.json",
                        "metrics.jsonl",
                        "eval.jsonl",
                        "status.json",
                        "train.log",
                    )
                )
                if t is not None
            )
            out.append(
                {
                    "name": name,
                    "deck": cfg.get("deck"),
                    "stake": cfg.get("stake"),
                    "state": self.status(name)["state"],
                    "touched": touched,
                }
            )
        out.sort(key=lambda r: r["touched"], reverse=True)
        return out

    # -- status -------------------------------------------------------------------

    def status(self, name: str) -> dict:
        """Trainer state: running (fresh heartbeat), stalled (alive, stale heartbeat), lost (process gone
        without a clean stop), stopped, or unknown (older run without a heartbeat or a final log line)."""
        rd = self._run_dir(name)
        st = _read_json(rd / "status.json")
        now = time.time()
        if st:
            if st.get("state") in ("running", "stopping"):
                pid = st.get("pid")
                # the number may have gone to another process since
                gone = (
                    isinstance(pid, int)
                    and "born" in st
                    and st["born"] != process_born(pid)
                )
                if gone or not pid_alive(pid):
                    st["state"] = "lost"
                elif (
                    st["state"] == "running"
                    and now - float(st.get("updated") or 0) > HEARTBEAT_STALE_S
                ):
                    st["state"] = (
                        "stalled"  # a stopping trainer finishes its update without beating
                    )
            return st
        last = _tail_lines(rd / "train.log", 1)
        if last and last[-1].startswith("stopped at v"):
            return {"state": "stopped", "updated": _mtime(rd / "train.log")}
        return {"state": "unknown", "updated": _mtime(rd / "train.log")}

    # -- lineage --------------------------------------------------------------------

    def lineage(self, name: str) -> list[str]:
        """[oldest ancestor, ..., name], following each run's `init` checkpoint."""
        chain = [name]
        known = set(self.names())
        while len(chain) < MAX_LINEAGE:
            cfg = _read_json(self._run_dir(chain[0]) / "config.json") or {}
            events = self._records(self._run_dir(chain[0]) / "events.jsonl")
            init = next(
                (e.get("init") for e in events if e.get("kind") == "start"), None
            ) or cfg.get("init")
            p = parent_run(init)
            if not p or p in chain or p not in known:
                break
            chain.insert(0, p)
        return chain

    # -- one run --------------------------------------------------------------------

    def _run_part(self, name: str) -> dict:
        rd = self._run_dir(name)
        cfg = _read_json(rd / "config.json") or {}
        evals = [dict(e) for e in self._records(rd / "eval.jsonl", _slim_summary_eval)]
        for e in evals:
            e["t"] = e.get("ts") or parse_clock(e.get("time"))
            e["run"] = name
        events = [dict(e) for e in self._records(rd / "events.jsonl")]
        starts = [
            e["ts"]
            for e in events
            if e.get("kind") in ("start", "resume") and e.get("ts")
        ]
        candidates = [_mtime(rd / "config.json")] + starts[:1]
        if evals and evals[0]["t"] and isinstance(evals[0].get("hours"), (int, float)):
            candidates.append(evals[0]["t"] - 3600 * evals[0]["hours"])
        t0 = (
            min(t for t in candidates if t is not None)
            if any(t is not None for t in candidates)
            else time.time()
        )
        updates = [dict(m) for m in self._records(rd / "metrics.jsonl", _slim_metrics)]
        fill_clock_times(updates, t0)
        holds = _in_force(events)
        updates = [u for u in updates if holds(u.get("version"), u.get("t"))]
        evals = [
            e for e in evals if holds((e.get("versions") or [None])[-1], e.get("t"))
        ]
        for u in updates:
            u["run"] = name
        if not any(
            e.get("kind") == "start" for e in events
        ):  # run from before events.jsonl
            first = events[0].get("hparams") if events else None
            events.insert(
                0,
                {
                    "ts": t0,
                    "kind": "start",
                    "version": 0,
                    "init": cfg.get("init"),
                    "hparams": first or {k: cfg[k] for k in HPARAMS if k in cfg},
                    "synthesized": True,
                },
            )
        return {
            "name": name,
            "config": cfg,
            "t0": t0,
            "evals": evals,
            "holds": holds,
            "updates": updates,
            "events": events,
        }

    def _annotate_events(self, parts: list[dict]) -> list[dict]:
        """Start / resume / stop events with what changed. `major`: a start, or a resume that changed the
        hyperparameters or the training code (plain restarts are not numbered on the chart)."""
        out = []
        prev_hp: dict | None = None
        prev_code: dict | None = None
        for part in parts:
            for e in sorted(part["events"], key=lambda e: e.get("ts") or 0):
                kind = e.get("kind")
                ev = {
                    "run": part["name"],
                    "t": e.get("ts"),
                    "kind": kind,
                    "version": e.get("version"),
                    "major": False,
                }
                if kind in ("start", "resume"):
                    hp = e.get("hparams") or {}
                    ev["changes"] = hparam_changes(prev_hp, hp)
                    cc = code_change(prev_code, e.get("code"))
                    if cc:
                        ev["changes"].append(cc)
                        ev["code_files"] = (e.get("code") or {}).get("dirty") or []
                        ev["code_subject"] = (e.get("code") or {}).get("subject")
                    if e.get("code"):
                        prev_code = e["code"]
                    ev["major"] = kind == "start" or bool(ev["changes"])
                    if kind == "start":
                        init = e.get("init") or ""
                        parent = parent_run(init)
                        src = (
                            f"{parent} ({Path(init).name})"
                            if parent
                            else (init or "scratch")
                        )
                        ev["label"] = f"{part['name']} started from {src}"
                    else:
                        ev["label"] = f"{part['name']} resumed at v{e.get('version')}"
                    prev_hp = hp
                elif kind == "stop":
                    ev["label"] = f"{part['name']} stopped at v{e.get('version')}"
                else:
                    ev["label"] = f"{part['name']} {kind}"
                out.append(ev)
        return out

    def baseline(self, deck: str | None, stake: str | None) -> dict | None:
        """The largest evaluation of the old hand-written expert on this deck and stake."""
        best = None
        for s in self._records(self.root / "eval_log.jsonl", _slim_summary):
            if (
                s.get("policy") != "expert"
                or s.get("deck") != deck
                or s.get("stake") != stake
                or s.get("expert_cfg")
                or not s.get("games")
            ):
                continue
            if best is None or s["games"] > best["games"]:
                best = s
        if best is None:
            return None
        return {
            "label": "Expert",
            "win_rate": best["win_rate"],
            "games": best["games"],
            "source": best["name"],
        }

    # -- training progress ------------------------------------------------------------

    @staticmethod
    def _progress(parts: list[dict]) -> Callable[[str, int | None], float]:
        """x(run, version): training games consumed across the lineage when `version` was published."""
        tables: dict[str, tuple[float, list[tuple[int, int]]]] = {}
        offset = 0.0
        for part in parts:
            vt = sorted(
                {
                    u["version"]: u["train_games"]
                    for u in part["updates"]
                    if isinstance(u.get("version"), int)
                    and isinstance(u.get("train_games"), int)
                }.items()
            )
            tables[part["name"]] = (offset, vt)
            offset += vt[-1][1] if vt else 0

        def x(run: str, version: int | None) -> float:
            off, vt = tables.get(run, (offset, []))
            tg = 0
            for v, g in vt:
                if version is not None and v <= version:
                    tg = g
                else:
                    break
            return off + tg

        return x

    def notes(self) -> list[dict]:
        """runs/changelog.jsonl: changes to the procedure logged by hand (dashboard control panel)."""
        with self._lock:
            return [dict(n) for n in self._records(self.root / "changelog.jsonl")]

    def outcomes(self, name: str) -> list[dict]:
        """This run's finished training + greedy eval games, oldest first."""
        with self._lock:
            ev = self._records(
                self.root / "eval" / f"rl_{name}_eval.jsonl", _slim_outcome
            )
            tr = self._records(
                self.root / "eval" / f"rl_{name}_train.jsonl", _slim_outcome
            )
            holds = _in_force(self._records(self._run_dir(name) / "events.jsonl"))
            games = [g for g in (*ev, *tr) if holds(g["version"], g["ts"])]
            return sorted(games, key=lambda g: g.get("ts") or 0)

    def probes(self, name: str, n: int = 40) -> list[dict]:
        """Results of requested seeds: probe games (greedy, not trained on) and seeded training games."""
        with self._lock:
            pr = list(
                self._records(
                    self.root / "eval" / f"rl_{name}_probe.jsonl", _slim_outcome
                )
            )
            tr = [
                g
                for g in self._records(
                    self.root / "eval" / f"rl_{name}_train.jsonl", _slim_outcome
                )
                if g.get("seeded")
            ]
        out = []
        for g in sorted([*pr, *tr], key=lambda g: g.get("ts") or 0)[-n:]:
            d = g["death"]
            c = (
                d.get("final_chips")
                if d.get("final_chips") is not None
                else d.get("chips")
            )
            frac = (
                min(1.0, c / d["score"])
                if isinstance(c, (int, float)) and d.get("score")
                else None
            )
            out.append(
                {
                    "seed": g["seed"],
                    "mode": g.get("mode")
                    or (g.get("seeded") or {}).get("mode")
                    or "train",
                    "batch": g.get("batch") or (g.get("seeded") or {}).get("batch"),
                    "version": g.get("version"),
                    "won": g["won"],
                    "ante": g.get("ante"),
                    "blind": None if g["won"] else d.get("blind"),
                    "frac": None if g["won"] else frac,
                    "ts": g.get("ts"),
                }
            )
        return out

    def snapshot(
        self,
        name: str,
        *,
        window: int = 500,
        goal: float = 0.6,
        baseline: float | None = None,
        failures_n: int = 800,
    ) -> dict:
        """Everything the dashboard draws for run `name` (KeyError if there is no such run).

        `window`: the headline pools this run's last `window` greedy eval games (<= 0: all of them); the
        learning curve pools the last `window` games at each point (at least 100, at most 2,000).
        `baseline`: a fixed baseline win rate instead of the largest expert evaluation in eval_log.jsonl.
        `failures_n`: the failure analysis reads this run's last n finished games (training + greedy).
        """
        with self._lock:
            if name not in self.names():
                raise KeyError(name)
            chain = self.lineage(name)
            parts = [self._run_part(n) for n in chain]
            me = parts[-1]
            cfg = me["config"]
            x_of = self._progress(parts)

            def played(part: dict) -> list[dict]:
                path = self.root / "eval" / f"rl_{part['name']}_eval.jsonl"
                found = self._records(path, _slim_game)
                return [g for g in found if part["holds"](g["version"], g["ts"])]

            games = played(me)
            lineage_games = []
            for part in parts:
                for g in played(part):
                    lineage_games.append(
                        {
                            **g,
                            "run": part["name"],
                            "x": x_of(part["name"], g.get("version")),
                        }
                    )
            lineage_games.sort(key=lambda g: (g["x"], g.get("ts") or 0))
            k = min(2000, max(100, window if window > 0 else 1000))
            # "simulator" is what the first runs in jackdaw were called
            in_jackdaw = cfg.get("engine") in (Engine.JACKDAW, "simulator")
            pool = k
            if in_jackdaw:
                # every evaluation plays the same seeds, so none is pooled with another
                pool = None
                evals = stats.evaluations(lineage_games)
                lineage_games = [g for e in evals for g in e]
                k = len(evals[-1]) if evals else 0
            own = [g for g in lineage_games if g["run"] == name]
            tr_all = stats.trend(lineage_games, in_jackdaw)
            tr_own = stats.trend(own, in_jackdaw)
            calib = [
                c
                for c in self._records(
                    self._run_dir(name) / "metrics.jsonl", _slim_calib
                )
                if me["holds"](c["version"], c["ts"])
            ]
            learning = {
                "k": k,
                "by_evaluation": in_jackdaw,
                "curve": stats.rolling_curve(lineage_games, pool),
                "curve_run": stats.rolling_curve(own, pool),
                "trend": tr_all,
                "trend_run": tr_own,
                "verdict": stats.verdict(tr_all, len(lineage_games)),
                "verdict_run": stats.verdict(tr_own, len(own)),
                "compare": stats.compare(lineage_games, pool),
                "compare_run": stats.compare(own, pool),
                "survival": stats.compare_survival(lineage_games, pool),
                "survival_run": stats.compare_survival(own, pool),
                "depth": stats.depth_curve(lineage_games, pool),
                "depth_run": stats.depth_curve(own, pool),
                "games": len(lineage_games),
                "x_now": x_of(name, 10**9),
            }
            for part in parts:
                for e in part["evals"]:
                    vs = e.get("versions") or [None, None]
                    e["x"] = (x_of(part["name"], vs[0]) + x_of(part["name"], vs[1])) / 2
                for u in part["updates"]:
                    u["x"] = x_of(part["name"], u.get("version"))
            events = self._annotate_events(parts)
            for e in events:
                e["x"] = x_of(e["run"], e.get("version"))
            marks = sorted(
                [(u["t"], u["x"]) for p in parts for u in p["updates"] if u.get("t")]
                + [(e["t"], e["x"]) for e in events if e.get("t")]
            )
            t_first = parts[0]["t0"]
            notes = []
            for n in self.notes():
                ts = n.get("ts")
                if (
                    not isinstance(ts, (int, float))
                    or ts < t_first
                    or (n.get("run") and n["run"] not in chain)
                ):
                    continue
                xs = [x for t, x in marks if t <= ts]
                notes.append({**n, "x": xs[-1] if xs else 0.0})
            failures = stats.failure_digest(self.outcomes(name)[-failures_n:])
            sl = games[-window:] if window > 0 else games
            if in_jackdaw and games:
                sl = stats.evaluations(games)[-1]
            n, k = len(sl), sum(1 for g in sl if g["won"])
            lo, hi = wilson(k, n)
            versions = [g["version"] for g in sl if isinstance(g.get("version"), int)]
            headline = {
                "games": n,
                "wins": k,
                "win_rate": k / n if n else None,
                "ci95": [lo, hi],
                "versions": [min(versions), max(versions)] if versions else None,
                "window": window,
                "total_games": len(games),
            }
            losses = [g for g in sl if not g["won"]]
            ends = {str(a): 0 for a in range(1, 9)}
            for g in losses:
                if isinstance(g.get("ante"), int):
                    ends[str(min(max(g["ante"], 1), 8))] += 1
            ends["won"] = k
            blinds = Counter(g["blind"] for g in losses if g.get("blind")).most_common(
                8
            )
            base = (
                {
                    "label": "Baseline",
                    "win_rate": baseline,
                    "games": None,
                    "source": "--baseline",
                }
                if baseline is not None
                # recorded in Balatro: no yardstick for wins in jackdaw
                else None
                if in_jackdaw
                else self.baseline(cfg.get("deck"), cfg.get("stake"))
            )
            log = [
                ln[:240]
                for ln in _tail_lines(self._run_dir(name) / "train.log", 400)
                if not ln.startswith(("UPDATE ", "EVAL "))
            ][-LOG_LINES:]
            return {
                "name": name,
                "now": time.time(),
                "deck": cfg.get("deck"),
                "stake": cfg.get("stake"),
                "config": {
                    k: cfg.get(k)
                    for k in (
                        "init",
                        "ref",
                        "instances",
                        "phases",
                        "experiment",
                        *HPARAMS,
                    )
                    if k in cfg
                },
                "lineage": chain,
                "boundaries": [
                    {"run": p["name"], "t": p["t0"], "x": x_of(p["name"], 0)}
                    for p in parts[1:]
                ],
                "status": self.status(name),
                "version": (me["updates"][-1]["version"] if me["updates"] else 0),
                "headline": headline,
                "latest_window": me["evals"][-1] if me["evals"] else None,
                "goal": goal,
                "baseline": base,
                "evals": [e for p in parts for e in p["evals"]],
                "updates": [u for p in parts for u in p["updates"]],
                "events": events,
                "notes": notes,
                "learning": learning,
                "critic": stats.calibration(calib[-CALIB_UPDATES:]),
                "failures": failures,
                "probes": self.probes(name),
                "engine": cfg.get("engine", Engine.BALATRO),
                "ends": ends,
                "death_blinds": blinds,
                "recent_games": games[-RECENT_GAMES:],
                "log": log,
            }


def _slim_summary_eval(s: dict) -> dict:
    return {
        k: s.get(k)
        for k in (
            "name",
            "games",
            "wins",
            "win_rate",
            "ci95",
            "mean_ante",
            "versions",
            "hours",
            "time",
            "ts",
            "infra_failures_total",
        )
    }
