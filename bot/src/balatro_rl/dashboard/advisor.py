"""Reasoning rounds: an LLM (via OpenRouter) reads the run's learning status and most common failure cases and
proposes changes to the curriculum and the learning process. Proposals only; nothing is applied automatically.

Key: OPENROUTER_API_KEY in the environment of the dashboard process, or in bot/.env (gitignored). Rounds run
one at a time on a background thread, on request (control panel) or automatically every N finished games while
the run is training (off by default: each round costs money). Results: runs/rl/<name>/insights.jsonl.
Settings: runs/rl/<name>/advisor.json {"auto", "every", "model"}.
"""

from __future__ import annotations

import json
import os
import queue
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from pathlib import Path

from .data import JsonlTail, RunStore, _read_json

URL = "https://openrouter.ai/api/v1/chat/completions"
DEFAULT_MODEL = os.environ.get("OPENROUTER_MODEL", "anthropic/claude-opus-5.5")
DEFAULT_EVERY = 400  # finished games between automatic rounds
LIVE = ("running", "stalled", "stopping")
Post = Callable[
    [str, dict, dict, float], dict
]  # (url, headers, body, timeout) -> response JSON

SYSTEM = """You are a reinforcement-learning research advisor for an agent that learns to play Balatro (a \
poker-themed roguelike deck-builder). You read the training status and the agent's most common failure cases \
and propose concrete changes to the curriculum and the learning process that this team can implement. Tie every \
claim to the numbers given; say when the data cannot distinguish an effect from noise; prefer changes that \
address the largest failure buckets; do not repeat proposals already tried (listed under changes and previous \
rounds) unless the data says they deserve another look and you say why."""

SETUP = """Setup:
- Game: Balatro, {deck} deck, {stake} stake. A run (one game) is won by clearing ante 8 (its boss blind). \
Each ante has a small blind, a big blind and a boss blind with a special rule; the score needed grows each ante.
- Agent: a PPO policy network decides the shop (buy / sell / reroll / leave), booster pack picks and blind \
select / skip (phases: {phases}). A heuristic expert generates the candidate actions it chooses from \
(n_build={n_build} candidate builds, planning budget {budget}s) and a planner plays and discards the hands; \
the network does not control hand play.
- Learning: the network was initialized by behaviour cloning of the expert; PPO with clipped objective, GAE \
(gamma=1, lambda={lam}), a KL penalty to the frozen BC policy (kl_bc={kl_bc}), entropy bonus {ent}, \
lr {lr}, {epochs} epochs, {games_per_update} games per update, reward +1 for a win and 0 otherwise \
(potential shaping coefficient {shaping}). {instances} parallel game instances.
- Evaluation: every {eval_every}th game per actor is played greedily on a fresh random seed and never trained \
on; 60-game windows are pooled for the learning curve. The heuristic expert alone wins {baseline}.
- Control panel available to the team: change the number of actors; queue specific seeds, n games each, as \
greedy probe games (never trained on) or as extra training games (hand-picked hard cases); watch a game; log \
procedure changes."""

FORMAT = """Answer in Markdown, at most 900 words, exactly in this shape:

TL;DR: <one sentence>

## Diagnosis
- 3-5 bullets; each names a failure bucket, its size, and the most likely cause in the agent's decisions.

## Proposals
1. **<title>** [curriculum | reward | features | candidates | hyperparameters | evaluation] - what to \
change; which failure it targets; expected effect; how to measure it on the dashboard; effort S/M/L.
(3-6 proposals, most promising first)

## Probes to run next
- 2-4 concrete experiments with the control panel (which seeds / how many games / what to compare)."""


def load_key(bot_dir: Path) -> str | None:
    key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if key:
        return key
    try:
        for line in (bot_dir / ".env").read_text().splitlines():
            k, sep, v = line.strip().partition("=")
            if (
                sep
                and k.strip().removeprefix("export ").strip() == "OPENROUTER_API_KEY"
            ):
                return v.strip().strip("'\"") or None
    except OSError:
        pass
    return None


def _http_post(url: str, headers: dict, body: dict, timeout: float) -> dict:
    req = urllib.request.Request(
        url, data=json.dumps(body).encode(), headers=headers, method="POST"
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def _pct(v) -> str:
    return f"{v * 100:.1f}%" if isinstance(v, (int, float)) else "n/a"


def build_prompt(snap: dict, rounds: list[dict]) -> str:
    """The user message of a round: setup, learning status, changes, failure digest, probes, earlier rounds."""
    c = snap.get("config") or {}
    base = snap.get("baseline") or {}
    phases = ", ".join(c.get("phases") or [])
    setup = SETUP.format(
        deck=snap.get("deck"),
        stake=snap.get("stake"),
        phases=phases,
        n_build=c.get("n_build", "?"),
        budget=c.get("budget", "?"),
        lam=c.get("lam"),
        kl_bc=c.get("kl_bc"),
        ent=c.get("ent"),
        lr=c.get("lr"),
        epochs=c.get("epochs"),
        games_per_update=c.get("games_per_update"),
        shaping=c.get("shaping", 0),
        instances=c.get("instances"),
        eval_every=c.get("eval_every", 4),
        baseline=f"{_pct(base.get('win_rate'))} ({base.get('games')} games)"
        if base
        else "n/a",
    )
    L = snap.get("learning") or {}
    hl = snap.get("headline") or {}
    cmp_ = L.get("compare") or {}
    status = [
        f"Run {snap.get('name')} (lineage {' -> '.join(snap.get('lineage') or [])}), policy v{snap.get('version')}, "
        f"{int(L.get('x_now') or 0)} training games across the lineage, {L.get('games')} greedy eval games.",
        f"Headline: {hl.get('wins')}/{hl.get('games')} greedy wins = {_pct(hl.get('win_rate'))} "
        f"(95% CI {_pct((hl.get('ci95') or [None])[0])}-{_pct((hl.get('ci95') or [None, None])[1])}).",
        f"Trend (whole lineage): {(L.get('verdict') or {}).get('text')}",
        f"Trend (this run): {(L.get('verdict_run') or {}).get('text')}",
    ]
    if cmp_:
        status.append(
            f"First {cmp_['k']} vs last {cmp_['k']} greedy games: {_pct(cmp_['first'])} -> {_pct(cmp_['last'])} "
            f"(difference {cmp_['diff'] * 100:+.1f} points, 95% CI {cmp_['lo'] * 100:+.1f} to {cmp_['hi'] * 100:+.1f})."
        )
    changes = []
    for e in snap.get("events") or []:
        if e.get("major"):
            ch = ", ".join(f"{k} {a} -> {b}" for k, a, b in e.get("changes") or [])
            changes.append(
                f"- {e.get('label')} at {int(e.get('x') or 0)} training games{': ' + ch if ch else ''}"
            )
    for n in snap.get("notes") or []:
        changes.append(
            f"- [{n.get('kind', 'note')}] {n.get('title')}{': ' + n['detail'] if n.get('detail') else ''} "
            f"(at {int(n.get('x') or 0)} training games)"
        )
    f = snap.get("failures") or {}
    probes = snap.get("probes") or []
    earlier = []
    for r in rounds[-2:]:
        if r.get("state") == "done" and r.get("text"):
            lines = [
                ln
                for ln in r["text"].splitlines()
                if ln.startswith(("TL;DR", "1.", "2.", "3.", "4.", "5.", "6."))
            ]
            earlier.append(
                f"Round {time.strftime('%Y-%m-%d %H:%M', time.localtime(r.get('ts', 0)))}:\n"
                + "\n".join(lines[:7])
            )
    parts = [
        setup,
        "Learning status:\n" + "\n".join(f"- {s}" for s in status),
        "Changes so far (hyperparameters, code, logged procedure changes):\n"
        + ("\n".join(changes) or "- none logged"),
        "Failure digest over the run's last finished games (training + greedy). frac = share of the blind's score "
        "reached at death. Jokers are those held at the end of the game, so wins (longer games) hold more: joker "
        "lift is correlation, not cause.\n"
        + json.dumps(f, separators=(",", ":"), default=str),
    ]
    if probes:
        parts.append(
            "Recent requested-seed games:\n"
            + json.dumps(probes[-20:], separators=(",", ":"), default=str)
        )
    if earlier:
        parts.append(
            "Previous rounds (do not repeat without a reason):\n" + "\n\n".join(earlier)
        )
    parts.append(FORMAT)
    return "\n\n".join(parts)


class Advisor:
    def __init__(
        self,
        store: RunStore,
        bot_dir: Path | None = None,
        post: Post | None = None,
        autostart: bool = True,
    ):
        self.store = store
        self.bot = Path(bot_dir) if bot_dir else store.root.parent
        self.post = post or _http_post
        self.q: queue.Queue = queue.Queue()
        self.lock = threading.Lock()
        self.pending: dict[
            str, dict
        ] = {}  # run -> {"state": queued|running, "ts", "trigger"}
        self.tails: dict[str, JsonlTail] = {}
        self.thread: threading.Thread | None = None
        if autostart:
            self.start()

    # -- files -----------------------------------------------------------------------------------

    def _dir(self, name: str) -> Path:
        return self.store.root / "rl" / name

    def settings(self, name: str) -> dict:
        s = _read_json(self._dir(name) / "advisor.json") or {}
        return {
            "auto": bool(s.get("auto", False)),
            "every": int(s.get("every") or DEFAULT_EVERY),
            "model": str(s.get("model") or DEFAULT_MODEL),
        }

    def save_settings(self, name: str, auto=None, every=None, model=None) -> dict:
        s = self.settings(name)
        if auto is not None:
            s["auto"] = bool(auto)
        if every is not None:
            s["every"] = max(60, min(int(every), 100_000))
        if model is not None:
            m = str(model).strip()
            if not m or len(m) > 120 or any(ch.isspace() for ch in m):
                raise ValueError(
                    "model must be an OpenRouter model id such as anthropic/claude-opus-5.5"
                )
            s["model"] = m
        tmp = self._dir(name) / "advisor.json.tmp"
        tmp.write_text(json.dumps(s))
        tmp.replace(self._dir(name) / "advisor.json")
        return s

    def rounds(self, name: str) -> list[dict]:
        t = self.tails.get(name)
        if t is None:
            t = self.tails[name] = JsonlTail(self._dir(name) / "insights.jsonl")
        return t.read()

    # -- requests ----------------------------------------------------------------------------------

    def configured(self) -> bool:
        return load_key(self.bot) is not None

    def request(self, name: str, trigger: str = "manual") -> dict:
        if not self.configured():
            raise ValueError(
                "no OpenRouter key: set OPENROUTER_API_KEY for the dashboard process or in bot/.env"
            )
        with self.lock:
            if name in self.pending:
                raise RuntimeError("a round for this run is already queued or running")
            self.pending[name] = {
                "state": "queued",
                "ts": time.time(),
                "trigger": trigger,
            }
        self.q.put((name, trigger))
        return self.status(name)

    def status(self, name: str) -> dict:
        s = self.settings(name)
        rounds = self.rounds(name)
        total = len(self.store.outcomes(name))
        last = next((r for r in reversed(rounds) if r.get("state") == "done"), None)
        with self.lock:
            pend = dict(self.pending[name]) if name in self.pending else None
        return {
            "configured": self.configured(),
            **s,
            "pending": pend,
            "games_total": total,
            "games_since": total - (last or {}).get("games_total", 0),
            "rounds": [
                {k: v for k, v in r.items() if k != "prompt"}
                | {"has_prompt": bool(r.get("prompt"))}
                for r in rounds[-10:]
            ][::-1],
        }

    def prompt_of(self, name: str, rid: str) -> str | None:
        return next(
            (r.get("prompt") for r in self.rounds(name) if r.get("id") == rid), None
        )

    # -- worker ----------------------------------------------------------------------------------------

    def start(self) -> None:
        if self.thread is None:
            self.thread = threading.Thread(
                target=self._loop, name="advisor", daemon=True
            )
            self.thread.start()

    def _loop(self) -> None:
        last_auto = 0.0
        while True:
            try:
                name, trigger = self.q.get(timeout=30)
            except queue.Empty:
                if time.time() - last_auto >= 60:
                    last_auto = time.time()
                    self._auto()
                continue
            try:
                self.run_round(name, trigger)
            finally:
                with self.lock:
                    self.pending.pop(name, None)

    def _auto(self) -> None:
        if not self.configured():
            return
        for name in self.store.names():
            try:
                s = self.settings(name)
                if not s["auto"] or self.store.status(name).get("state") not in LIVE:
                    continue
                st = self.status(name)
                if st["games_since"] >= s["every"] and not st["pending"]:
                    self.request(name, "auto")
            except Exception:  # noqa: BLE001 - one run's bad file must not stop the loop
                continue

    def run_round(self, name: str, trigger: str = "manual") -> dict:
        """One reasoning round (blocking): build the prompt, call OpenRouter, append the result."""
        with self.lock:
            if name in self.pending:
                self.pending[name]["state"] = "running"
        s = self.settings(name)
        t0 = time.time()
        rec: dict = {
            "id": f"r{int(t0 * 1000)}",
            "run": name,
            "ts": round(t0, 1),
            "trigger": trigger,
            "model": s["model"],
        }
        try:
            snap = self.store.snapshot(name)
            prompt = build_prompt(snap, self.rounds(name))
            rec.update(
                prompt=prompt,
                games_total=len(self.store.outcomes(name)),
                version=snap.get("version"),
                verdict=(snap.get("learning") or {}).get("verdict", {}).get("text"),
            )
            key = load_key(self.bot)
            if not key:
                raise ValueError("no OpenRouter key")
            headers = {
                "Authorization": f"Bearer {key}",
                "Content-Type": "application/json",
                "X-Title": "balatrobot training dashboard",
            }
            body = {
                "model": s["model"],
                "max_tokens": 12000,
                "usage": {"include": True},
                "reasoning": {"effort": "high"},
                "messages": [
                    {"role": "system", "content": SYSTEM},
                    {"role": "user", "content": prompt},
                ],
            }
            try:
                resp = self.post(URL, headers, body, 600.0)
            except urllib.error.HTTPError as e:
                if e.code != 400:
                    raise
                body.pop("reasoning")  # a model without reasoning support
                resp = self.post(URL, headers, body, 600.0)
            if resp.get("error"):
                raise RuntimeError(
                    str(
                        resp["error"].get("message")
                        if isinstance(resp["error"], dict)
                        else resp["error"]
                    )[:400]
                )
            msg = (resp.get("choices") or [{}])[0].get("message") or {}
            text = (msg.get("content") or "").strip()
            if not text:
                raise RuntimeError("empty reply")
            u = resp.get("usage") or {}
            rec.update(
                state="done",
                text=text,
                model=resp.get("model") or s["model"],
                usage={
                    k: u.get(k)
                    for k in ("prompt_tokens", "completion_tokens", "cost")
                    if k in u
                },
            )
        except urllib.error.HTTPError as e:
            try:
                detail = json.loads(e.read()).get("error", {}).get("message", "")
            except Exception:  # noqa: BLE001
                detail = ""
            rec.update(state="error", error=f"OpenRouter HTTP {e.code}: {detail}"[:400])
        except Exception as e:  # noqa: BLE001 - a failed round is recorded, not raised
            rec.update(state="error", error=f"{type(e).__name__}: {e}"[:400])
        rec["seconds"] = round(time.time() - t0, 1)
        with open(self._dir(name) / "insights.jsonl", "a") as fh:
            fh.write(json.dumps(rec) + "\n")
        return rec
