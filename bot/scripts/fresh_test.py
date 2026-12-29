"""Fresh-seed test of three bots: ppo3 v43, ppo4 pilot C v40 and the one-seed run's v356.

    uv run python scripts/fresh_test.py check     # looks only: finds the weights, shows the seeds are unseen
    uv run python scripts/fresh_test.py go        # check, one warm-up game per bot, then the test in the background
    uv run python scripts/fresh_test.py status    # games finished per bot
    uv run python scripts/fresh_test.py stop      # clean stop; `go` again plays only the games left
    uv run python scripts/fresh_test.py result    # the comparison, once every game is in

Unseeded formulation (ADR 0001): greedy policies that never see the seed, on seeds nobody has played.
Every bot plays the same seeds (seedsets/fresh1.txt, CHECKERED / WHITE) at the same time, 4 instances
each, through evaluate.py `--seeds file:`.

Pre-registered, before any result:
- `--games` seeds per bot: 500 unless the first `go` says 1000. Locked after it, with the code.
- Main question: does one-seed v356 beat pilot C v40? "Beats" = more wins and exact paired p < 0.05.
  Otherwise the one-seed curriculum stays paused. The comparisons with ppo3 v43 are secondary.
- A seed on which a bot has 3 infra failures (no result, not a loss) is stuck, and is left out for all
  three. The verdict must also hold with each stuck game counted as that bot's loss; if it doesn't, the
  test is not settled. Over 2% stuck seeds for a bot stops the test: the setup is broken, not the seeds.
- `status` and `result` show no wins until every game is in. evaluate.py's own logs do: don't look.

`go` needs the machine to itself (12 instances, all cores): the planner has a time budget, so other
work costs strength as well as speed. It refuses to start beside other work, but nothing stops other
work from starting later.

Outputs: runs/eval/fresh1_<bot>.jsonl (one line per game), .infra.jsonl (failures), .summary.json;
runs/fresh1/{plan.json,logs/,result.txt}. runs/eval_log.jsonl also gets a line per warm-up and pass.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

UNIT = "bb-fresh1"  # the systemd user service `go` starts
TEST = "fresh1"
# drawn once by `python -m balatro_rl.seeds --new`; never redrawn or edited (seeds.py)
SEED_FILE = ROOT / "seedsets" / f"{TEST}.txt"
# name -> (label, version, port base, where the weights are; None = search)
BOTS = {
    "ppo3v43": ("ppo3 v43", 43, 14000, "rl/ppo3/policy_v43.npz"),
    "pilotCv40": ("pilot C v40", 40, 16000, "rl/ppo4pilotC/policy_v40.npz"),
    "oneseedv356": ("one-seed v356", 356, 18000, None),
}
COPIES = 4  # per bot; 12 in all, one per CPU core, as in training
BUSY_UNITS = ("bb-oneseedA", "bb-xfer-controls")
BUSY_PROCS = r"scripts/(train|evaluate|distill_wide)\.py"
BUSY_CORES = 0.6  # another process using this much of one core for a few seconds is other work
MIN_FREE_GB = 10.0  # 12 instances at ~450 MB plus their workers take about 8
SEED_TRIES = 3  # infra failures after which a seed is stuck for a bot (pre-registered)
MAX_STUCK = 0.02  # more stuck seeds than this for one bot: the setup is broken (pre-registered)
RESTARTS = 3  # times in a row a bot's evaluation may end without a new game


def die(msg: str) -> None:
    raise SystemExit("STOPPED: " + msg)


def run_name(bot: str) -> str:
    return f"{TEST}_{bot}"


# ---------------------------------------------------------------- finding things


def seed_list() -> list[str]:
    from balatro_rl.seeds import ALPHABET, read_seeds

    seeds = read_seeds(SEED_FILE, 1000)
    if len(set(seeds)) != 1000 or any(len(x) != 8 or set(x) - set(ALPHABET) for x in seeds):
        die(f"{SEED_FILE} is damaged")
    return seeds


def git(*a: str) -> str:
    r = subprocess.run(["git", "-C", str(ROOT), *a], capture_output=True, text=True)
    return r.stdout.rstrip()


def all_bot_dirs() -> list[Path]:
    """bot/ in every worktree of the repository: a run may have logged its seeds in any of them."""
    out = [ROOT]
    for line in git("worktree", "list", "--porcelain").splitlines():
        if line.startswith("worktree "):
            p = Path(line[9:]) / "bot"
            if p.is_dir():
                out.append(p.resolve())
    return list(dict.fromkeys(out))


def runs_dirs() -> list[Path]:
    return list(dict.fromkeys((d / "runs").resolve() for d in all_bot_dirs() if (d / "runs").exists()))


def find_weights(oneseed: str | None) -> dict[str, Path]:
    out = {}
    for name, (label, ver, _, rel) in BOTS.items():
        if name == "oneseedv356" and oneseed:
            hits = [Path(oneseed).expanduser().resolve()]
        elif rel:
            hits = [r / rel for r in runs_dirs()]
        else:
            hits = [p for r in runs_dirs() for p in r.glob(f"rl/*/policy_v{ver}.npz")]
        hits = list(dict.fromkeys(p for p in hits if p.is_file()))
        if len(hits) != 1:
            extra = "" if rel else (
                " Name the file with --oneseed PATH. A trainer keeps its last 3 versions and every 10th, so a run"
                " that went on past v358 no longer has v356."
            )
            near = sorted({str(p.parent) for r in runs_dirs() for p in r.glob("rl/*/policy_v*.npz")})
            die(
                f"{label}: expected one policy_v{ver}.npz, found {len(hits)}: {[str(h) for h in hits]}.{extra}\n"
                "  Folders with weights:\n  " + "\n  ".join(near)
            )
        out[name] = hits[0]
    return out


# ---------------------------------------------------------------- checks


LOAD = """
import json, sys
sys.path.insert(0, "src")
from balatro_rl.policy_net import feat_version_of_state
from balatro_rl.rl_policy import NetPolicy
p = NetPolicy.from_file(sys.argv[1])
assert feat_version_of_state(p.net.W) == p.feat_version, "network shape and feature version differ"
print(json.dumps({"version": (p.net.meta or {}).get("version"), "feat": p.feat_version, "phases": p.phases}))
"""


def check_weights(weights: dict[str, Path]) -> None:
    for name, path in weights.items():
        label, ver, _, _ = BOTS[name]
        r = subprocess.run([sys.executable, "-c", LOAD, str(path)], cwd=ROOT, capture_output=True, text=True)
        if r.returncode:
            die(f"{label} does not load with this checkout:\n{r.stderr[-800:]}")
        m = json.loads(r.stdout)
        if m["version"] != ver:
            die(f"{path} says it is version {m['version']}, not {ver}")
        cfg = {}
        if (path.parent / "config.json").exists():
            cfg = json.loads((path.parent / "config.json").read_text())
        print(f"  {label}: {path}\n    feature version {m['feat']}, decides {', '.join(m['phases'])}")
        print(f"    started from {cfg.get('init', 'unknown')}")
        for key, want in (("deck", "CHECKERED"), ("stake", "WHITE")):
            if cfg.get(key, want) != want:
                die(f"{label} was trained on {key} {cfg[key]}, not {want}")
        if cfg.get("shop_cfg"):
            die(f"{label} was trained with shop settings {cfg['shop_cfg']}; this test uses the defaults. Decide first.")


def own_records() -> set[Path]:
    """This test's own files, which hold its seeds once it has started from this checkout."""
    if not plan_path().exists():
        return set()
    runs = ROOT / "runs"
    own = [*(runs / TEST).rglob("*"), *(runs / "eval").glob(f"{TEST}_*"), *(runs / "logs").glob(f"{TEST}_*")]
    return {p.resolve() for p in own}


def check_seeds() -> None:
    dirs = all_bot_dirs()
    places = [*runs_dirs(), *(p for d in dirs for p in (d / "data", d / "dev_seeds.txt", d / "seedsets") if p.exists())]
    print("  looking for the 1,000 seeds in every record under:\n    " + "\n    ".join(map(str, places)))
    # decision logs never hold seeds; -a reads files a crash left with NUL bytes; -R follows links
    r = subprocess.run(
        ["grep", "-RalwF", "-f", "-", "--exclude-dir=decisions", "--exclude=*.pt", "--exclude=*.npz",
         "--exclude=*.zst", *map(str, places)],
        input="\n".join(seed_list()) + "\n", capture_output=True, text=True,
    )  # fmt: skip
    lists = {(d / "seedsets" / SEED_FILE.name).resolve() for d in dirs} | {SEED_FILE.resolve()}
    known = lists | own_records()
    hits = sorted({h for h in r.stdout.splitlines() if Path(h).resolve() not in known})
    if hits:
        die("some of these seeds were already played or listed here:\n  " + "\n  ".join(hits[:20]))
    harmless = ("recursive directory loop", "No such file or directory")  # links, seen elsewhere or dangling
    errors = [e for e in r.stderr.splitlines() if not e.endswith(harmless)]
    if r.returncode not in (0, 1) and errors:
        die("could not search every record:\n  " + "\n  ".join(errors[:10]))
    print("  none has been seen")


def family() -> set[int]:
    """This script and the shells above it."""
    mine, pid = set(), os.getpid()
    while pid > 1:
        mine.add(pid)
        pid = int(re.search(r"PPid:\s+(\d+)", Path(f"/proc/{pid}/status").read_text()).group(1))
    return mine


def cpu_seconds() -> dict[int, float]:
    out = {}
    for p in Path("/proc").glob("[0-9]*"):
        try:
            f = (p / "stat").read_text().rsplit(")", 1)[1].split()
        except OSError:
            continue  # it ended meanwhile
        out[int(p.name)] = (int(f[11]) + int(f[12])) / os.sysconf("SC_CLK_TCK")
    return out


def cmdline(pid: int) -> str:
    try:
        return Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace")[:110]
    except OSError:
        return "?"


def busy(sample: float = 5.0) -> list[str]:
    out = []
    for u in (*BUSY_UNITS, UNIT):
        if active(u):
            out.append(f"service {u}")
    mine = family()
    r = subprocess.run(["pgrep", "-f", BUSY_PROCS], capture_output=True, text=True)
    named = {int(x) for x in r.stdout.split()} - mine
    t0, before = time.monotonic(), cpu_seconds()
    time.sleep(sample)
    after, dt = cpu_seconds(), time.monotonic() - t0
    for pid in sorted(named | set(after)):
        share = (after.get(pid, 0) - before.get(pid, 0)) / dt
        if pid not in mine and (pid in named or share >= BUSY_CORES):
            out.append(f"{pid} ({share:.0%} of a core): {cmdline(pid)}")
    return out


def active(unit: str) -> bool:
    r = subprocess.run(["systemctl", "--user", "is-active", unit], capture_output=True, text=True)
    return r.stdout.strip() in ("active", "activating", "deactivating")


def fingerprint(weights: dict[str, Path]) -> dict[str, str]:
    """Hashes of what decides how the games go: the bot's code, the runtime's Lua mod, the weights."""
    from balatro_rl.pool import RUNTIME

    def digest(files) -> str:
        h = hashlib.sha256()
        for f in sorted(files):
            h.update(f.name.encode() + b"\0" + f.read_bytes())
        return h.hexdigest()[:16]

    mod = (RUNTIME / "mods/balatrobot").resolve()
    return {
        "bot code": digest([*(ROOT / "src").rglob("*.py"), ROOT / "scripts/evaluate.py"]),
        "game mod": digest([*mod.glob("*.lua"), *(mod / "src/lua").rglob("*.lua")]),
        **{BOTS[n][0]: digest([p]) for n, p in weights.items()},
    }


def mem_gb() -> float:
    m = re.search(r"MemAvailable:\s+(\d+)", Path("/proc/meminfo").read_text())
    return int(m.group(1)) / 1e6 if m else 0.0


def check(a) -> dict[str, Path]:
    if not (ROOT / "runs").exists():
        die(f"no {ROOT}/runs. In a new worktree, link it to the main checkout's bot/runs first")
    print(f"checkout: {ROOT}\n  {git('log', '-1', '--format=%h %s')} [{git('branch', '--show-current')}]")
    dirty = git("status", "--porcelain", "--untracked-files=no", ".")
    if dirty:
        print("  uncommitted changes here (used by all three bots alike):\n    " + dirty.replace("\n", "\n    "))
    print("bots:")
    weights = find_weights(a.oneseed)
    check_weights(weights)
    print("seeds:")
    check_seeds()
    print(f"computer: {os.cpu_count()} CPU threads, {mem_gb():.0f} GB memory free")
    b = busy()
    print("  nothing else heavy is running" if not b else "  STILL RUNNING:\n    " + "\n    ".join(b))
    return weights


# ---------------------------------------------------------------- playing


def plan_path() -> Path:
    return ROOT / "runs" / TEST / "plan.json"


def load_plan() -> dict:
    p = plan_path()
    return json.loads(p.read_text()) if p.exists() else die("the test has not been started here")


def records(path: Path) -> list[dict]:
    out = []
    for line in path.read_text().splitlines() if path.exists() else ():
        try:
            out.append(json.loads(line))
        except ValueError:
            pass  # a line cut short by a crash: that seed is played again
    return out


def eval_file(bot: str, ext: str = "jsonl") -> Path:
    return ROOT / "runs/eval" / f"{run_name(bot)}.{ext}"


def games_of(bot: str, seeds: list[str]) -> dict[str, dict]:
    """seed -> its first record from this test's settings."""
    out: dict[str, dict] = {}
    want = set(seeds)
    for r in records(eval_file(bot)):
        ours = (r.get("deck"), r.get("stake"), r.get("policy")) == ("CHECKERED", "WHITE", "net")
        if ours and r.get("seed") in want and not r.get("infra"):
            out.setdefault(r["seed"], r)
    return out


def failures_of(bot: str) -> Counter:
    return Counter(r.get("seed") for r in records(eval_file(bot, "infra.jsonl")))


def progress(bot: str, seeds: list[str]) -> tuple[dict[str, dict], list[str], list[str]]:
    """(results by seed, stuck seeds, seeds left to play)"""
    done, failed = games_of(bot, seeds), failures_of(bot)
    stuck = [s for s in seeds if s not in done and failed[s] >= SEED_TRIES]
    return done, stuck, [s for s in seeds if s not in done and s not in stuck]


def eval_cmd(policy: str, name: str, games: int, copies: int, port: int, seeds: str) -> list[str]:
    return [sys.executable, "scripts/evaluate.py", "--policy", f"net:{policy}", "--games", str(games),
            "--instances", str(copies), "--deck", "CHECKERED", "--stake", "WHITE", "--seeds", seeds,
            "--name", name, "--port-base", str(port), "--seed-tries", str(SEED_TRIES),
            "--note", f"{TEST}: three bots, same fresh seeds"]  # fmt: skip


class Arm:
    """One bot's evaluate.py, with everything it starts."""

    def __init__(self, bot: str):
        self.bot, self.port = bot, BOTS[bot][2]
        self.proc: subprocess.Popen | None = None

    def start(self, cmd: list[str]) -> None:
        logs = ROOT / "runs" / TEST / "logs"
        logs.mkdir(parents=True, exist_ok=True)
        with open(logs / f"{self.bot}.log", "a") as f:
            # own session: Ctrl-C reaches only this script, which then stops the arms cleanly
            self.proc = subprocess.Popen(
                cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT, start_new_session=True,
                env={**os.environ, "OMP_NUM_THREADS": "1"},
            )  # fmt: skip

    def running(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def terminate(self) -> None:
        if self.running():
            self.proc.terminate()

    def sweep(self) -> None:
        """Kill what a crashed evaluate.py left behind: its workers, then their games (own sessions, by port)."""
        if self.proc is not None:
            try:
                os.killpg(self.proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        for p in Path("/proc").glob("[0-9]*"):
            try:
                m = re.search(rb"(?:^|\0)BALATROBOT_PORT=(\d+)", (p / "environ").read_bytes())
                if m and self.port <= int(m.group(1)) < self.port + 250 * COPIES and int(p.name) != os.getpid():
                    os.kill(int(p.name), signal.SIGKILL)
            except OSError:
                pass  # ended meanwhile, or not ours


class Stopper:
    """SIGTERM / Ctrl-C ask every arm to finish cleanly."""

    def __init__(self, arms: list[Arm]):
        self.arms, self.asked = arms, False
        for s in (signal.SIGTERM, signal.SIGINT):
            signal.signal(s, self)

    def __call__(self, *_) -> None:
        self.asked = True
        for a in self.arms:
            a.terminate()

    def sleep(self, seconds: float) -> None:
        end = time.monotonic() + seconds
        while not self.asked and time.monotonic() < end:
            time.sleep(0.2)


def lock_plan(a, weights: dict[str, Path]) -> None:
    """Write the plan at the first go; after it, refuse anything that would mix two tests."""
    p = plan_path()
    now = {"games": a.games or 500, "weights": {k: str(v) for k, v in weights.items()}, "hashes": fingerprint(weights)}
    if p.exists():
        have = json.loads(p.read_text())
        if a.games and a.games != have["games"]:
            die(f"this test was started with {have['games']} seeds per bot, and that is locked")
        changed = [k for k in now["hashes"] if have["hashes"].get(k) != now["hashes"][k]]
        if changed:
            die(f"changed since the test started: {', '.join(changed)}. Put it back, or the games would mix.")
        return
    now |= {"started": time.strftime("%F %T"), "commit": git("rev-parse", "HEAD")}
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(now, indent=1))


def warm_up(weights: dict[str, Path]) -> None:
    name = f"{TEST}_warmup_{time.strftime('%H%M%S')}"
    print("warm-up: one throwaway game per bot on random seeds (a few minutes) ...", flush=True)
    arms = [Arm(n) for n in BOTS]
    stopper = Stopper(arms)
    for arm in arms:
        if not stopper.asked:
            arm.start(eval_cmd(str(weights[arm.bot]), f"{name}_{arm.bot}", 1, 1, arm.port, "random"))
            stopper.sleep(5)
    for arm in arms:
        if arm.proc is not None:
            arm.proc.wait()
        arm.sweep()
    if stopper.asked:
        die("stopped during the warm-up; the test has not started")
    for n in BOTS:
        got = records(ROOT / "runs/eval" / f"{name}_{n}.jsonl")
        if not got:
            die(f"the warm-up game of {BOTS[n][0]} did not finish; see {ROOT}/runs/{TEST}/logs/{n}.log")
        print(f"  {BOTS[n][0]}: played one game in {got[0]['seconds']:.0f} s")


def go(a) -> None:
    weights = check(a)
    if plan_path().exists():
        seeds = seed_list()[: load_plan()["games"]]
        if not any(progress(n, seeds)[2] for n in BOTS):
            die("every game is in already; see `result`")
    b = busy()
    if b:
        die("the test needs the machine to itself. Let these finish or stop them first:\n  " + "\n  ".join(b))
    if mem_gb() < MIN_FREE_GB:
        die(f"only {mem_gb():.0f} GB of memory is free, under {MIN_FREE_GB:.0f}")
    if not shutil.which("systemd-run"):
        die("no systemd-run here")
    (ROOT / "runs/logs").mkdir(exist_ok=True)  # evaluate.py writes crash logs there
    if plan_path().exists():
        lock_plan(a, weights)
    warm_up(weights)
    lock_plan(a, weights)
    subprocess.run(
        ["systemd-run", "--user", "--collect", f"--unit={UNIT}", f"--working-directory={ROOT}",
         "-p", "KillMode=mixed", "-p", "TimeoutStopSec=180", "-p", "OOMPolicy=continue",
         f"--setenv=PATH={os.environ.get('PATH', '')}", sys.executable, str(Path(__file__).resolve()), "_run"],
        check=True,
    )  # fmt: skip
    print("\nStarted. Stay logged in: a logout can end it, and `go` carries on from there. See `status`.")


def run(a) -> None:
    """The background job: keep each bot playing until it has no seeds left."""
    plan = load_plan()
    seeds = seed_list()[: plan["games"]]
    arms = [Arm(n) for n in BOTS]
    stopper = Stopper(arms)
    fruitless = Counter()  # evaluations in a row that ended without a new game
    had = {arm.bot: -1 for arm in arms}
    problem = ""
    while not stopper.asked:
        for arm in arms:
            done, stuck, left = progress(arm.bot, seeds)
            if len(stuck) > MAX_STUCK * len(seeds):
                problem = f"{BOTS[arm.bot][0]} has {len(stuck)} stuck seeds, so the setup is broken"
            if arm.running() or not left or problem or stopper.asked:
                continue
            arm.sweep()
            settled = len(done) + len(stuck)
            fruitless[arm.bot] = fruitless[arm.bot] + 1 if settled == had[arm.bot] else 0
            had[arm.bot] = settled
            if fruitless[arm.bot] >= RESTARTS:
                problem = f"{BOTS[arm.bot][0]} ended {RESTARTS} times in a row without a new game"
                continue
            for f in (eval_file(arm.bot), eval_file(arm.bot, "infra.jsonl")):
                if f.exists() and (raw := f.read_bytes()) and not raw.endswith(b"\n"):
                    f.write_bytes(raw + b"\n")  # a line cut short must not swallow the next one
            todo = ROOT / "runs" / TEST / f"left_{arm.bot}.txt"
            todo.write_text("\n".join(left) + "\n")
            arm.start(eval_cmd(plan["weights"][arm.bot], run_name(arm.bot), len(left), min(COPIES, len(left)),
                               arm.port, f"file:{todo}"))  # fmt: skip
            stopper.sleep(10)  # evaluate.py starts its instances 2 s apart; keep the bots apart too
        if problem:
            stopper()
        elif not any(arm.running() for arm in arms) and not any(progress(n, seeds)[2] for n in BOTS):
            break
        stopper.sleep(5)
    for arm in arms:
        if arm.proc is not None:
            arm.proc.wait()
        arm.sweep()
    (ROOT / "runs" / TEST / "problem.txt").write_text(problem)
    if not any(progress(n, seeds)[2] for n in BOTS) and not problem:
        (ROOT / "runs" / TEST / "result.txt").write_text(report(seeds))


# ---------------------------------------------------------------- results


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    p, d = k / n, 1 + z * z / n
    c, h = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def exact_p(a: int, b: int) -> float:
    """Two-sided exact test on the seeds where exactly one of the two bots won."""
    n = a + b
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(a, b) + 1)) / 2**n) if n else 1.0


def compare(x: dict, y: dict, seeds: list[str]) -> tuple[int, int, float, float, float]:
    a = sum(x[s]["won"] and not y[s]["won"] for s in seeds)
    b = sum(y[s]["won"] and not x[s]["won"] for s in seeds)
    n = len(seeds)
    d = (a - b) / n
    se = math.sqrt(max(0.0, (a + b) / n - d * d) / n)
    return a, b, d, 1.96 * se, exact_p(a, b)


def verdict(g: dict[str, dict], seeds: list[str]) -> str:
    _, _, d, _, p = compare(g["oneseedv356"], g["pilotCv40"], seeds)
    return "no clear difference" if p >= 0.05 else "beat" if d > 0 else "did worse"


def report(seeds: list[str]) -> str:
    parts = {n: progress(n, seeds) for n in BOTS}
    g = {n: parts[n][0] for n in BOTS}
    kept = [s for s in seeds if all(s in g[n] for n in BOTS)]
    out = [f"{len(kept)} fresh seeds played by all three bots (Checkered Deck, White Stake, greedy, seed not seen)", ""]
    for n, (label, *_) in BOTS.items():
        w = sum(g[n][s]["won"] for s in kept)
        lo, hi = wilson(w, len(kept))
        out.append(f"{label:14s} {w:4d} wins  {w / len(kept):6.1%}  (95% interval {lo:.1%} to {hi:.1%})")
        summary = {"name": run_name(n), "games": len(kept), "wins": w, "win_rate": round(w / len(kept), 4),
                   "ci95": [round(lo, 4), round(hi, 4)], "seeds": SEED_FILE.name, "note": "whole test, all passes"}  # fmt: skip
        eval_file(n, "summary.json").write_text(json.dumps(summary, indent=1))
    out.append("")
    for x, y, tag in (("oneseedv356", "pilotCv40", "MAIN"), ("oneseedv356", "ppo3v43", "also"),
                      ("pilotCv40", "ppo3v43", "also")):  # fmt: skip
        a, b, d, ci, p = compare(g[x], g[y], kept)
        out.append(f"{tag}: {BOTS[x][0]} minus {BOTS[y][0]}: {100 * d:+.1f} points "
                   f"(95% {100 * (d - ci):+.1f} to {100 * (d + ci):+.1f}); won alone {a} vs {b}, p = {p:.3g}")  # fmt: skip
    out.append("")
    for n, (label, *_) in BOTS.items():
        out.append(f"{label}: {sum(failures_of(n).values())} infra failures, {len(parts[n][1])} stuck seeds")
    v = verdict(g, kept)
    # the same comparison with every stuck game counted as that bot's loss
    v_loss = verdict({n: {**{s: {"won": False} for s in parts[n][1]}, **g[n]} for n in BOTS}, seeds)
    says = {
        "beat": "the one-seed run beat pilot C on fresh seeds",
        "did worse": "the one-seed run did worse than pilot C, so the curriculum stays paused",
        "no clear difference": "no clear difference from pilot C, so the curriculum stays paused",
    }[v]
    if v != v_loss:
        says = f"not settled ('{v}' without the stuck seeds, '{v_loss}' with them as losses), so it stays paused"
    return "\n".join([*out, "", "By the rule fixed beforehand: " + says + "."]) + "\n"


def status(a) -> None:
    seeds = seed_list()[: load_plan()["games"]]
    print("running" if active(UNIT) else "not running")
    for n, (label, *_) in BOTS.items():
        done, stuck, left = progress(n, seeds)
        print(f"  {label}: {len(done)} of {len(seeds)} games, {len(left)} left, {len(stuck)} stuck")
    p = ROOT / "runs" / TEST / "problem.txt"
    if p.exists() and p.read_text():
        print(f"  it stopped itself: {p.read_text()}. See {ROOT}/runs/{TEST}/logs (they show wins)")


def result(a) -> None:
    seeds = seed_list()[: load_plan()["games"]]
    if any(progress(n, seeds)[2] for n in BOTS):
        die("not every game is in yet (see `status`). Results wait until then, so an early look can't sway the test.")
    print(report(seeds))


def stop(a) -> None:
    if active(UNIT):
        subprocess.run(["systemctl", "--user", "stop", UNIT], check=True)
        print("stopped; `go` plays the games left")
    else:
        print("not running")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("check", "go", "status", "stop", "result", "_run"))
    ap.add_argument("--games", type=int, choices=(500, 1000), help="seeds per bot, fixed at the first go (default 500)")
    ap.add_argument("--oneseed", help="the one-seed run's policy_v356.npz, if it isn't found")
    a = ap.parse_args()
    {"check": check, "go": go, "stop": stop, "status": status, "result": result, "_run": run}[a.cmd](a)


if __name__ == "__main__":
    main()
