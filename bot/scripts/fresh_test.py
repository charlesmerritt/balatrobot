"""Fresh-seed test of three bots: ppo3 v43, ppo4 pilot C v40 and the one-seed run's v356.

    uv run python scripts/fresh_test.py check     # looks only: finds the weights, shows the seeds are unseen
    uv run python scripts/fresh_test.py go        # check, one warm-up game per bot, then the test in the background
    uv run python scripts/fresh_test.py status    # games finished per bot (no win counts, so nobody peeks)
    uv run python scripts/fresh_test.py stop      # clean stop; `go` again plays only the games left
    uv run python scripts/fresh_test.py result    # the comparison, once every game is in

Every bot plays the same seeds (seedsets/fresh1.txt, CHECKERED / WHITE, greedy) at the same time,
4 instances each, through evaluate.py `--seeds file:`.

Pre-registered, before any result: --games seeds per bot (500 unless the first `go` says 1000; locked
after it). Main question: does one-seed v356 beat pilot C v40? "Beats" = more wins and exact paired
p < 0.05; otherwise the one-seed curriculum stays paused. The comparisons with ppo3 v43 are secondary.

`go` needs the machine to itself (12 instances, all cores) and refuses to start beside other work.

Outputs: runs/eval/fresh1_<bot>.jsonl (one line per game), runs/fresh1/{plan.json,logs/,result.txt}.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import signal
import subprocess
import sys
import time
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
BUSY_LOAD = 0.35  # share of the cores already busy (1-minute load) that means other work is running
MIN_FREE_GB = 10.0  # 12 instances at ~450 MB plus their workers take about 8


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
            extra = "" if rel else " Name the file with --oneseed PATH."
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
        for key, want in (("deck", "CHECKERED"), ("stake", "WHITE")):
            if cfg.get(key, want) != want:
                die(f"{label} was trained on {key} {cfg[key]}, not {want}")
        if cfg.get("shop_cfg"):
            die(f"{label} was trained with shop settings {cfg['shop_cfg']}; this test uses the defaults. Decide first.")


def check_seeds() -> None:
    seeds = seed_list()
    places = [str(r) for r in runs_dirs()]
    for d in all_bot_dirs():
        places += [str(p) for p in (d / "dev_seeds.txt", d / "seedsets") if p.exists()]
    print("  looking for the 1,000 seeds in every game record under:\n    " + "\n    ".join(places))
    r = subprocess.run(
        ["grep", "-rIlwF", "-f", "-", "--exclude-dir=decisions", f"--exclude-dir={TEST}",
         f"--exclude={TEST}_*", f"--exclude={SEED_FILE.name}", *places],
        input="\n".join(seeds) + "\n", capture_output=True, text=True,
    )  # fmt: skip
    if r.stdout.strip():
        die("some of these seeds were already played or listed here:\n" + r.stdout[:2000])
    if r.returncode != 1 or r.stderr.strip():
        die("could not search every record:\n" + r.stderr[:1000])
    print("  none has been seen")


def busy() -> list[str]:
    out = []
    for u in (*BUSY_UNITS, UNIT):
        r = subprocess.run(["systemctl", "--user", "is-active", u], capture_output=True, text=True)
        if r.stdout.strip() in ("active", "activating", "deactivating"):
            out.append(f"service {u} is {r.stdout.strip()}")
    r = subprocess.run(["pgrep", "-af", BUSY_PROCS], capture_output=True, text=True)
    mine, pid = set(), os.getpid()  # this script and the shells above it are not "something else"
    while pid > 1:
        mine.add(str(pid))
        pid = int(re.search(r"PPid:\s+(\d+)", Path(f"/proc/{pid}/status").read_text()).group(1))
    load = os.getloadavg()[0] / (os.cpu_count() or 1)
    if load > BUSY_LOAD:
        out.append(f"the cores are {load:.0%} busy (1-minute load; after a stop, wait a minute)")
    return out + [x[:110] for x in r.stdout.splitlines() if x.split()[0] not in mine]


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


def games_of(bot_name: str, seeds: list[str]) -> dict[str, dict]:
    """seed -> its first record. A seed that has a result is never played again."""
    out: dict[str, dict] = {}
    want = set(seeds)
    p = ROOT / "runs/eval" / f"{run_name(bot_name)}.jsonl"
    if p.exists():
        for line in p.read_text().splitlines():
            try:
                r = json.loads(line)
            except ValueError:
                continue  # a line cut short by a crash: that seed is played again
            if r.get("seed") in want and not r.get("infra"):
                out.setdefault(r["seed"], r)
    return out


def eval_cmd(policy: str, name: str, games: int, copies: int, port: int, seeds: str) -> list[str]:
    return [sys.executable, "scripts/evaluate.py", "--policy", f"net:{policy}", "--games", str(games),
            "--instances", str(copies), "--deck", "CHECKERED", "--stake", "WHITE", "--seeds", seeds,
            "--name", name, "--port-base", str(port), "--note", f"{TEST}: three bots, same fresh seeds"]  # fmt: skip


def play(cmds: dict[str, list[str]], logs: Path) -> dict[str, int]:
    """Run the evaluations side by side; a stop signal is passed on and waited for."""
    logs.mkdir(parents=True, exist_ok=True)
    procs: dict[str, subprocess.Popen] = {}
    stopping = False

    def stop(*_) -> None:
        nonlocal stopping
        stopping = True
        for p in procs.values():
            if p.poll() is None:
                p.terminate()

    old = {s: signal.signal(s, stop) for s in (signal.SIGTERM, signal.SIGINT)}
    try:
        for n, cmd in cmds.items():
            if stopping:
                break
            with open(logs / f"{n}.log", "a") as f:
                # own session: Ctrl-C reaches only this script, which then stops them cleanly
                procs[n] = subprocess.Popen(cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT, start_new_session=True)
            for _ in range(10):  # evaluate.py starts its game copies 2 s apart; keep the bots apart too
                if not stopping:
                    time.sleep(1)
        codes = {n: p.wait() for n, p in procs.items()}
    finally:
        for s, h in old.items():
            signal.signal(s, h)
    if stopping:
        codes["stopped"] = 1
    return codes


def go(a) -> None:
    weights = check(a)
    b = busy()
    if b:
        die("one heavy job at a time. Let these finish or stop them first:\n  " + "\n  ".join(b))
    if mem_gb() < MIN_FREE_GB:
        die(f"only {mem_gb():.0f} GB of memory is free, under {MIN_FREE_GB:.0f}")
    if not shutil.which("systemd-run"):
        die("no systemd-run here")
    p = plan_path()
    want = {"games": a.games or 500, "weights": {k: str(v) for k, v in weights.items()}}
    if p.exists():
        have = json.loads(p.read_text())
        if (a.games and a.games != have["games"]) or have["weights"] != want["weights"]:
            die(f"this test was started with other settings, which are locked: {p}")
    warm = f"{TEST}_warmup_{time.strftime('%H%M%S')}"
    print("warm-up: one throwaway game per bot on random seeds (a few minutes) ...", flush=True)
    codes = play(
        {n: eval_cmd(str(weights[n]), f"{warm}_{n}", 1, 1, BOTS[n][2], "random") for n in BOTS},
        ROOT / "runs" / TEST / "logs",
    )
    for n in BOTS:
        f = ROOT / "runs/eval" / f"{warm}_{n}.jsonl"
        if codes.get(n) or "stopped" in codes or not f.exists() or not f.read_text().strip():
            die(f"the warm-up game of {BOTS[n][0]} did not finish; see {ROOT}/runs/{TEST}/logs/{n}.log")
        print(f"  {BOTS[n][0]}: played one game in {json.loads(f.read_text().splitlines()[0])['seconds']:.0f} s")
    if not p.exists():
        want |= {"started": time.strftime("%F %T"), "code": git("rev-parse", "HEAD"),
                 "uncommitted": git("status", "--porcelain", "--untracked-files=no", ".")}  # fmt: skip
        p.write_text(json.dumps(want, indent=1))
    subprocess.run(
        ["systemd-run", "--user", "--collect", f"--unit={UNIT}", f"--working-directory={ROOT}",
         "-p", "KillMode=mixed", "-p", "TimeoutStopSec=180", f"--setenv=PATH={os.environ.get('PATH', '')}",
         sys.executable, str(Path(__file__).resolve()), "_run"],
        check=True,
    )  # fmt: skip
    print(f"\nStarted. Stay logged in: a logout can end it, and `go` carries on from there.\nLogs: {ROOT}/runs/{TEST}/logs")


def run(a) -> None:
    """The background job: play whatever is left, in two passes so a bot that quit early gets another go."""
    plan = load_plan()
    seeds = seed_list()[: plan["games"]]
    for _ in range(2):
        cmds = {}
        for n in BOTS:
            done = games_of(n, seeds)
            left = [s for s in seeds if s not in done]
            if left:
                f = ROOT / "runs" / TEST / f"left_{n}.txt"
                f.write_text("\n".join(left) + "\n")
                cmds[n] = eval_cmd(plan["weights"][n], run_name(n), len(left), min(COPIES, len(left)),
                                   BOTS[n][2], f"file:{f}")  # fmt: skip
        if not cmds or "stopped" in play(cmds, ROOT / "runs" / TEST / "logs"):
            break
    if all(len(games_of(n, seeds)) == len(seeds) for n in BOTS):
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


def report(seeds: list[str]) -> str:
    g = {n: games_of(n, seeds) for n in BOTS}
    out = [f"{len(seeds)} fresh seeds, the same for all three bots (Checkered Deck, White Stake)", ""]
    for n, (label, *_) in BOTS.items():
        w = sum(r["won"] for r in g[n].values())
        lo, hi = wilson(w, len(seeds))
        out.append(f"{label:14s} {w:4d} wins  {w / len(seeds):6.1%}  (95% interval {lo:.1%} to {hi:.1%})")
    out.append("")
    verdict = ""
    for x, y, tag in (("oneseedv356", "pilotCv40", "MAIN"), ("oneseedv356", "ppo3v43", "also"),
                      ("pilotCv40", "ppo3v43", "also")):  # fmt: skip
        a, b, d, ci, p = compare(g[x], g[y], seeds)
        out.append(f"{tag}: {BOTS[x][0]} minus {BOTS[y][0]}: {100 * d:+.1f} points "
                   f"(95% {100 * (d - ci):+.1f} to {100 * (d + ci):+.1f}); won alone {a} vs {b}, p = {p:.3g}")  # fmt: skip
        if tag == "MAIN":
            verdict = (
                "the one-seed run beat pilot C: seeded practice helped on fresh games" if p < 0.05 and d > 0
                else "the one-seed run did worse than pilot C: keep the curriculum paused" if p < 0.05
                else "no clear difference from pilot C: the curriculum stays paused, as the rule set beforehand says"
            )  # fmt: skip
    return "\n".join([*out, "", "By the rule fixed beforehand: " + verdict + "."]) + "\n"


def status(a) -> None:
    seeds = seed_list()[: load_plan()["games"]]
    r = subprocess.run(["systemctl", "--user", "is-active", UNIT], capture_output=True, text=True)
    print("running" if r.stdout.strip() in ("active", "activating") else "not running")
    for n, (label, *_) in BOTS.items():
        print(f"  {label}: {len(games_of(n, seeds))} of {len(seeds)} games")


def result(a) -> None:
    seeds = seed_list()[: load_plan()["games"]]
    short = [n for n in BOTS if len(games_of(n, seeds)) < len(seeds)]
    if short:
        die("not every game is in yet (see `status`). Results wait until then, so an early look can't sway the test.")
    print(report(seeds))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("check", "go", "status", "stop", "result", "_run"))
    ap.add_argument("--games", type=int, choices=(500, 1000), help="seeds per bot, fixed at the first go (default 500)")
    ap.add_argument("--oneseed", help="the one-seed run's policy_v356.npz, if it isn't found")
    a = ap.parse_args()
    if a.cmd == "stop":
        subprocess.run(["systemctl", "--user", "stop", UNIT], check=True)
        return
    {"check": check, "go": go, "status": status, "result": result, "_run": run}[a.cmd](a)


if __name__ == "__main__":
    main()
