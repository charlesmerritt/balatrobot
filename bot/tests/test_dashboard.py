"""Training dashboard: run snapshots from train.py outputs, heartbeat states, HTTP API."""

import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from datetime import datetime
from pathlib import Path

import pytest
from balatro_rl.dashboard import RunStore, make_server, serve_in_thread, stats
from balatro_rl.dashboard.data import JsonlTail, fill_clock_times, parent_run, wilson

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def game(
    i: int, won: bool, ante: int = 6, blind: str = "The Wall", version: int = 0
) -> dict:
    return {
        "game_id": f"g{i}",
        "won": won,
        "ante": 9 if won else ante,
        "version": version,
        "seconds": 100.0,
        "death": {"blind": "Cerulean Bell" if won else blind},
        "seed": "SECRET01",
    }


@pytest.fixture
def runs(tmp_path: Path) -> Path:
    """parent (BC init, lr 1e-4) -> child (from parent's checkpoint, lr 3e-4), written like train.py does."""
    root = tmp_path / "runs"
    t0 = datetime(2026, 10, 25, 23, 0, 0).timestamp()
    base = {
        "deck": "CHECKERED",
        "stake": "WHITE",
        "instances": 2,
        "epochs": 3,
        "games_per_update": 48,
        "kl_bc": 0.05,
        "ent": 0.002,
        "phases": ["SHOP"],
    }
    for name, init, lr, start in (
        ("parent", "runs/bc/bc2/net.pt", 1e-4, t0),
        ("child", "runs/rl/parent/ckpt_final.pt", 3e-4, t0 + 7200),
    ):
        rd = root / "rl" / name
        rd.mkdir(parents=True)
        (rd / "config.json").write_text(
            json.dumps({"name": name, "init": init, "lr": lr, **base})
        )
        write_jsonl(
            rd / "events.jsonl",
            [
                {
                    "ts": start,
                    "kind": "start",
                    "version": 0,
                    "init": init,
                    "hparams": {"lr": lr, **base},
                }
            ],
        )
        write_jsonl(
            rd / "metrics.jsonl",
            [
                {
                    "version": v,
                    "ts": start + 600 * v,
                    "time": "x",
                    "recent200": {"win_rate": 0.4},
                    "approx_kl": 0.002,
                    "kl_bc": 0.01 * v,
                    "games_per_hour": 200.0,
                    "train_games": 48 * v,
                    "ev": 0.1 * v,
                    "phase": {"SHOP": {"steps": 90, "ent": 1.2, "dev_rate": 0.2}},
                    "calib": {
                        "bins": [[10, 1.0, 1]] + [[0, 0.0, 0]] * 8 + [[10, 9.5, 8]],
                        "ante": [[10, 5.0, 5]] + [[0, 0.0, 0]] * 6 + [[10, 5.5, 4]],
                    },
                }
                for v in (1, 2, 3)
            ],
        )
        write_jsonl(
            rd / "eval.jsonl",
            [
                {
                    "name": f"{name}_w",
                    "games": 60,
                    "wins": 27,
                    "win_rate": 0.45,
                    "ci95": [0.33, 0.58],
                    "versions": [0, 2],
                    "ts": start + 1800,
                }
            ],
        )
    # child: 10 greedy games -> 4 wins; losses in antes 5, 6, 6, 7, 8, 8
    losses = [
        (5, "The Wall"),
        (6, "The Wall"),
        (6, "Big Blind"),
        (7, "The Wall"),
        (8, "Violet Vessel"),
        (8, "Big Blind"),
    ]
    games = [game(i, False, a, b, version=i) for i, (a, b) in enumerate(losses)]
    games += [game(10 + i, True, version=6 + i) for i in range(4)]
    write_jsonl(root / "eval" / "rl_child_eval.jsonl", games)
    write_jsonl(
        root / "eval_log.jsonl",
        [
            {
                "name": "small",
                "policy": "expert",
                "deck": "CHECKERED",
                "stake": "WHITE",
                "games": 100,
                "wins": 47,
                "win_rate": 0.47,
                "expert_cfg": {},
            },
            {
                "name": "big",
                "policy": "expert",
                "deck": "CHECKERED",
                "stake": "WHITE",
                "games": 395,
                "wins": 169,
                "win_rate": 0.4278,
                "expert_cfg": {},
            },
            {
                "name": "tuned",
                "policy": "expert",
                "deck": "CHECKERED",
                "stake": "WHITE",
                "games": 999,
                "wins": 1,
                "win_rate": 0.001,
                "expert_cfg": {"xb": 0.2},
            },
            {
                "name": "red",
                "policy": "expert",
                "deck": "RED",
                "stake": "WHITE",
                "games": 2000,
                "wins": 1,
                "win_rate": 0.0005,
            },
        ],
    )
    return root


def test_jsonl_tail_reads_complete_lines_incrementally(tmp_path: Path):
    p = tmp_path / "x.jsonl"
    p.write_text('{"a": 1}\n{"a": 2')  # writer mid-append
    t = JsonlTail(p)
    assert [r["a"] for r in t.read()] == [1]
    with open(p, "a") as f:
        f.write('}\nnot json\n{"a": 3}\n')
    assert [r["a"] for r in t.read()] == [1, 2, 3]
    p.write_text('{"a": 9}\n')  # truncated / rewritten -> start over
    assert [r["a"] for r in t.read()] == [9]
    p.unlink()
    assert t.read() == []


def test_clock_times_roll_over_midnight():
    anchor = datetime(2026, 10, 25, 20, 0, 0).timestamp()
    lines = [
        {"time": "20:24:08"},
        {"time": "23:59:00"},
        {"time": "00:10:00"},
        {"ts": 5.0e9},
        {"time": "bad"},
    ]
    fill_clock_times(lines, anchor)
    got = [datetime.fromtimestamp(float(ln["t"])) if ln["t"] else None for ln in lines]
    assert got[0] == datetime(2026, 10, 25, 20, 24, 8)
    assert got[1] == datetime(2026, 10, 25, 23, 59, 0)
    assert got[2] == datetime(2026, 10, 26, 0, 10, 0)
    assert lines[3]["t"] == 5.0e9 and lines[4]["t"] is None


def test_parent_run():
    assert parent_run("runs/rl/ppo1/ckpt_final.pt") == "ppo1"
    assert parent_run("/abs/bot/runs/rl/ppo1/ckpt.pt") == "ppo1"
    assert parent_run("runs/bc/bc2/net.pt") is None
    assert parent_run(None) is None


def test_snapshot_headline_lineage_and_outcomes(runs: Path):
    snap = RunStore(runs).snapshot("child", window=500)
    hl = snap["headline"]
    assert (hl["games"], hl["wins"], hl["win_rate"]) == (10, 4, 0.4)
    assert hl["ci95"] == pytest.approx(list(wilson(4, 10)))
    assert hl["versions"] == [0, 9]
    assert snap["lineage"] == ["parent", "child"]
    assert [b["run"] for b in snap["boundaries"]] == ["child"]
    assert {e["run"] for e in snap["evals"]} == {"parent", "child"}
    assert [u["run"] for u in snap["updates"]] == ["parent"] * 3 + ["child"] * 3
    assert snap["ends"] == {
        "1": 0,
        "2": 0,
        "3": 0,
        "4": 0,
        "5": 1,
        "6": 2,
        "7": 1,
        "8": 2,
        "won": 4,
    }
    assert snap["death_blinds"][0] == ("The Wall", 3)
    assert snap["baseline"] == {
        "label": "Expert",
        "win_rate": 0.4278,
        "games": 395,
        "source": "big",
    }
    start = snap["events"][-1]
    assert start["label"] == "child started from parent (ckpt_final.pt)"
    assert start["changes"] == [["lr", "0.0001", "0.0003"]]
    assert (
        snap["recent_games"][-1]["seed"] == "SECRET01"
    )  # "click a card to watch its seed again"
    # a smaller window pools only the newest games
    assert RunStore(runs).snapshot("child", window=4)["headline"]["wins"] == 4
    assert RunStore(runs).snapshot("child", baseline=0.5)["baseline"]["win_rate"] == 0.5
    with pytest.raises(KeyError):
        RunStore(runs).snapshot("../child")


def test_snapshot_critic_survival_and_phase(runs: Path):
    snap = RunStore(runs).snapshot("child", window=500)
    u = snap["updates"][-1]
    assert u["ev"] == pytest.approx(0.3)
    assert u["phase"]["SHOP"]["ent"] == 1.2
    assert "calib" not in u  # pooled server-side, not shipped per update
    c = snap["critic"]
    assert c["updates"] == 3 and c["versions"] == [1, 3] and c["decisions"] == 60
    assert c["bins"][0]["pred"] == pytest.approx(0.1)
    assert c["bins"][9]["actual"] == pytest.approx(0.8)
    assert c["ece"] == pytest.approx(0.075)  # (30 * 0 + 30 * 0.15) / 60
    assert c["ante"][7]["pred"] == pytest.approx(0.55)
    # child: 10 greedy games, too few for first vs last; 9 reached ante 6 (only the ante-5 loss did not)
    sv = snap["learning"]["survival_run"]
    assert sv["first"] is None and sv["k"] == 10
    reach = {r["label"]: r["hits"] for r in sv["last"]}
    assert reach == {
        "A2": 10,
        "A3": 10,
        "A4": 10,
        "A5": 10,
        "A6": 9,
        "A7": 7,
        "A8": 6,
        "Won": 4,
    }
    d = snap["learning"]["depth_run"][-1]
    # losses: A5 Wall 14, A6 Wall 17, A6 Big 16, A7 Wall 20, A8 boss 23, A8 Big 22; 4 wins x 24
    assert d["m"] == pytest.approx((14 + 17 + 16 + 20 + 23 + 22 + 96) / 10)


def test_blinds_cleared():
    from balatro_rl.dashboard.stats import blinds_cleared

    assert blinds_cleared({"won": True, "ante": 9}) == 24
    assert blinds_cleared({"won": False, "ante": 1, "blind": "Small Blind"}) == 0
    assert blinds_cleared({"won": False, "ante": 3, "blind": "Big Blind"}) == 7
    assert blinds_cleared({"won": False, "ante": 8, "blind": "The Wall"}) == 23
    assert blinds_cleared({"won": False, "ante": 2, "blind": None}) == 3
    assert blinds_cleared({"won": False}) == 0


def test_status_states(runs: Path):
    store = RunStore(runs)
    rd = runs / "rl" / "child"
    assert store.status("child")["state"] == "unknown"
    (rd / "train.log").write_text("UPDATE {}\nstopped at v3\n")
    assert store.status("child")["state"] == "stopped"
    now = time.time()
    beat = {"pid": os.getpid(), "updated": now, "state": "running"}
    (rd / "status.json").write_text(json.dumps(beat))
    assert store.status("child")["state"] == "running"
    (rd / "status.json").write_text(json.dumps({**beat, "updated": now - 600}))
    assert store.status("child")["state"] == "stalled"
    (rd / "status.json").write_text(
        json.dumps({**beat, "updated": now - 600, "state": "stopping"})
    )
    assert store.status("child")["state"] == "stopping"
    (rd / "status.json").write_text(json.dumps({**beat, "pid": 2**22 + 12345}))
    assert store.status("child")["state"] == "lost"


def test_the_trainer_s_files_feed_the_dashboard(tmp_path: Path):
    from balatro_rl.config import build
    from balatro_rl.evaluate import GameRecord
    from balatro_rl.runlog import RunLog
    from balatro_rl.templates import Engine

    first = build({"name": "sim"})
    log = RunLog(tmp_path, first)
    log.create(first)
    log.event("start", version=0, hparams={"reward.win": 4.0, "name": "sim"})
    line = {"version": 1, "decisions": 128, "train_games": 9, "approx_kl": 0.01}
    log.metrics(line | {"explained_tactics": 0.2, "recent200": {"win_rate": 0.1}})
    lost = GameRecord("7K2M9QAB", "CHECKERED", "WHITE", Engine.JACKDAW, False, 2, 5, 60)
    won = GameRecord("7K2M9QAC", "CHECKERED", "WHITE", Engine.JACKDAW, True, 8, 24, 400)
    log.evaluation([won, won, won], version=0)
    log.evaluation([lost, won, lost], version=1)
    log.event("resume", version=1, hparams={"reward.win": 5.0, "name": "sim"})
    log.event("stop", version=2)
    log.status("stopped", version=2)

    snap = RunStore(tmp_path).snapshot("sim")
    assert (snap["deck"], snap["stake"], snap["engine"]) == (
        "CHECKERED",
        "WHITE",
        Engine.JACKDAW,
    )
    # one evaluation: the next plays the same seeds again
    assert (snap["headline"]["wins"], snap["headline"]["games"]) == (1, 3)
    assert snap["baseline"] is None  # the old expert's games were in Balatro
    assert dict(snap["death_blinds"]) == {"Boss Blind": 2}
    assert snap["updates"][0]["explained_tactics"] == 0.2
    resume, stop = snap["events"][-2:]
    assert resume["changes"] == [["reward.win", "4", "5"]]
    assert stop["label"] == "sim stopped at v2"
    assert snap["status"]["state"] == "stopped"
    assert snap["config"]["experiment"]["name"] == "sim"


def _post(
    base: str, path: str, body: dict | None = None, headers: dict | None = None
) -> tuple[int, dict]:
    req = urllib.request.Request(
        base + path,
        data=json.dumps(body or {}).encode(),
        method="POST",
        headers={
            "Content-Type": "application/json",
            "X-Dashboard": "1",
            **(headers or {}),
        },
    )
    try:
        with urllib.request.urlopen(req) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def test_what_a_record_leaves_out_is_unknown(tmp_path: Path):
    """No jokers is a finding, no word of them is none. "simulator" is jackdaw's old name."""
    rd = tmp_path / "rl/old"
    rd.mkdir(parents=True)
    (rd / "config.json").write_text(json.dumps({"name": "old", "engine": "simulator"}))
    games = [game(i, False, version=v) for v in (1, 2) for i in range(150)]
    games[-1]["jokers"], games[-2]["jokers"] = ["Joker", "Joker"], []
    write_jsonl(tmp_path / "eval/rl_old_eval.jsonl", games)
    write_jsonl(rd / "metrics.jsonl", [{"version": v, "ts": 1.0 * v} for v in (1, 2)])
    snap = RunStore(tmp_path).snapshot("old")
    assert snap is not None
    assert snap["failures"]["blinds"][0]["mean_jokers"] == 1.0
    # an evaluation plays the same seeds every time: the window is one evaluation
    assert snap["headline"]["games"] == 150
    learning = snap["learning"]
    for curve in ("curve", "curve_run", "depth"):
        assert [p["n"] for p in learning[curve]] == [150, 150]
    cmp = learning["compare"]
    assert (cmp["k_first"], cmp["k"], cmp["diff"]) == (150, 150, 0.0)
    assert (
        learning["trend"] is None
    )  # two evaluations make no trend, whatever they hold
    # and one evaluation says nothing about learning
    write_jsonl(tmp_path / "eval/rl_old_eval.jsonl", games[:150])
    snap = RunStore(tmp_path).snapshot("old")
    assert snap["learning"]["compare"] is None
    assert snap["learning"]["survival"]["first"] is None


def test_two_evaluations_are_compared_game_by_game():
    def played(version: int, ts: float, won: Callable[[int], bool]) -> list[dict]:
        shared = {"run": "r", "version": version, "ts": ts, "x": 100.0 * version}
        return [{**shared, "seed": f"S{i}", "won": won(i)} for i in range(100)]

    first, last = played(1, 1.0, lambda i: i < 42), played(2, 2.0, lambda i: i >= 42)
    cmp = stats.compare(first + last, None)
    assert cmp and cmp["diff"] == pytest.approx(0.16)
    # every game went the other way, so 16 points are nothing: 100 separate games would say more
    assert cmp["lo"] == pytest.approx(0.16 - 0.194, abs=0.002)
    # version 2 was reached twice, after a crash: its later evaluation counts
    again = first + last + played(2, 3.0, lambda i: False)
    assert [(len(e), e[0]["ts"]) for e in stats.evaluations(again)] == [
        (100, 1.0),
        (100, 3.0),
    ]
    # back to version 1 after version 2, whose weights are gone: in any order, as the page sorts by progress
    back = played(1, 3.0, lambda i: False)
    for games in (first + last + back, first + back + last):
        assert [(e[0]["version"], e[0]["ts"]) for e in stats.evaluations(games)] == [
            (1, 3.0)
        ]
    # the same games won twice: no difference, and no error from rounding
    same = [played(v, v, lambda i: i < 16)[:40] for v in (1, 2)]
    cmp = stats.compare(same[0] + same[1], None)
    assert cmp and cmp["lo"] == pytest.approx(0, abs=1e-6) == cmp["hi"]
    # a child that plays on past its parent's seeds: what they share still pairs up
    child = [*last, *({**g, "seed": f"T{g['seed']}"} for g in last)]
    cmp, apart = (
        stats.compare(first + [{**g, "seed": seed(g)} for g in child], None)
        for seed in (lambda g: g["seed"], lambda g: None)
    )
    assert cmp and apart and cmp["diff"] == pytest.approx(apart["diff"])
    assert cmp["hi"] - cmp["lo"] > apart["hi"] - apart["lo"]  # every pair disagrees


def test_a_trend_over_evaluations_is_as_sure_as_they_agree():
    def played(rates: list[float]) -> list[dict]:
        return [
            {"x": 100.0 * v, "version": v, "won": i < 200 * p}
            for v, p in enumerate(rates)
            for i in range(200)
        ]

    steady = stats.trend(played([0.1, 0.15, 0.2, 0.25, 0.3]), by_evaluation=True)
    assert steady and steady["lo"] > 0 and steady["per_1k"] == pytest.approx(0.5)
    # it goes up and down more than 200 independent games would
    games = played([0.1, 0.5, 0.1, 0.5, 0.3])
    jumpy, naive = stats.trend(games, by_evaluation=True), stats.trend(games)
    assert jumpy and naive and jumpy["lo"] < 0 < naive["lo"]


def test_watch_a_game_api(runs: Path):
    """The "Watch a game" button: start, status and stop of one example game, played on jackdaw."""
    import torch
    from balatro_rl import checkpoint
    from balatro_rl.dashboard.spectate import Spectator
    from helpers import tiny

    watch_py = Path(__file__).parents[1] / "scripts/watch.py"
    launched = []

    def launch(run: str, out: Path, seed: str | None) -> subprocess.Popen:
        out.mkdir(parents=True)
        launched.append((run, out))
        options = {"--run": run, "--out": out, "--runs": runs, "--engine": "jackdaw"}
        cmd = [str(x) for pair in options.items() for x in pair]
        # the second game is played to its end
        delay = "0.05" if len(launched) == 2 else "0.3"
        with open(out / "watch.log", "w") as log:
            return subprocess.Popen(
                [sys.executable, str(watch_py), *cmd, "--delay", delay],
                stdout=log,
                stderr=subprocess.STDOUT,
            )

    torch.manual_seed(3)
    exp = tiny()
    ckpt = runs / "rl" / "child" / "ckpt.pt"
    checkpoint.save(ckpt, exp, checkpoint.new_policy(exp), 7, 1000)
    srv = serve_in_thread(runs, port=0, spectator=Spectator(runs, launch=launch))
    base = f"http://127.0.0.1:{srv.server_port}"

    def status() -> dict:
        return json.loads(urllib.request.urlopen(base + "/api/watch").read())

    def until(done, seconds: float = 40.0) -> dict:
        deadline = time.time() + seconds
        while not done(st := status()) and time.time() < deadline:
            time.sleep(0.1)
        log = launched[-1][1] / "watch.log" if launched else None
        assert done(st), (st, log and log.read_text()[-2000:])
        return st

    try:
        listing = json.loads(urllib.request.urlopen(base + "/api/runs").read())
        assert listing["watch"] is True
        assert status() == {"state": "idle"}
        # another site's page can neither add the header nor (after DNS rebinding) present a loopback Host
        ask = {"run": "child"}
        assert _post(base, "/api/watch", ask, {"X-Dashboard": "0"})[0] == 403
        assert _post(base, "/api/watch", ask, {"Host": "evil.example:8765"})[0] == 403
        assert _post(base, "/api/watch", {"run": "../child"})[0] == 404
        code, err = _post(base, "/api/watch", {"run": "parent"})
        assert code == 409 and "no checkpoint" in err["error"]
        assert launched == []

        assert _post(base, "/api/watch", ask)[0] == 200
        st = until(lambda st: st["state"] == "playing" and st.get("decisions"))
        assert st["version"] == 7 and st["plays"][0]["by"] in ("strategy", "tactics")
        assert _post(base, "/api/watch", ask)[0] == 409  # one game at a time
        code, st = _post(base, "/api/watch/stop")
        assert code == 200 and st["state"] in ("stopping", "stopped")
        until(lambda st: st["state"] == "stopped", 10)

        # after a finished game, the next one can start
        assert _post(base, "/api/watch", ask)[0] == 200
        st = until(lambda st: st.get("result") is not None)
        assert st["result"]["won"] is False and st["result"]["ante"] >= 1
        seed = json.loads((launched[-1][1] / "result.json").read_text())["seed"]
        assert seed and seed not in json.dumps(st)
        assert _post(base, "/api/watch", ask)[0] == 200
        until(lambda st: st["state"] == "playing")
    finally:
        if srv.spectator is not None:
            srv.spectator.stop()
        srv.shutdown()
        srv.server_close()


def test_watch_is_off_off_loopback(runs: Path):
    srv = make_server(runs, host="0.0.0.0", port=0)  # bound, never served
    try:
        assert srv.spectator is None
    finally:
        srv.server_close()


def test_http_api(runs: Path):
    (runs / "rl" / "child" / "metrics.jsonl").write_text(
        json.dumps({"version": 1, "ts": 1.0e9, "vloss": float("nan")}) + "\n"
    )
    srv = serve_in_thread(runs, port=0, default_run="child")
    base = f"http://127.0.0.1:{srv.server_port}"
    try:
        page = urllib.request.urlopen(base + "/").read().decode()
        assert "<title>Training Dashboard</title>" in page
        listing = json.loads(urllib.request.urlopen(base + "/api/runs").read())
        assert {r["name"] for r in listing["runs"]} == {"parent", "child"} and listing[
            "default"
        ] == "child"
        snap = json.loads(
            urllib.request.urlopen(base + "/api/run?name=child&window=3").read()
        )
        assert snap["headline"]["games"] == 3
        assert snap["updates"][-1]["vloss"] is None  # NaN -> null, still valid JSON
        with pytest.raises(urllib.error.HTTPError) as e:
            urllib.request.urlopen(base + "/api/run?name=nope")
        assert e.value.code == 404
    finally:
        srv.shutdown()
        srv.server_close()


def test_post_paths_name_every_route():
    # do_POST answers 404 for paths outside POST_PATHS before it builds the routes
    from typing import Any, cast

    from balatro_rl.dashboard.server import POST_PATHS, _routes

    none = cast(Any, None)
    assert set(_routes(none, none, none)) == set(POST_PATHS)


def test_what_a_rollback_threw_away_is_gone_from_the_page(tmp_path: Path):
    from balatro_rl.config import build
    from balatro_rl.evaluate import GameRecord
    from balatro_rl.runlog import RunLog
    from balatro_rl.templates import Engine

    exp = build({"name": "r"})
    log = RunLog(tmp_path, exp)
    log.create(exp)
    log.event("start", version=0, hparams={})
    won, lost = (
        GameRecord(f"7K2M9QA{w}", "RED", "WHITE", Engine.JACKDAW, w, 8, 24, 400)
        for w in (True, False)
    )

    def update(version: int, games: int) -> None:
        calib = {"bins": [[games, 0.5, 1]], "ante": []}
        line = {"version": version, "decisions": games, "train_games": games}
        log.metrics({**line, "calib": calib})

    for version, games in ((1, 100), (2, 300), (3, 400)):
        update(version, games)
    log.evaluation([lost] * 3, version=1)
    log.evaluation([won] * 3, version=3)
    log.event("resume", version=1, hparams={})
    snap = RunStore(tmp_path).snapshot("r")
    # before the next evaluation too
    assert snap["headline"]["versions"] == [1, 1] and snap["headline"]["wins"] == 0
    assert [g["won"] for g in RunStore(tmp_path).outcomes("r")] == [False] * 3
    for version, games in ((2, 180), (3, 260)):
        update(version, games)
    snap = RunStore(tmp_path).snapshot("r")
    assert [u["train_games"] for u in snap["updates"]] == [100, 180, 260]
    assert [e["versions"] for e in snap["evals"]] == [[1, 1]]
    assert snap["critic"]["decisions"] == 100 + 180 + 260
    # a clock that was set back while the run stood still
    late = {"version": 3, "decisions": 300, "train_games": 300}
    with open(log.dir / "metrics.jsonl", "a") as f:
        f.write(json.dumps({**late, "ts": time.time() + 3600}) + "\n")
    # its games were written, and then it died before it wrote the evaluation
    with open(log.games, "a") as f:
        game = {"won": True, "version": 3, "ts": time.time() + 7200}
        f.write(json.dumps(game) + "\n")
    again = RunLog(tmp_path, exp)
    again.event("resume", version=2, hparams={})
    kept = RunStore(tmp_path).snapshot("r")["updates"]
    assert [u["train_games"] for u in kept] == [100, 180]
    assert not any(g["won"] for g in RunStore(tmp_path).outcomes("r"))
