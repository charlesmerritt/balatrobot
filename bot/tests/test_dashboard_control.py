"""Dashboard learning curve, failure analysis, control panel and reasoning rounds."""

import email.message
import json
import os
import random
import signal
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, cast

import pytest
from balatro_rl.dashboard import RunStore, data, serve_in_thread, stats
from balatro_rl.dashboard.advisor import DEFAULT_MODEL, Advisor, load_key
from balatro_rl.dashboard.control import Control, resume_args
from balatro_rl.process import process_born
from test_dashboard import _post, runs  # noqa: F401 - `runs` is a fixture

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def synthetic(p_of_x, n: int, seed: int) -> list[dict]:
    rng = random.Random(seed)
    return [
        {
            "x": i * 5.0,
            "won": rng.random() < p_of_x(i * 5.0),
            "version": i // 50,
            "ts": i,
            "run": "r",
        }
        for i in range(n)
    ]


def test_trend_separates_learning_from_seed_noise():
    up = synthetic(lambda x: 0.3 + 0.4 * x / 6000, 1200, 1)
    tr = stats.trend(up)
    assert tr is not None and tr["lo"] > 0 and stats.verdict(tr, len(up))["key"] == "up"
    cmp_ = stats.compare(up, 300)
    assert cmp_ is not None and cmp_["k"] == 300 and cmp_["lo"] > 0
    flat = synthetic(lambda x: 0.45, 1200, 2)
    assert stats.verdict(stats.trend(flat), len(flat))["key"] == "flat"
    assert stats.verdict(stats.trend(flat[:20]), 20)["key"] == "early"
    curve = stats.rolling_curve(flat, 500)
    assert curve[-1]["n"] == 500 and all(p["lo"] <= p["p"] <= p["hi"] for p in curve)
    full = [p["p"] for p in curve if p["n"] == 500]
    assert max(full) - min(full) < 0.1  # pooled 500 games: no 60-game-window swings


def test_failure_digest_buckets():
    def loss(blind, final, money=30, ante=7):
        return {
            "won": False,
            "ante": ante,
            "money": money,
            "jokers": ["j_joker"],
            "levels": {"Flush": 5},
            "death": {"blind": blind, "score": 1000, "chips": 0, "final_chips": final},
        }

    games = [
        loss("The Wall", 900),
        loss("The Wall", 300),
        loss("Big Blind", 800, money=3, ante=6),
        {
            "won": True,
            "ante": 9,
            "money": 10,
            "jokers": ["j_joker", "j_blueprint"],
            "levels": {"Flush": 9},
        },
    ]
    f = stats.failure_digest(games)
    assert (f["games"], f["wins"], f["losses"]) == (4, 1, 3)
    wall = f["blinds"][0]
    assert (wall["blind"], wall["losses"], wall["boss"]) == ("The Wall", 2, True)
    assert wall["median_frac"] == pytest.approx(
        0.6
    )  # after the last hand (final_chips), not before it
    assert f["boss_deaths"] == pytest.approx(2 / 3) and f[
        "close_losses"
    ] == pytest.approx(2 / 3)
    assert f["money_at_death"]["rich"] == pytest.approx(2 / 3)
    assert f["by_ante"]["7"] == 2 and f["by_ante"]["6"] == 1
    assert f["hands"][0]["hand"] == "Flush"


def test_snapshot_curve_axis_badges_and_notes(runs):  # noqa: F811
    rd = runs / "rl" / "child"
    start = json.loads((rd / "events.jsonl").read_text().splitlines()[0])
    plain = {"commit": "abc1234", "fingerprint": "", "dirty": []}
    edited = {
        "commit": "abc1234",
        "fingerprint": "f00d",
        "dirty": ["src/balatro_rl/shop.py"],
    }
    with open(
        rd / "events.jsonl", "a"
    ) as f:  # three resumes, same hyperparameters: only the code edit counts
        f.writelines(
            json.dumps(
                {
                    **start,
                    "kind": "resume",
                    "ts": start["ts"] + dt,
                    "version": v,
                    "code": code,
                }
            )
            + "\n"
            for dt, v, code in ((650, 1, plain), (1250, 2, plain), (1900, 3, edited))
        )
    (runs / "changelog.jsonl").write_text(
        json.dumps(
            {
                "ts": start["ts"] + 1500,
                "kind": "curriculum",
                "title": "boss-heavy seeds",
                "run": "child",
            }
        )
        + "\n"
    )
    snap = RunStore(runs).snapshot("child")
    L = snap["learning"]
    assert (
        snap["boundaries"][0]["x"] == 144
    )  # parent consumed 3 x 48 training games before the child started
    assert L["x_now"] == 144 + 144
    assert L["verdict"]["key"] == "early" and L["curve"][-1]["n"] == 10
    majors = [e for e in snap["events"] if e["major"]]
    assert [e["kind"] for e in majors] == ["start", "start", "resume"]
    assert ["code", "abc1234", "abc1234+f00d"] in majors[-1]["changes"]
    assert majors[-1]["code_files"] == ["src/balatro_rl/shop.py"]
    assert (
        snap["notes"][0]["x"] == 144 + 96
    )  # the policy published last before the note (v2)
    assert {u["x"] for u in snap["updates"] if u["run"] == "child"} == {192, 240, 288}


def test_control_panel(runs, monkeypatch):  # noqa: F811
    launched, killed = [], []

    class Proc:
        def poll(self):
            return None

    ctl = Control(
        RunStore(runs),
        launch=lambda cmd, cwd, log: launched.append((cmd, log)) or cast(Any, Proc()),
        kill=lambda pid, sig: killed.append((pid, sig)),
        cmdline=lambda pid: [
            "python",
            "scripts/train.py",
            "--name",
            "child",
            "--resume",
        ],
    )
    rd = runs / "rl" / "child"
    with pytest.raises(ValueError, match="no checkpoint"):
        ctl.start("child")
    (rd / "ckpt.pt").write_bytes(b"x")
    with pytest.raises(ValueError, match="old trainer"):
        ctl.start("child")
    cfg = json.loads((rd / "config.json").read_text())
    (rd / "config.json").write_text(json.dumps({**cfg, "experiment": {}}))
    ctl.start("child")
    cmd, log = launched[0]
    assert cmd[-3:] == resume_args("child") == ["--name", "child", "--resume"]
    assert log == rd / "train.log" and ctl.busy() == ["child"]
    with pytest.raises(RuntimeError, match="one trainer at a time"):
        ctl.start("parent")

    live: dict[str, Any] = {
        "state": "running",
        "pid": os.getpid(),
        "updated": time.time(),
    }
    live["born"] = process_born(os.getpid())
    (rd / "status.json").write_text(json.dumps(live))
    assert live["born"] and not ctl.launching("child")
    ctl.stop("child")
    assert killed == [(os.getpid(), signal.SIGTERM)]
    # the number went to another trainer
    ctl.born = lambda pid: live["born"] + 1
    with pytest.raises(RuntimeError, match="is not child's trainer"):
        ctl.stop("child")
    ctl.born = lambda pid: None
    for says in ({"born": None}, {}):  # nobody can tell whose process it is
        old = {k: v for k, v in live.items() if k != "born"}
        (rd / "status.json").write_text(json.dumps({**old, **says}))
        with monkeypatch.context() as m:
            m.setattr(data, "process_born", lambda pid: None)
            with pytest.raises(RuntimeError, match="is not child's trainer"):
                ctl.stop("child")
    (rd / "status.json").write_text(json.dumps(live))
    ctl.born = process_born
    ctl.cmdline = lambda pid: ["python", "something_else.py"]
    with pytest.raises(RuntimeError, match="is not child's trainer"):
        ctl.stop("child")

    note = ctl.add_note(
        "boss-aware shop targets", "expect fewer Wall deaths", "curriculum", "child"
    )
    assert RunStore(runs).notes()[-1]["title"] == note["title"]
    with pytest.raises(ValueError):
        ctl.add_note("", kind="procedure")


def _reply(text: str) -> dict:
    return {
        "model": "m",
        "choices": [{"message": {"content": text}}],
        "usage": {"prompt_tokens": 1000, "completion_tokens": 200, "cost": 0.01},
    }


def test_reasoning_rounds(runs, monkeypatch):  # noqa: F811
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test-not-a-real-key")
    calls = []

    def fake_post(url, headers, body, timeout):
        calls.append((url, headers, body))
        return _reply(
            "TL;DR: buy more mult before ante 8.\n\n## Diagnosis\n- Violet Vessel needs 6x"
        )

    adv = Advisor(RunStore(runs), post=fake_post, autostart=False)
    rec = adv.run_round("child")
    assert (
        rec["state"] == "done"
        and rec["text"].startswith("TL;DR")
        and rec["usage"]["cost"] == 0.01
    )
    url, headers, body = calls[0]
    assert (
        url.startswith("https://openrouter.ai/")
        and headers["Authorization"] == "Bearer sk-or-test-not-a-real-key"
    )
    assert body["model"] == DEFAULT_MODEL and body["reasoning"]["effort"] == "high"
    prompt = body["messages"][1]["content"]
    assert (
        "Violet Vessel" in prompt
        and "Failure digest" in prompt
        and "## Proposals" in prompt
    )
    st = adv.status("child")
    assert (
        st["rounds"][0]["id"] == rec["id"]
        and "prompt" not in st["rounds"][0]
        and st["games_since"] == 0
    )
    assert adv.prompt_of("child", rec["id"]) == prompt
    adv.run_round(
        "child"
    )  # the next round sees the previous one, so it can build on it
    assert "buy more mult" in calls[1][2]["messages"][1]["content"]
    # going back to an older checkpoint throws games away: what is played then is new
    now, played = time.time(), runs / "eval" / "rl_child_eval.jsonl"
    before = [json.loads(line) for line in played.read_text().splitlines()]
    played.write_text("".join(json.dumps({**g, "ts": now + 50}) + "\n" for g in before))
    # a round has seen the games it read, whenever it began
    adv = Advisor(RunStore(runs), post=fake_post, autostart=False)
    adv.run_round("child")
    assert adv.status("child")["games_since"] == 0
    # one that ends while the prompt is being written may not be in it
    page = adv.store.snapshot

    def slow(name):
        with open(played, "a") as f:
            f.write(json.dumps({"won": False, "version": 1, "ts": now + 55}) + "\n")
        return page(name)

    monkeypatch.setattr(adv.store, "snapshot", slow)
    assert adv.run_round("child")["state"] == "done"
    assert adv.status("child")["games_since"] == 1
    with open(runs / "rl" / "child" / "events.jsonl", "a") as f:
        f.write(json.dumps({"ts": now + 60, "kind": "resume", "version": -1}) + "\n")
    adv = Advisor(RunStore(runs), post=fake_post, autostart=False)
    assert [adv.status("child")[k] for k in ("games_total", "games_since")] == [0, 0]
    with open(played, "a") as f:
        f.write(json.dumps({"won": False, "version": 1, "ts": now + 70}) + "\n")
    assert [adv.status("child")[k] for k in ("games_total", "games_since")] == [1, 1]

    def failing(url, headers, body, timeout):
        raise urllib.error.HTTPError(url, 500, "boom", email.message.Message(), None)

    bad = Advisor(RunStore(runs), post=failing, autostart=False).run_round("child")
    assert (
        bad["state"] == "error"
        and "500" in bad["error"]
        and "sk-or" not in json.dumps(bad)
    )

    assert adv.save_settings("child", auto=True, every=10)["every"] == 60
    with pytest.raises(ValueError):
        adv.save_settings("child", model="not a model id")
    monkeypatch.delenv("OPENROUTER_API_KEY")
    with pytest.raises(ValueError, match="OPENROUTER_API_KEY"):
        adv.request("child")


def test_openrouter_key_from_dotenv(tmp_path, monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    assert load_key(tmp_path) is None
    (tmp_path / ".env").write_text(
        '# local\nexport OPENROUTER_API_KEY="sk-or-test-dotenv"\n'
    )
    assert load_key(tmp_path) == "sk-or-test-dotenv"


def test_control_api(runs):  # noqa: F811
    store = RunStore(runs)
    srv = serve_in_thread(
        runs,
        port=0,
        control=Control(store),
        advisor=Advisor(store, post=lambda *a: _reply("TL;DR: x"), autostart=False),
    )
    base = f"http://127.0.0.1:{srv.server_port}"

    def get(path: str):
        return json.loads(urllib.request.urlopen(base + path).read())

    try:
        assert get("/api/runs")["controls"] is True
        assert _post(base, "/api/notes", {"title": "x"}, {"X-Dashboard": "0"})[0] == 403
        code, note = _post(
            base,
            "/api/notes",
            {"title": "Seeded boss curriculum", "kind": "curriculum"},
        )
        assert code == 200 and note["kind"] == "curriculum"
        assert _post(base, "/api/train/start", {"run": "nope"})[0] == 404
        assert _post(base, "/api/train/start", {"run": "child"})[0] == 409
        code, st = _post(base, "/api/advisor/settings", {"run": "child", "every": 500})
        assert (
            code == 200
            and st["every"] == 500
            and get("/api/advisor?name=child")["every"] == 500
        )
        snap = get("/api/run?name=child")
        assert snap["controls"] == {"launching": False, "busy": []}
        assert snap["notes"][0]["title"] == "Seeded boss curriculum"
    finally:
        srv.shutdown()
        srv.server_close()
