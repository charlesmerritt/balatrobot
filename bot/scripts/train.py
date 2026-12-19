"""PPO on the real game with parallel headless instances.

    uv run python scripts/train.py --name ppo1 --init runs/bc/bc1/net.pt --instances 12 --deck RED
    uv run python scripts/train.py --name ppo1 --resume          # continue from runs/rl/ppo1/ckpt.pt
    kill -TERM <main pid>                                         # stop: checkpoint + stop instances
    ... --watch                                                   # actor 0 plays in a visible window

Actors: one *process* per game instance (spawned; no torch inside). Each
plays whole games through `GameRunner` with the expert as candidate
generator and `NetPolicy` (numpy forward of the latest weights, reloaded at
every game start) deciding the phases in `--phases` (default shop / pack /
blind select; add SELECTING_HAND to choose among the planner's plays too,
after scripts/distill_play.py has re-taught a shop-only net the play phase);
the expert decides the rest. A fraction of games (`--eval-every`) is
played greedily with the current weights and only used for the learning
curve (never for training). Every game uses a fresh CSPRNG seed.

Learner (main process, GPU): collects finished training games, recomputes
V(s) with the current critic, GAE(gamma=1, lambda) per game on the
network's own decision points (reward: +1 win at the end; optional
potential-based shaping Phi = c * blinds_passed / 24 with Phi(terminal) = 0,
which leaves the optimal policy unchanged), PPO clipped objective with the
behaviour log-probs recorded by the actors, value loss, entropy bonus and a
KL(pi || pi_BC) penalty to the frozen behaviour-cloning policy. Publishes
new weights as runs/rl/<name>/policy_v<k>.npz + latest.json.

Outputs (runs/rl/<name>/): train.log, metrics.jsonl (one line per update),
eval.jsonl (one line per `--eval-window` greedy games, also appended to
runs/eval_log.jsonl), ckpt.pt (+ ckpt_v<k>.pt every 10 updates), config.json,
events.jsonl (start / resume / stop with hyperparameters), status.json
(heartbeat every ~5 s: buffer fill, live actors, counters).
Per-game records: runs/eval/rl_<name>_{train,eval}.jsonl (seed logged only
there, never in features).

Dashboard: run `scripts/dashboard.py` (page + control panel). `--dashboard
PORT` also serves the page from the trainer, read-only (off by default;
`--dashboard-host 0.0.0.0` exposes it, or `ssh -L PORT:127.0.0.1:PORT <host>`).

Control while running (written by the dashboard's control panel, read every
~5 s): runs/rl/<name>/control.json {"instances": N, "rev": r} changes the
number of actors (a retired actor finishes its current game first);
runs/rl/<name>/seed_queue.jsonl holds seeds queued by hand, n games each
(`balatro_rl.seed_queue`): `train` games are sampled and used for learning,
`probe` games are greedy and logged to runs/eval/rl_<name>_probe.jsonl,
never trained on. Queued games take precedence over the regular schedule and
survive a stop (the next trainer plays the rest). Eval windows always use
fresh random seeds.

Replay cycles (`--replay-every N`, off by default): regular training games
that are lost, or won only on the last hand of the last blind, add their seed
to runs/rl/<name>/hard_cases.jsonl (`balatro_rl.hard_cases`). After every N
fresh-seed training games the trainer queues a cycle of `--replay-games`
games on those seeds (least replayed first; a seed retires after
`--replay-max` replays or 2 replay wins) through the seed queue, kind "hard".
Replays are replay games (ADR 0001): trained on, marked `replay` on their
records, kept out of the recent-200 fresh-seed win rate, never in eval
windows. Hard cases stay <= 20% of training games.

--resume reads deck / stake / phases / shop config from config.json; every
other setting takes its command-line value (the dashboard's Resume passes the
saved ones). Start / resume events record the bot code version (commit + a
fingerprint of uncommitted changes) for the dashboard.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import multiprocessing as mp
import os
import queue
import signal
import subprocess
import sys
import time
import traceback
from collections import Counter, defaultdict, deque
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return 0.0, 0.0
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


# ---------------------------------------------------------------------------
# actor
# ---------------------------------------------------------------------------


def actor(k: int, cfg: dict, out_q, stop_ev, retire=None, seed_q=None) -> None:
    """Plays games until `stop_ev` (abort the current game) or `retire` (finish it first) is set.

    Queued seeds (`seed_q`: {"batch", "seed", "mode"}, fed from balatro_rl.seed_queue) take precedence over
    the regular schedule.
    """
    signal.signal(signal.SIGTERM, lambda *_: stop_ev.set())
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    from balatro_rl.client import Client
    from balatro_rl.expert import Expert
    from balatro_rl.policy_net import NumpyPolicy
    from balatro_rl.pool import NativeInstance, inst_name, set_port_range
    from balatro_rl.rl_policy import NetPolicy
    from balatro_rl.runner import Aborted, GameRunner, InfraError
    from balatro_rl.seeds import random_seed

    run_dir = ROOT / "runs/rl" / cfg["name"]
    set_port_range(
        20000 + 125 * k, 20000 + 125 * (k + 1)
    )  # disjoint from evaluate.py (14000-18000)
    watch = k == 0 and cfg.get("watch_speed", 0) > 0
    if watch:  # --watch: a visible window with normal animations (as scripts/watch.py)
        os.environ["BALATROBOT_GAMESPEED"] = str(cfg["watch_speed"])
        os.environ["BALATROBOT_RENDER_ON_API"] = "0"
    inst = NativeInstance(
        name=inst_name("rl", cfg["name"], k),
        headless=not watch,
        fast=not watch,
        quiet_dt=True,
        idle_sleep=0.0 if watch else 0.03,
    )
    phases = tuple(cfg["phases"])
    try:
        for attempt in range(3):
            try:
                inst.start()
                break
            except Exception as e:  # noqa: BLE001
                out_q.put({"type": "log", "msg": f"a{k} start failed: {e}"})
                time.sleep(3)
        else:
            return
        client = Client(inst.port, timeout=60.0)
        rs = (os.getpid() * 7919 + int(time.time() * 1000)) % (1 << 30)
        version, net = -1, None
        drop_p = 0.0
        n_games = n_seeded = 0
        while not stop_ev.is_set() and not (retire is not None and retire.is_set()):
            try:
                latest = json.loads((run_dir / "latest.json").read_text())
                if latest["version"] != version:
                    net = NumpyPolicy.load(run_dir / latest["path"])
                    version = latest["version"]
                drop_p = float(latest.get("drop_p", 0.0))
            except Exception as e:  # noqa: BLE001 - file being replaced; retry
                if net is None:
                    time.sleep(1.0)
                    continue
                out_q.put({"type": "log", "msg": f"a{k} weights reload failed: {e}"})
            req = None
            if seed_q is not None:
                try:
                    req = seed_q.get_nowait()
                except (queue.Empty, OSError, ValueError):
                    req = None
            if req is None:
                n_games += 1
                is_eval = (
                    cfg["eval_every"] > 0 and (n_games + k) % cfg["eval_every"] == 0
                )
                probe = False
                seed = random_seed()
                gid = f"rl_{cfg['name']}-a{k}-{n_games:05d}"
            else:  # a requested seed: never an eval-window game
                n_seeded += 1
                is_eval, probe = False, req["mode"] == "probe"
                seed = req["seed"]
                gid = f"rl_{cfg['name']}-a{k}-seed{n_seeded:04d}"
            greedy = is_eval or probe
            assert net is not None  # the loop waits until weights load
            policy = NetPolicy(
                net,
                phases=phases,
                greedy=greedy,
                record=not greedy,
                seed=rs,
                version=version,
                drop_p=0.0 if greedy else drop_p,
            )
            expert = Expert(
                seed=rs,
                plan_budget=cfg["budget"],
                n_build=cfg["n_build"],
                shop_cfg=cfg.get("shop_cfg") or {},
            )
            if policy.feat_version >= 3:  # every legal move a candidate (ADR 0003)
                from balatro_rl.legal import WideGenerator

                expert = WideGenerator(expert)
            rs += 1
            runner = GameRunner(client, expert, policy, stop=stop_ev.is_set)
            try:
                res = runner.play(cfg["deck"], cfg["stake"], gid, seed=seed)
                out_q.put(
                    {
                        "type": "game",
                        "eval": is_eval,
                        "probe": probe,
                        "seeded": req,
                        "version": version,
                        "rec": res.to_json(),
                        "steps": policy.steps,
                        "worker": k,
                    }
                )
            except Aborted:
                break
            except Exception as e:  # noqa: BLE001 - infra: game not counted
                msg = (
                    str(e)[:300]
                    if isinstance(e, (InfraError, ConnectionError, RuntimeError))
                    else "crash: " + traceback.format_exc()[-1500:]
                )
                out_q.put(
                    {
                        "type": "infra",
                        "worker": k,
                        "game_id": gid,
                        "msg": msg,
                        "seeded": req,
                    }
                )
                ok = False
                for _ in range(2):
                    try:
                        inst.restart()
                        client = Client(inst.port, timeout=60.0)
                        ok = True
                        break
                    except Exception as e2:  # noqa: BLE001
                        out_q.put({"type": "log", "msg": f"a{k} restart failed: {e2}"})
                        time.sleep(5)
                if not ok:
                    break
    finally:
        inst.stop()
        out_q.put({"type": "done", "worker": k})


# ---------------------------------------------------------------------------
# learner
# ---------------------------------------------------------------------------


def gae(
    games: list[dict], values: np.ndarray, lam: float, shaping: float
) -> tuple[np.ndarray, np.ndarray]:
    """Advantages and returns over the concatenated steps of `games`."""
    adv = np.zeros(len(values), dtype=np.float32)
    o = 0
    for g in games:
        steps = g["steps"]
        T = len(steps)
        won = 1.0 if g["rec"]["won"] else 0.0
        last = 0.0
        for t in range(T - 1, -1, -1):
            v = values[o + t]
            if t == T - 1:
                r = won - shaping * steps[t]["prog"]  # Phi(terminal) = 0
                v_next = 0.0
            else:
                r = shaping * (steps[t + 1]["prog"] - steps[t]["prog"])
                v_next = values[o + t + 1]
            delta = r + v_next - v
            last = delta + lam * last
            adv[o + t] = last
        o += T
    return adv, adv + values


PHASE_KEYS = ("SHOP", "SMODS_BOOSTER_OPENED", "BLIND_SELECT", "SELECTING_HAND")
CALIB_BINS = 10


def value_report(games: list[dict], values: np.ndarray, shaping: float) -> dict:
    """How well the critic (before this update) predicts the outcome of the games it is about to train on.

    The Monte Carlo return from decision t is G_t = won - shaping * prog_t (the shaping telescopes), so
    V_t + shaping * prog_t is the critic's estimate of P(win | s_t).

    - `ev`: explained variance of G by V, 1 - Var(G - V) / Var(G) (None when every game ended the same way).
      Near 0: the critic predicts no better than the mean and the advantages are mostly noise. Measured
      against the Monte Carlo return, not the lambda-return, which is built from V itself.
    - `calib`: reliability data, counts [n, sum of predicted P(win), wins], over decision points:
      `bins` by predicted P(win) in tenths, `ante` by the ante the decision was made in (1..8).
    """
    won = (
        np.concatenate(
            [np.full(len(g["steps"]), float(bool(g["rec"]["won"]))) for g in games]
        )
        if games
        else np.zeros(0)
    )
    prog = np.array([s["prog"] for g in games for s in g["steps"]], dtype=np.float64)
    v = np.asarray(values, dtype=np.float64)
    out: dict = {"ev": None, "calib": None}
    if not len(v):
        return out
    G = won - shaping * prog
    var_g = float(G.var())
    if var_g > 1e-8:
        out["ev"] = round(1.0 - float((G - v).var()) / var_g, 4)
    p = np.clip(v + shaping * prog, 0.0, 1.0)
    ante = np.clip((np.rint(prog * 24).astype(int) // 3) + 1, 1, 8)

    def table(keys: np.ndarray, size: int) -> list[list[float]]:
        return [
            [int(m.sum()), round(float(p[m].sum()), 3), int(won[m].sum())]
            for m in (keys == i for i in range(size))
        ]

    out["calib"] = {
        "bins": table(
            np.minimum((p * CALIB_BINS).astype(int), CALIB_BINS - 1), CALIB_BINS
        ),
        "ante": table(ante - 1, 8),
    }
    return out


def phase_report(
    phase: np.ndarray, dev: np.ndarray, ph_stats: dict[str, np.ndarray]
) -> dict:
    """Per-phase PPO statistics: {phase: {steps, dev_rate, ent, kl_bc, approx_kl, clipfrac}}.

    `phase` and `dev` are per decision point; `ph_stats` holds per-phase sums over every minibatch sample of
    every epoch (key "n" the sample counts), so each value is a mean over the samples seen in that phase.
    Phases with no decision point in the batch are left out.
    """
    out = {}
    for i, key in enumerate(PHASE_KEYS):
        m = phase == i
        steps = int(m.sum())
        if not steps:
            continue
        c = ph_stats["n"][i]
        known = m & (dev >= 0)  # -1: a light decision, no expert choice
        row = {
            "steps": steps,
            "dev_rate": round(float(dev[known].mean()), 4) if known.any() else None,
        }
        for k in ("ent", "kl_bc", "approx_kl", "clipfrac"):
            row[k] = round(float(ph_stats[k][i] / c), 5) if c else None
        out[key] = row
    return out


def decay(start: float, half: float, floor: float, t: float) -> float:
    """Half-life with a floor (issue #12): floor + (start - floor) * 2^(-t/half); half <= 0: constant."""
    if half <= 0:
        return start
    return floor + (start - floor) * 2.0 ** (-t / half)


class Learner:
    def __init__(self, args):
        import torch
        from balatro_rl.policy_net import (
            build_torch_net,
            feat_version_of_state,
            load_state_into,
        )

        self.torch = torch
        self.args = args
        self.dir = ROOT / "runs/rl" / args.name
        self.dir.mkdir(parents=True, exist_ok=True)
        self.dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        torch.set_num_threads(2)
        ck = self.dir / "ckpt.pt"
        resume = args.resume and ck.exists()
        self.resumed = resume
        src = torch.load(ck if resume else ROOT / args.init, map_location=self.dev)
        src_sd = src.get("net") or src.get("state_dict")
        # feature version: the checkpoint's (resume) or --feat-version (0 = the init's)
        fv = (
            feat_version_of_state(src_sd)
            if resume or not getattr(args, "feat_version", 0)
            else args.feat_version
        )
        self.feat_version = fv
        self.net = build_torch_net(feat_version=fv).to(self.dev)
        self.ref = build_torch_net(feat_version=fv).to(self.dev)
        self.version = 0
        self.counters = Counter()
        if resume:
            st = src
            self.net.load_state_dict(st["net"])
            self.ref.load_state_dict(st["ref"])
            self.version = st["version"]
            self.counters = Counter(st.get("counters", {}))
            self.opt = self.make_opt()
            self.opt.load_state_dict(st["opt"])
            print(f"resumed v{self.version} from {ck}", flush=True)
        else:
            # a BC net.pt ({"state_dict"}) or another run's ckpt.pt ({"net", "ref"}):
            # the policy starts there, the KL anchor stays the BC policy
            init = src
            load_state_into(self.net, init.get("state_dict") or init["net"])
            if getattr(args, "ref", ""):
                r = torch.load(ROOT / args.ref, map_location=self.dev)
                load_state_into(self.ref, r.get("state_dict") or r["net"])
            else:
                load_state_into(
                    self.ref, init.get("ref") or init.get("state_dict") or init["net"]
                )
            self.opt = self.make_opt()
        for p in self.ref.parameters():
            p.requires_grad_(False)
        self.opt.param_groups[0]["lr"] = args.lr
        self.opt.param_groups[1]["lr"] = args.vlr
        self.publish()

    def make_opt(self):
        return self.torch.optim.Adam(
            [
                {"params": list(self.net.policy_parameters()), "lr": self.args.lr},
                {"params": list(self.net.value_parameters()), "lr": self.args.vlr},
            ]
        )

    def coefs(self) -> dict:
        """Coefficients in force at the current clock (training games consumed)."""
        a, t = self.args, float(self.counters["train_games"])
        out = {
            "c_ent": decay(a.ent, a.ent_half, a.ent_floor, t),
            "c_kl": decay(a.kl_bc, a.kl_half, a.kl_floor, t),
            "drop_p": 0.0,
        }
        if self.feat_version >= 3 and a.drop_start > 0:
            # half-life form on (1 - p): from drop_start toward drop_ceil
            out["drop_p"] = 1.0 - decay(
                1.0 - a.drop_start, a.drop_half, 1.0 - a.drop_ceil, t
            )
        return {k: round(v, 5) for k, v in out.items()}

    def publish(self) -> None:
        from balatro_rl.policy_net import export_npz

        name = f"policy_v{self.version}.npz"
        export_npz(
            self.net,
            self.dir / name,
            {"phases": self.args.phases, "version": self.version, "source": "ppo"},
        )
        tmp = self.dir / "latest.json.tmp"
        tmp.write_text(
            json.dumps(
                {
                    "version": self.version,
                    "path": name,
                    "drop_p": self.coefs()["drop_p"],
                }
            )
        )
        tmp.replace(self.dir / "latest.json")
        old = self.dir / f"policy_v{self.version - 3}.npz"
        if self.version - 3 >= 0 and (self.version - 3) % 10 != 0 and old.exists():
            old.unlink()

    def save(self) -> None:
        st = {
            "net": self.net.state_dict(),
            "ref": self.ref.state_dict(),
            "opt": self.opt.state_dict(),
            "version": self.version,
            "counters": dict(self.counters),
            "args": vars(self.args),
        }
        tmp = self.dir / "ckpt.pt.tmp"
        self.torch.save(st, tmp)
        tmp.replace(self.dir / "ckpt.pt")
        if self.version % 10 == 0:
            self.torch.save(st, self.dir / f"ckpt_v{self.version}.pt")

    def update(self, games: list[dict]) -> dict:
        torch = self.torch
        from balatro_rl.dataset import Ragged, bucket_batches
        from balatro_rl.policy_net import to_torch_batch

        a = self.args
        wide = self.feat_version >= 3
        co = self.coefs()
        t_upd0 = time.time()
        if self.dev.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.dev)
        R = Ragged()
        for g in games:
            for s in g["steps"]:
                R.add(
                    s["f"],
                    a=s["a"],
                    logp=s["logp"],
                    dev=-1 if s["expert"] < 0 else int(s["a"] != s["expert"]),
                    ph=PHASE_KEYS.index(s["phase"])
                    if s.get("phase") in PHASE_KEYS
                    else 0,
                    drop=int(s.get("drop", False)),
                )
        data = R.freeze(cx_dtype=np.float16 if wide else np.float32)
        n = len(data)
        nk = data.a["nk"]

        def batches(rng):
            if (
                wide
            ):  # grouped by K (ADR 0003): a shop row is never padded to a play's K
                return bucket_batches(
                    nk, rng, max_rows=a.minibatch, cand_budget=a.cand_budget
                )
            perm = rng.permutation(n)
            return [perm[s : s + a.minibatch] for s in range(0, n, a.minibatch)]

        act = data.col("a")
        phase = data.col("ph").astype(np.int64)
        n_ph = len(PHASE_KEYS)
        ph_stats = {
            k: np.zeros(n_ph) for k in ("n", "ent", "kl_bc", "approx_kl", "clipfrac")
        }
        old_logp = data.col("logp").astype(np.float32)
        # values with the current critic
        vals = np.zeros(n, dtype=np.float32)
        self.net.eval()
        with torch.no_grad():
            for idx in batches(np.random.default_rng(0)):
                _, v = self.net(to_torch_batch(data.batch(idx), self.dev))
                vals[idx] = v.cpu().numpy()
        self.net.train()
        adv, ret = gae(games, vals, a.lam, a.shaping)
        adv_n = (adv - adv.mean()) / (adv.std() + 1e-8)
        stats: dict[str, float] = defaultdict(float)
        nb = 0
        rng = np.random.default_rng(self.version)
        t_learn0 = time.time()
        epochs_run = 0
        opt_steps = 0
        for ep in range(a.epochs):
            ep_kl, ep_nb = 0.0, 0
            ep_batches = [idx for idx in batches(rng) if wide or len(idx) >= 32]
            acc_rows = (
                0  # --accum-rows: rows whose gradients are summed into the next step
            )
            self.opt.zero_grad()
            for bi, idx in enumerate(ep_batches):
                b = to_torch_batch(data.batch(idx), self.dev)
                logits, v = self.net(b)
                logp_all = torch.log_softmax(logits, dim=1)
                at = torch.as_tensor(act[idx], device=self.dev)
                logp = logp_all.gather(1, at[:, None]).squeeze(1)
                olp = torch.as_tensor(old_logp[idx], device=self.dev)
                A = torch.as_tensor(adv_n[idx], device=self.dev)
                ratio = torch.exp(logp - olp)
                pg = -torch.min(
                    ratio * A, ratio.clamp(1 - a.clip, 1 + a.clip) * A
                ).mean()
                vloss = ((v - torch.as_tensor(ret[idx], device=self.dev)) ** 2).mean()
                m = b["cm"] > 0
                p_all = logp_all.exp()
                ent_i = -(
                    torch.where(m, p_all * logp_all, torch.zeros_like(p_all))
                ).sum(1)
                ent = ent_i.mean()
                if a.ent_norm:  # H / log K (issue #12): comparable from K = 2 to 1,024
                    kk = m.sum(1).float()
                    ent_n = torch.where(
                        kk > 1,
                        ent_i / torch.log(kk.clamp(min=2.0)),
                        torch.zeros_like(ent_i),
                    ).mean()
                else:
                    ent_n = ent
                with torch.no_grad():
                    ref_logits, _ = self.ref(b)
                ref_lp = torch.log_softmax(ref_logits, dim=1)
                kl_ref_i = (
                    torch.where(m, p_all * (logp_all - ref_lp), torch.zeros_like(p_all))
                ).sum(1)
                kl_ref = kl_ref_i.mean()
                if self.version < a.value_warmup:
                    loss = a.vcoef * vloss  # critic warm-up: policy stays the BC policy
                else:
                    loss = (
                        pg + a.vcoef * vloss - co["c_ent"] * ent_n + co["c_kl"] * kl_ref
                    )
                if wide:  # minibatches differ in rows: weight by size
                    loss = loss * (len(idx) / a.minibatch)
                loss.backward()
                acc_rows += len(idx)
                # Adam normalises the step, so weighting a small K-bucket's loss barely
                # shrinks its step: with --accum-rows, buckets add their gradients until
                # they cover that many rows and take one step together, as one ppo3
                # minibatch would
                if acc_rows >= a.accum_rows or bi == len(ep_batches) - 1:
                    torch.nn.utils.clip_grad_norm_(self.net.parameters(), a.max_grad)
                    self.opt.step()
                    self.opt.zero_grad()
                    acc_rows = 0
                    opt_steps += 1
                with torch.no_grad():
                    akl_i = (ratio - 1) - torch.log(ratio)
                    clip_i = ((ratio - 1).abs() > a.clip).float()
                    stats["pg"] += float(pg)
                    stats["vloss"] += float(vloss)
                    stats["ent"] += float(ent)
                    stats["ent_norm"] += float(ent_n)
                    stats["kl_bc"] += float(kl_ref)
                    stats["approx_kl"] += float(akl_i.mean())
                    ep_kl += float(akl_i.mean())
                    ep_nb += 1
                    stats["clipfrac"] += float(clip_i.mean())
                    ph_b = phase[idx]
                    ph_stats["n"] += np.bincount(ph_b, minlength=n_ph)
                    for key, vec in (
                        ("ent", ent_i),
                        ("kl_bc", kl_ref_i),
                        ("approx_kl", akl_i),
                        ("clipfrac", clip_i),
                    ):
                        ph_stats[key] += np.bincount(
                            ph_b, weights=vec.double().cpu().numpy(), minlength=n_ph
                        )
                nb += 1
            epochs_run += 1
            # target-KL early stop: end this update once an epoch has moved the policy
            # 1.5x past the target (critic warm-up updates leave the policy alone)
            if (
                a.target_kl > 0
                and self.version >= a.value_warmup
                and ep_kl / max(1, ep_nb) > 1.5 * a.target_kl
            ):
                break
        out: dict[str, Any] = {k: round(v / max(1, nb), 5) for k, v in stats.items()}
        out["epochs_run"] = epochs_run
        out["opt_steps"] = opt_steps
        self.counters["since_snap"] += 1
        if a.snap_every and self.counters["since_snap"] >= a.snap_every:
            # snapshot anchor (issue #12): the KL target is a recent copy of the policy
            self.ref.load_state_dict(self.net.state_dict())
            self.counters["since_snap"] = 0
            out["snap_refresh"] = 1
        out.update(
            {
                **co,
                "learn_s": round(time.time() - t_learn0, 1),
                "update_total_s": round(time.time() - t_upd0, 1),
                "minibatches": nb,
                "gpu_peak_mib": (
                    round(torch.cuda.max_memory_allocated(self.dev) / 2**20)
                    if self.dev.type == "cuda"
                    else None
                ),
                "k_p50": int(np.median(nk)),
                "k_p99": int(np.percentile(nk, 99)),
                "k_max": int(nk.max()),
                "drop_rate": round(float(data.col("drop").mean()), 4),
                "steps": n,
                "adv_std": round(float(adv.std()), 4),
                "v_mean": round(float(vals.mean()), 4),
                "ret_mean": round(float(ret.mean()), 4),
                "dev_rate": (
                    round(float(dv[dv >= 0].mean()), 4)
                    if ((dv := data.col("dev")) >= 0).any()
                    else None
                ),
                "phase": phase_report(phase, data.col("dev"), ph_stats),
                **value_report(games, vals, a.shaping),
            }
        )
        self.version += 1
        self.publish()
        self.save()
        return out


def summarize_games(recs: list[dict]) -> dict:
    n = len(recs)
    w = sum(1 for r in recs if r["won"])
    lo, hi = wilson(w, n)
    return {
        "games": n,
        "wins": w,
        "win_rate": round(w / n, 4) if n else 0.0,
        "ci95": [round(lo, 4), round(hi, 4)],
        "mean_ante": round(sum(r["ante"] for r in recs) / n, 3) if n else 0.0,
        "death_ante": dict(
            sorted(Counter(r["ante"] for r in recs if not r["won"]).items())
        ),
    }


def log_event(run_dir: Path, kind: str, ts: float | None = None, **fields) -> None:
    """Append a start / resume / stop record to runs/rl/<name>/events.jsonl (dashboard annotations)."""
    with open(run_dir / "events.jsonl", "a") as f:
        f.write(
            json.dumps(
                {
                    "ts": round(ts if ts is not None else time.time(), 1),
                    "kind": kind,
                    **fields,
                }
            )
            + "\n"
        )


def write_status(run_dir: Path, status: dict) -> None:
    """Atomically replace runs/rl/<name>/status.json, the dashboard's heartbeat (best effort)."""
    tmp = run_dir / "status.json.tmp"
    try:
        tmp.write_text(json.dumps(status))
        tmp.replace(run_dir / "status.json")
    except OSError:
        pass


def start_dashboard(args) -> None:
    """Serve the dashboard read-only from this process on a daemon thread; a busy port only logs.

    The control panel (and its reasoning rounds) belongs to scripts/dashboard.py alone.
    """
    from balatro_rl.dashboard import serve_in_thread

    try:
        srv = serve_in_thread(
            ROOT / "runs",
            host=args.dashboard_host,
            port=args.dashboard,
            default_run=args.name,
            controls=False,
        )
    except OSError as e:
        print(
            f"[{args.name}] dashboard off ({args.dashboard_host}:{args.dashboard}: {e})",
            flush=True,
        )
        return
    print(
        f"[{args.name}] dashboard http://{args.dashboard_host}:{srv.server_port}/?run={args.name}",
        flush=True,
    )


NOT_HPARAMS = ("name", "resume", "dashboard", "dashboard_host", "watch", "watch_speed")
MAX_INSTANCES = 16  # actor k uses ports 20000 + 125 k ..; 16 actors stay below scripts/watch.py's 24000
# code that never changes what training does (excluded from the code fingerprint)
_NOT_TRAINING_CODE = (
    ":(exclude)src/balatro_rl/dashboard",
    ":(exclude)scripts/dashboard.py",
    ":(exclude)scripts/watch.py",
)


def hparams_of(args_or_cfg: dict) -> dict:
    return {k: v for k, v in args_or_cfg.items() if k not in NOT_HPARAMS}


def code_version() -> dict | None:
    """The bot code a run segment trains with: HEAD plus a fingerprint of uncommitted training code.

    The dashboard marks a start / resume whose code differs from the previous one as a change.
    """

    def git(*a: str) -> str:
        return subprocess.run(
            ["git", *a], cwd=ROOT, capture_output=True, text=True, timeout=10
        ).stdout

    try:
        commit = git("rev-parse", "--short", "HEAD").strip()
        if not commit:
            return None
        spec = ("--", "src", "scripts", *_NOT_TRAINING_CODE)
        diff = git("diff", "HEAD", *spec)
        files = git("diff", "HEAD", "--name-only", *spec).split()
        new = git("ls-files", "--others", "--exclude-standard", *spec).split()
        h = hashlib.sha1(diff.encode())
        for f in sorted(new):
            h.update(f.encode())
            h.update((ROOT / f).read_bytes())
        return {
            "commit": commit,
            "subject": git("log", "-1", "--format=%s").strip()[:120],
            "dirty": sorted(files + new)[:40],
            "fingerprint": h.hexdigest()[:10] if (diff or new) else "",
        }
    except (OSError, subprocess.SubprocessError):
        return None


def read_control(run_dir: Path) -> dict:
    try:
        c = json.loads((run_dir / "control.json").read_text())
        return c if isinstance(c, dict) else {}
    except (OSError, ValueError):
        return {}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--init", default="runs/bc/bc1/net.pt")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--instances", type=int, default=12)
    ap.add_argument("--deck", default="RED")
    ap.add_argument("--stake", default="WHITE")
    ap.add_argument("--phases", default="SHOP,SMODS_BOOSTER_OPENED,BLIND_SELECT")
    ap.add_argument("--budget", type=float, default=0.8)
    ap.add_argument("--n-build", type=int, default=16)
    ap.add_argument(
        "--expert-cfg",
        default="",
        help="shop.Valuer switches for the candidate generator: JSON or runs/cfg/<name>",
    )
    ap.add_argument(
        "--feat-version",
        type=int,
        default=0,
        help="network input version (0 = that of --init)",
    )
    ap.add_argument(
        "--ref",
        default="",
        help="KL anchor (BC net.pt); default: the init's ref / the init itself",
    )
    ap.add_argument("--games-per-update", type=int, default=48)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--minibatch", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=1e-4, help="policy learning rate")
    ap.add_argument("--vlr", type=float, default=3e-4, help="critic learning rate")
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--vcoef", type=float, default=0.5)
    ap.add_argument(
        "--ent",
        type=float,
        default=0.002,
        help="entropy coefficient (start of its schedule)",
    )
    ap.add_argument(
        "--ent-half",
        type=float,
        default=0,
        help="entropy half-life in training games (0 = constant)",
    )
    ap.add_argument("--ent-floor", type=float, default=0.0)
    ap.add_argument(
        "--ent-norm",
        action="store_true",
        help="normalised entropy H / log K (issue #12)",
    )
    ap.add_argument(
        "--kl-bc",
        type=float,
        default=0.05,
        help="KL-anchor coefficient (start of its schedule)",
    )
    ap.add_argument(
        "--kl-half",
        type=float,
        default=0,
        help="KL half-life in training games (0 = constant)",
    )
    ap.add_argument("--kl-floor", type=float, default=0.0)
    ap.add_argument(
        "--snap-every",
        type=int,
        default=0,
        help="copy the policy into the KL anchor every N updates (0 = fixed anchor)",
    )
    ap.add_argument(
        "--drop-start",
        type=float,
        default=0.0,
        help="heuristic dropout at clock 0 (feature v3)",
    )
    ap.add_argument("--drop-ceil", type=float, default=0.8)
    ap.add_argument("--drop-half", type=float, default=8000)
    ap.add_argument(
        "--cand-budget",
        type=int,
        default=65536,
        help="feature v3: rows x K per minibatch at most (minibatches grouped by K)",
    )
    ap.add_argument(
        "--accum-rows",
        type=int,
        default=0,
        help="sum minibatch gradients until they cover this many rows, then step once "
        "(0 = step every minibatch; feature v3 K-buckets are small, so 1024 matches ppo3's steps)",
    )
    ap.add_argument(
        "--target-kl",
        type=float,
        default=0.0,
        help="stop an update's epochs once one epoch's mean approx_kl exceeds 1.5x this (0 = off)",
    )
    ap.add_argument("--lam", type=float, default=0.95)
    ap.add_argument("--shaping", type=float, default=0.0)
    ap.add_argument("--max-grad", type=float, default=0.5)
    ap.add_argument(
        "--value-warmup",
        type=int,
        default=3,
        help="first k updates train only the critic",
    )
    ap.add_argument(
        "--eval-every",
        type=int,
        default=4,
        help="every k-th game per actor is a greedy eval game (0 = none)",
    )
    ap.add_argument("--eval-window", type=int, default=60)
    ap.add_argument(
        "--replay-every",
        type=int,
        default=0,
        help="after every N fresh-seed training games, queue a replay cycle of hard seeds (0 = off)",
    )
    ap.add_argument(
        "--replay-games", type=int, default=96, help="games in one replay cycle"
    )
    ap.add_argument(
        "--replay-max", type=int, default=3, help="replays of one hard seed at most"
    )
    ap.add_argument("--max-updates", type=int, default=100000)
    ap.add_argument(
        "--dashboard",
        type=int,
        default=0,
        help="also serve the dashboard (read-only) on this port; 0 = off (default). scripts/dashboard.py "
        "serves it with the control panel",
    )
    ap.add_argument(
        "--dashboard-host",
        default="127.0.0.1",
        help="dashboard bind address (0.0.0.0 = network)",
    )
    ap.add_argument(
        "--watch",
        action="store_true",
        help="show actor 0's game in a window (its games run slower)",
    )
    ap.add_argument(
        "--watch-speed",
        type=float,
        default=2.0,
        help="game speed of the --watch window",
    )
    args = ap.parse_args()
    if args.instances > MAX_INSTANCES:
        raise SystemExit(f"at most {MAX_INSTANCES} instances")
    from balatro_rl.hard_cases import MAX_REPLAY_SHARE

    if (
        args.replay_every
        and args.replay_games / (args.replay_every + args.replay_games)
        > MAX_REPLAY_SHARE + 1e-9
    ):
        raise SystemExit(
            f"replay cycles would be {args.replay_games}/{args.replay_every + args.replay_games} of training; "
            f"hard cases are capped at {MAX_REPLAY_SHARE:.0%}"
        )
    run_dir = ROOT / "runs/rl" / args.name
    if args.resume:
        saved = json.loads((run_dir / "config.json").read_text())
        for k in ("deck", "stake", "phases"):
            setattr(args, k, saved[k] if k != "phases" else ",".join(saved[k]))
        if not (
            run_dir / "events.jsonl"
        ).exists():  # run from before events.jsonl: record its original start
            log_event(
                run_dir,
                "start",
                ts=(run_dir / "config.json").stat().st_mtime,
                version=0,
                init=saved.get("init"),
                hparams=hparams_of(saved),
            )
    args.phases = [p for p in args.phases.split(",") if p]
    spec = (args.expert_cfg or "").strip()
    if args.resume and not spec:
        saved_cfg = saved.get("shop_cfg") or {}
        args.shop_cfg = saved_cfg
    elif spec.startswith("{"):
        args.shop_cfg = json.loads(spec)
    elif spec:
        args.shop_cfg = json.loads((ROOT / "runs/cfg" / f"{spec}.json").read_text())
    else:
        args.shop_cfg = {}
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps(vars(args), indent=1))
    learner = Learner(args)
    log_event(
        run_dir,
        "resume" if learner.resumed else "start",
        version=learner.version,
        init=args.init,
        hparams=hparams_of(vars(args)),
        code=code_version(),
        train_games=learner.counters["train_games"],
    )
    if args.dashboard:
        start_dashboard(args)

    ctx = mp.get_context("spawn")
    stop_ev = ctx.Event()
    out_q = ctx.Queue()
    signal.signal(signal.SIGTERM, lambda *_: stop_ev.set())
    signal.signal(signal.SIGINT, lambda *_: stop_ev.set())
    cfg = {
        "name": args.name,
        "deck": args.deck,
        "stake": args.stake,
        "phases": args.phases,
        "budget": args.budget,
        "n_build": args.n_build,
        "eval_every": args.eval_every,
        "shop_cfg": args.shop_cfg,
        "watch_speed": args.watch_speed if args.watch else 0,
    }
    seed_q = ctx.Queue()
    actors: dict[int, tuple] = {}  # k -> (process, retire event)

    def spawn(k: int) -> None:
        if k in actors:
            actors[k][0].join(timeout=1)
        retire = ctx.Event()
        p = ctx.Process(
            target=actor, args=(k, cfg, out_q, stop_ev, retire, seed_q), daemon=False
        )
        p.start()
        actors[k] = (p, retire)

    def alive() -> list[int]:
        return [k for k, (p, _) in actors.items() if p.is_alive()]

    def rescale(want: int) -> None:
        """Bring the number of working (not retiring) actors to `want`."""
        working = [k for k in alive() if not actors[k][1].is_set()]
        retiring = [k for k in alive() if actors[k][1].is_set()]
        for k in retiring[: max(0, want - len(working))]:  # un-retire before spawning
            actors[k][1].clear()
            working.append(k)
        free = [k for k in range(MAX_INSTANCES) if k not in alive()]
        for k in free[: max(0, want - len(working))]:
            spawn(k)
        for k in sorted(working, reverse=True)[: max(0, len(working) - want)]:
            actors[k][1].set()  # finishes its game, then exits

    for k in range(args.instances):
        spawn(k)
        time.sleep(
            2.0
        )  # Lovely wipes its shared dump dir at init: staggered starts avoid the race
    target = args.instances
    control_rev = read_control(run_dir).get("rev", 0)
    (run_dir / "control.json").write_text(
        json.dumps({"instances": target, "rev": control_rev})
    )
    from balatro_rl.hard_cases import HardCases
    from balatro_rl.seed_queue import SeedQueue

    seed_queue = SeedQueue(run_dir)
    hard = HardCases(run_dir, max_replays=args.replay_max)
    seeds_out: Counter = (
        Counter()
    )  # (batch, seed) -> games handed to actors and not finished yet
    print(
        f"[{args.name}] {args.instances} actors, deck {args.deck}, phases {args.phases}, v{learner.version}",
        flush=True,
    )
    train_f = open(ROOT / "runs/eval" / f"rl_{args.name}_train.jsonl", "a")
    eval_f = open(ROOT / "runs/eval" / f"rl_{args.name}_eval.jsonl", "a")
    probe_f = open(ROOT / "runs/eval" / f"rl_{args.name}_probe.jsonl", "a")
    metrics_f = open(run_dir / "metrics.jsonl", "a")
    buf: list[dict] = []
    eval_buf: list[dict] = []
    recent = deque(maxlen=200)
    t_start = time.time()
    t_upd = time.time()
    t_last_update = None
    t_beat = 0.0
    n_train_games = learner.counters["train_games"]

    def beat(state: str) -> None:
        nonlocal t_beat
        t_beat = time.time()
        write_status(
            run_dir,
            {
                "state": state,
                "pid": os.getpid(),
                "started": t_start,
                "updated": t_beat,
                "version": learner.version,
                "instances": target,
                "actors_alive": len(alive()),
                "actors_retiring": sum(1 for k in alive() if actors[k][1].is_set()),
                "max_instances": MAX_INSTANCES,
                "buffer_games": len(buf),
                "games_per_update": args.games_per_update,
                "eval_buffer": len(eval_buf),
                "eval_window": args.eval_window,
                "train_games": n_train_games,
                "eval_games": learner.counters["eval_games"],
                "infra": learner.counters["infra"],
                "last_update": t_last_update,
            },
        )

    def feed_seeds() -> None:
        """Keep up to two queued games per working actor in `seed_q` (actors take them before regular games)."""
        pending = seed_queue.pending()
        live = {(p["batch"], p["seed"]) for p in pending}
        if any(
            n > 0 and k not in live for k, n in seeds_out.items()
        ):  # the queue was cleared
            while True:  # take back what no actor has picked up yet (games in progress still finish)
                try:
                    u = seed_q.get_nowait()
                except (queue.Empty, OSError, ValueError):
                    break
                seeds_out[(u["batch"], u["seed"])] -= 1
            for k in [k for k in seeds_out if k not in live]:
                del seeds_out[k]
        room = 2 * sum(1 for k in alive() if not actors[k][1].is_set()) - sum(
            seeds_out.values()
        )
        for p in pending:
            if room <= 0:
                break
            k = (p["batch"], p["seed"])
            give = min(room, p["left"] - seeds_out[k])
            for _ in range(give):
                seed_q.put(
                    {
                        "batch": p["batch"],
                        "seed": p["seed"],
                        "mode": p["mode"],
                        "kind": p.get("kind"),
                    }
                )
            seeds_out[k] += max(0, give)
            room -= max(0, give)

    def poll_control() -> None:
        nonlocal target, control_rev
        c = read_control(run_dir)
        want = c.get("instances")
        if (
            c.get("rev", control_rev) != control_rev
            and isinstance(want, int)
            and 1 <= want <= MAX_INSTANCES
        ):
            control_rev, target = c["rev"], want
            rescale(target)
            print(f"  control: {target} actors", flush=True)
        feed_seeds()

    def maybe_replay_cycle() -> None:
        """Queue a replay cycle once `--replay-every` fresh-seed training games have passed since the last."""
        if (
            not args.replay_every
            or learner.counters["fresh_since_cycle"] < args.replay_every
        ):
            return
        if any(p.get("kind") == "hard" for p in seed_queue.pending()):
            return  # the last cycle is not finished yet
        picks = hard.pick(args.replay_games)
        if not picks:
            return  # nothing hard yet: keep counting
        req = seed_queue.add_counts(picks, "train", "hard")
        learner.counters["fresh_since_cycle"] = 0
        learner.counters["replay_cycles"] += 1
        log_event(
            run_dir,
            "replay_cycle",
            version=learner.version,
            batch=req["batch"],
            games=sum(picks.values()),
            seeds=len(picks),
            pool_active=len(hard.active()),
            train_games=n_train_games,
        )
        print(
            f"  replay cycle {req['batch']}: {sum(picks.values())} games on {len(picks)} hard seeds",
            flush=True,
        )
        feed_seeds()

    try:
        while True:
            if time.time() - t_beat >= 5:
                if not stop_ev.is_set():
                    poll_control()
                beat("stopping" if stop_ev.is_set() else "running")
            try:
                m = out_q.get(timeout=5)
            except queue.Empty:
                if not alive():
                    break
                continue
            if m.get("seeded") and m["type"] in (
                "game",
                "infra",
            ):  # a queued game played (or failed): count it
                u = (m["seeded"]["batch"], m["seeded"]["seed"])
                seed_queue.record(*u)
                if seeds_out[u] > 0:
                    seeds_out[u] -= 1
            if m["type"] == "game" and m.get(
                "probe"
            ):  # a requested greedy game: logged only
                rec = {
                    **m["rec"],
                    "version": m["version"],
                    "ts": round(time.time(), 1),
                    "batch": m["seeded"].get("batch"),
                    "mode": "probe",
                }
                probe_f.write(json.dumps(rec) + "\n")
                probe_f.flush()
            elif m["type"] == "game":
                rec = m["rec"]
                rec["version"] = m["version"]
                rec["eval"] = m["eval"]
                rec["ts"] = round(time.time(), 1)
                kind = (m.get("seeded") or {}).get("kind")
                if m.get("seeded"):
                    rec["seeded"] = {"batch": m["seeded"].get("batch"), "mode": "train"}
                    if kind:
                        rec["seeded"]["kind"] = kind
                if kind == "hard":
                    rec["replay"] = "hard"
                if m["eval"]:
                    eval_f.write(json.dumps(rec) + "\n")
                    eval_f.flush()
                    eval_buf.append(rec)
                    learner.counters["eval_games"] += 1
                    if len(eval_buf) >= args.eval_window:
                        vs = [r["version"] for r in eval_buf]
                        summ = {
                            "name": f"rl_{args.name}_eval_v{min(vs)}-{max(vs)}",
                            "policy": "net-greedy",
                            "deck": args.deck,
                            "stake": args.stake,
                            **summarize_games(eval_buf),
                            "versions": [min(vs), max(vs)],
                            "seeds": "random",
                            "infra_failures_total": learner.counters["infra"],
                            "hours": round((time.time() - t_start) / 3600, 2),
                            "time": time.strftime("%Y-%m-%d %H:%M:%S"),
                            "ts": round(time.time(), 1),
                            "note": f"PPO greedy eval games during training ({args.name})",
                        }
                        with open(run_dir / "eval.jsonl", "a") as f:
                            f.write(json.dumps(summ) + "\n")
                        with open(ROOT / "runs/eval_log.jsonl", "a") as f:
                            f.write(json.dumps(summ) + "\n")
                        print("EVAL " + json.dumps(summ), flush=True)
                        eval_buf = []
                else:
                    train_f.write(json.dumps(rec) + "\n")
                    train_f.flush()
                    if kind == "hard":
                        hard.record_replay(rec, m["seeded"].get("batch"))
                        learner.counters["replay_games"] += 1
                    elif not m.get("seeded"):  # a fresh-seed game
                        recent.append(rec)
                        hard.consider(rec)
                        learner.counters["fresh_since_cycle"] += 1
                        maybe_replay_cycle()
                    n_train_games += 1
                    learner.counters["train_games"] = n_train_games
                    if m["steps"]:
                        buf.append({"rec": rec, "steps": m["steps"]})
            elif m["type"] == "infra":
                learner.counters["infra"] += 1
                print(f"  infra {m['game_id']}: {m['msg'][:300]}", flush=True)
                if m["msg"].startswith(
                    "crash"
                ):  # the printed line cuts the traceback short
                    with open(ROOT / "runs/rl" / args.name / "crash.log", "a") as cf:
                        cf.write(
                            f"=== {m['game_id']} {time.strftime('%H:%M:%S')}\n{m['msg']}\n"
                        )
            elif m["type"] == "log":
                print("  " + m["msg"], flush=True)
            elif m["type"] == "done":
                if stop_ev.is_set() and not [k for k in alive() if k != m["worker"]]:
                    break
            if len(buf) >= args.games_per_update and not stop_ev.is_set():
                t0 = time.time()
                st = learner.update(buf)
                vers = Counter(g["rec"]["version"] for g in buf)
                rw = summarize_games([g["rec"] for g in buf])
                t_last_update = time.time()
                line = {
                    "version": learner.version,
                    "time": time.strftime("%H:%M:%S"),
                    "ts": round(t_last_update, 1),
                    "hours": round((time.time() - t_start) / 3600, 3),
                    "train_games": n_train_games,
                    "eval_games": learner.counters["eval_games"],
                    "infra": learner.counters["infra"],
                    "batch_games": len(buf),
                    "batch_replay": sum(1 for g in buf if g["rec"].get("replay")),
                    "replay_games": learner.counters["replay_games"],
                    "hard_active": len(hard.active()),
                    "batch_win_rate": rw["win_rate"],
                    "batch_mean_ante": rw["mean_ante"],
                    "recent200": summarize_games(list(recent)),
                    "stale": dict(vers),
                    "games_per_hour": round(
                        len(buf) / max(1e-6, (time.time() - t_upd) / 3600), 1
                    ),
                    "update_s": round(time.time() - t0, 1),
                    "decisions_per_s": round(
                        sum(g["rec"]["decisions"] for g in buf)
                        / max(1e-6, sum(g["rec"]["seconds"] for g in buf)),
                        3,
                    ),
                    "decide_share": round(
                        sum(g["rec"]["decide_seconds"] for g in buf)
                        / max(1e-6, sum(g["rec"]["seconds"] for g in buf)),
                        3,
                    ),
                    "game_s_p50": round(
                        float(np.median([g["rec"]["seconds"] for g in buf])), 1
                    ),
                    **st,
                }
                t_upd = time.time()
                metrics_f.write(json.dumps(line) + "\n")
                metrics_f.flush()
                print("UPDATE " + json.dumps(line), flush=True)
                buf = []
                if learner.version >= args.max_updates:
                    stop_ev.set()
    finally:
        stop_ev.set()
        beat("stopping")
        learner.counters["train_games"] = n_train_games
        learner.save()
        for p, _ in actors.values():
            p.join(timeout=90)
            if p.is_alive():
                p.terminate()
        train_f.close()
        eval_f.close()
        probe_f.close()
        metrics_f.close()
        beat("stopped")
        log_event(run_dir, "stop", version=learner.version, train_games=n_train_games)
        print(f"stopped at v{learner.version}", flush=True)


if __name__ == "__main__":
    main()
