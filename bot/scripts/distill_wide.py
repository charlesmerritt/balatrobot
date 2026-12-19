"""Rebuild the starting network for every-legal-move candidates (ADR 0003, point 8).

ppo3 was trained on the expert's narrow candidate sets with feature version 1. ppo4's net
sees every legal move with feature version 3. This script builds that net in two steps:

1. collect: actors play games with ppo3 *sampling* on the expert's own candidates (ppo3's
   state distribution). At every decision they also build the full legal set
   (`legal.WideGenerator`) and record its v3 features plus a target: ppo3's probabilities
   moved onto the legal moves (a split sequence gives its mass to its first call), and
   `--eps` spread evenly over the whole set ("near-zero mass on the rest"). Heuristic
   dropout is applied to the recorded features at `--drop` (0.2, issue #12).
   Shards: runs/bc/<name>/data/w<k>_<n>.npz.
2. fit: a v3 net warm-started from ppo3 (new input columns zero, so it starts as ppo3 on
   decisions where every candidate is scored), trained with cross-entropy to the targets
   on minibatches grouped by K. The critic is copied unchanged. Held-out games (by shard)
   report agreement with ppo3's argmax per phase, with and without dropout.

Writes runs/bc/<name>/{net.pt, policy.npz, metrics.json}. net.pt is {"net", "ref"} with
ref = the distilled net itself (ppo4's snapshot anchor starts there, issue #12).

    uv run python scripts/distill_wide.py collect --name wide1 --games 300 --instances 12
    uv run python scripts/distill_wide.py fit --name wide1
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import os
import signal
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from balatro_rl.actions import Decision

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

INIT = "runs/rl/ppo3/ckpt.pt"
TEACHER = "runs/rl/ppo3/policy_v43.npz"


# ---------------------------------------------------------------------------
# collect
# ---------------------------------------------------------------------------


class DistillPolicy:
    """Acts as ppo3 (sampled, on the expert's narrow set) and records wide targets."""

    name = "distill"

    def __init__(self, teacher, gen, drop: float, eps: float, rng):
        from balatro_rl.rl_policy import NetPolicy

        self.teacher = NetPolicy(
            teacher,
            phases=teacher.meta.get("phases"),
            greedy=False,
            seed=rng.randrange(1 << 30),
        )
        self.gen = gen
        self.drop = drop
        self.eps = eps
        self.rng = rng
        self.rows: list[tuple[dict, np.ndarray, str, bool]] = []

    def choose(self, dec: Decision) -> int:
        from balatro_rl.actions import Decision
        from balatro_rl.features import featurize
        from balatro_rl.legal import call_key
        from balatro_rl.policy_net import softmax

        wide = dec.candidates
        narrow = [a for a in self.gen.last_scored]
        pos = {call_key(*a.calls[0]): i for i, a in enumerate(wide)}
        # ppo3's distribution over its own candidates
        nd = Decision(dec.phase, dec.run, narrow, dec.summary, dec.info)
        if len(narrow) > 1 and dec.phase in self.teacher.phases:
            f1 = featurize(
                dec.phase,
                dec.summary,
                [a.to_json() for a in narrow],
                dec.info,
                version=1,
            )
            logits, _ = self.teacher.net.forward(f1)
            p = softmax(logits)
            u = self.rng.random()
            j = int(
                min(
                    np.searchsorted(np.cumsum(p), u * p.sum(), side="right"), len(p) - 1
                )
            )
        else:
            p = np.zeros(max(1, len(narrow)))
            j = self.teacher.expert.choose(nd) if narrow else 0
            p[j] = 1.0
        tgt = np.zeros(len(wide))
        for i, a in enumerate(narrow):
            w = pos.get(call_key(*a.calls[0]))
            if w is not None:
                tgt[w] += p[i]
        if tgt.sum() <= 0:  # nothing mapped (a banned move): no row
            return int(self.teacher.expert.choose(dec))
        tgt = (1 - self.eps) * tgt / tgt.sum() + self.eps / len(wide)
        chosen = pos.get(call_key(*narrow[j].calls[0])) if narrow else None
        if chosen is None:
            chosen = int(np.argmax(tgt))
        if len(wide) > 1:
            drop = self.rng.random() < self.drop
            f = featurize(
                dec.phase,
                dec.summary,
                [a.to_json() for a in wide],
                dec.info,
                version=3,
                drop=drop,
            )
            f["cx"] = f["cx"].astype(np.float16)
            self.rows.append((f, tgt.astype(np.float32), dec.phase, drop))
        return int(chosen)


def collect_actor(k: int, cfg: dict, stop_ev) -> None:
    signal.signal(signal.SIGTERM, lambda *_: stop_ev.set())
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    import random

    from balatro_rl.client import Client
    from balatro_rl.dataset import Ragged
    from balatro_rl.expert import Expert
    from balatro_rl.features import PHASES
    from balatro_rl.legal import WideGenerator
    from balatro_rl.policy_net import NumpyPolicy
    from balatro_rl.pool import NativeInstance, set_port_range
    from balatro_rl.runner import Aborted, GameRunner
    from balatro_rl.seeds import random_seed

    out_dir = ROOT / "runs/bc" / cfg["name"] / "data"
    set_port_range(28000 + 100 * k, 28000 + 100 * (k + 1))
    inst = NativeInstance(
        name=f"dw{k}", headless=True, fast=True, quiet_dt=True, idle_sleep=0.03
    )
    teacher = NumpyPolicy.load(ROOT / cfg["teacher"])
    rng = random.Random((os.getpid() * 7919 + int(time.time() * 1000)) % (1 << 30))
    log = open(out_dir / f"w{k}.log", "a")
    try:
        inst.start()
        client = Client(inst.port, timeout=60.0)
        n = 0
        while not stop_ev.is_set() and n < cfg["games_per_actor"]:
            gen = WideGenerator(
                Expert(
                    seed=rng.randrange(1 << 30), plan_budget=cfg["budget"], n_build=16
                )
            )
            pol = DistillPolicy(teacher, gen, cfg["drop"], cfg["eps"], rng)
            t0 = time.time()
            try:
                res = GameRunner(client, gen, pol, stop=stop_ev.is_set).play(
                    cfg["deck"], cfg["stake"], f"dw{k}-{n}", seed=random_seed()
                )
            except Aborted:
                break
            except Exception as e:  # noqa: BLE001 - infra: drop the game, restart the instance
                log.write(f"infra {e!r}\n")
                log.flush()
                inst.restart()
                client = Client(inst.port, timeout=60.0)
                continue
            R = Ragged()
            for f, tgt, ph, drop in pol.rows:
                R.add(f, ccols={"tgt": tgt}, phase=PHASES.index(ph), drop=int(drop))
            if len(R):
                R.freeze(cx_dtype=np.float16).save(out_dir / f"w{k}_{n:04d}.npz")
            log.write(
                json.dumps(
                    {
                        "game": n,
                        "won": res.won,
                        "ante": res.ante,
                        "rows": len(R),
                        "s": round(time.time() - t0, 1),
                        "decide_s": round(res.decide_seconds, 1),
                        "decisions": res.decisions,
                    }
                )
                + "\n"
            )
            log.flush()
            n += 1
    finally:
        inst.stop()


def collect(args) -> None:
    out_dir = ROOT / "runs/bc" / args.name / "data"
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = {
        "name": args.name,
        "teacher": args.teacher,
        "games_per_actor": math.ceil(args.games / args.instances),
        "drop": args.drop,
        "eps": args.eps,
        "deck": args.deck,
        "stake": args.stake,
        "budget": args.budget,
    }
    (out_dir.parent / "collect.json").write_text(json.dumps(cfg, indent=1))
    ctx = mp.get_context("spawn")
    stop_ev = ctx.Event()
    procs = [
        ctx.Process(target=collect_actor, args=(k, cfg, stop_ev))
        for k in range(args.instances)
    ]
    for p in procs:
        p.start()
        time.sleep(2)
    signal.signal(signal.SIGTERM, lambda *_: stop_ev.set())
    try:
        for p in procs:
            p.join()
    except KeyboardInterrupt:
        stop_ev.set()
        for p in procs:
            p.join()


# ---------------------------------------------------------------------------
# fit
# ---------------------------------------------------------------------------


def fit(args) -> None:
    import torch
    from balatro_rl.dataset import Frozen, bucket_batches, concat
    from balatro_rl.features import PHASES
    from balatro_rl.policy_net import (
        build_torch_net,
        export_npz,
        load_state_into,
        to_torch_batch,
    )

    base = ROOT / "runs/bc" / args.name
    shards = sorted((base / "data").glob("w*_*.npz"))
    rng = np.random.default_rng(0)
    held = set(
        rng.choice(len(shards), size=max(1, len(shards) // 20), replace=False).tolist()
    )
    tr = concat([Frozen.load(s) for i, s in enumerate(shards) if i not in held])
    te = concat([Frozen.load(s) for i, s in enumerate(shards) if i in held])
    print(
        f"{len(shards)} games: train {len(tr)} rows, held-out {len(te)} rows",
        flush=True,
    )
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    src = torch.load(ROOT / args.init, map_location=dev)
    net = build_torch_net(feat_version=3).to(dev)
    load_state_into(net, src.get("net") or src["state_dict"])
    opt = torch.optim.Adam(list(net.policy_parameters()), lr=args.lr)

    def evaluate(data) -> dict:
        net.eval()
        agree = defaultdict(lambda: [0, 0])
        ce_sum = 0.0
        with torch.no_grad():
            for idx in bucket_batches(
                data.a["nk"], np.random.default_rng(1), cand_budget=args.cand_budget
            ):
                b = to_torch_batch(data.batch(idx), dev)
                logits, _ = net(b)
                lp = torch.log_softmax(logits, 1)
                t = b["cc_tgt"]
                ce_sum += float(
                    -(t * torch.where(b["cm"] > 0, lp, torch.zeros_like(lp))).sum()
                )
                hit = (logits.argmax(1) == t.argmax(1)).cpu().numpy()
                ph = data.col("phase")[idx]
                dr = data.col("drop")[idx]
                for h, p_, d in zip(hit, ph, dr):
                    key = f"{PHASES[p_]}{'/drop' if d else ''}"
                    agree[key][0] += int(h)
                    agree[key][1] += 1
        net.train()
        return {
            "ce": round(ce_sum / max(1, len(data)), 4),
            **{k: round(v[0] / v[1], 4) for k, v in sorted(agree.items())},
            "n": {k: v[1] for k, v in sorted(agree.items())},
        }

    hist = [{"epoch": 0, "held_out": evaluate(te)}]
    print(json.dumps(hist[-1]), flush=True)
    for ep in range(1, args.epochs + 1):
        t0 = time.time()
        tot, nb = 0.0, 0
        for idx in bucket_batches(
            tr.a["nk"], np.random.default_rng(ep), cand_budget=args.cand_budget
        ):
            b = to_torch_batch(tr.batch(idx), dev)
            logits, _ = net(b)
            lp = torch.log_softmax(logits, 1)
            loss = (
                -(b["cc_tgt"] * torch.where(b["cm"] > 0, lp, torch.zeros_like(lp)))
                .sum(1)
                .mean()
            )
            opt.zero_grad()
            (loss * len(idx) / 1024).backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            tot += float(loss)
            nb += 1
        hist.append(
            {
                "epoch": ep,
                "train_ce": round(tot / max(1, nb), 4),
                "s": round(time.time() - t0, 1),
                "held_out": evaluate(te),
            }
        )
        print(json.dumps(hist[-1]), flush=True)
    sd = {k: v.cpu() for k, v in net.state_dict().items()}
    torch.save({"net": sd, "ref": sd}, base / "net.pt")
    export_npz(
        net,
        base / "policy.npz",
        {
            "phases": [
                "SHOP",
                "SMODS_BOOSTER_OPENED",
                "BLIND_SELECT",
                "SELECTING_HAND",
            ],
            "version": 0,
            "source": "distill_wide",
        },
    )
    (base / "metrics.json").write_text(
        json.dumps({"init": args.init, "epochs": hist}, indent=1)
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("collect")
    c.add_argument("--name", required=True)
    c.add_argument("--games", type=int, default=300)
    c.add_argument("--instances", type=int, default=12)
    c.add_argument("--teacher", default=TEACHER)
    c.add_argument("--drop", type=float, default=0.2)
    c.add_argument("--eps", type=float, default=0.01)
    c.add_argument("--deck", default="CHECKERED")
    c.add_argument("--stake", default="WHITE")
    c.add_argument("--budget", type=float, default=0.8)
    f = sub.add_parser("fit")
    f.add_argument("--name", required=True)
    f.add_argument("--init", default=INIT)
    f.add_argument("--epochs", type=int, default=6)
    f.add_argument("--lr", type=float, default=3e-4)
    f.add_argument("--cand-budget", type=int, default=65536)
    args = ap.parse_args()
    collect(args) if args.cmd == "collect" else fit(args)


if __name__ == "__main__":
    main()
