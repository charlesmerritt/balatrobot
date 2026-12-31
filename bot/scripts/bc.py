"""Behaviour cloning of the expert from decision logs (+ value pretraining).

    uv run python scripts/bc.py build --runs v1_red,v2_red,v3_red,v4_red --out runs/bc/data_v1v4.npz
    uv run python scripts/bc.py train --data runs/bc/data_v1v4.npz --name bc1

build: reads runs/decisions/<run>/w*.jsonl, splits each game id into attempts
(infra failures replay the same id; an attempt restarts at t=0) and joins
the outcome from runs/eval/<run>.jsonl (the attempt whose decision count
matches the game record). Every decision with >= 2 candidates is
featurized (features.featurize: the same fair inputs the online policy
sees). Columns: chosen index y, phase, won (-1 = unknown/infra attempt),
progress, game, run.

train: soft cross-entropy against softmax(gap / tau_phase) (gap = expert
value minus the decision's best value, so the argmax stays the expert's
choice while near-ties keep some probability for PPO exploration), plus
MSE of the (separate) value network against the game outcome (P(win)),
early-stopped on held-out MSE (it overfits fast: every decision of a game
shares one label). Held-out games (10%, by game) give per-phase top-1
agreement with the expert ("acc"; "acc_tie" also accepts a candidate with
the same expert value). Writes
runs/bc/<name>/{net.pt, policy.npz, metrics.json}.
"""

from __future__ import annotations

import argparse
import glob
import json
import sys
import time
import zlib
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from balatro_rl.dataset import Frozen, Ragged, concat
from balatro_rl.features import KINDS, PHASES, SETS, featurize, progress

GAP_COL = len(KINDS) + len(SETS) + 1 + 1  # clip(gap, -3, 0) in cx
# tau 0.005 in the shop/packs: the sampled BC policy deviates from the expert
# on ~10% of those decisions (mostly near-ties); 0.05 deviated on 56%.
TAU = {
    "BLIND_SELECT": 0.05,
    "SHOP": 0.005,
    "SMODS_BOOSTER_OPENED": 0.005,
    "SELECTING_HAND": 0.005,
    "ROUND_EVAL": 0.05,
}


def build(runs: list[str], out: Path, version: int = 1) -> None:
    parts = []
    for run_i, run in enumerate(runs):
        recs = {}
        ev = ROOT / "runs/eval" / f"{run}.jsonl"
        if ev.exists():
            for line in open(ev):
                r = json.loads(line)
                recs[r["game_id"]] = r
        attempts: dict[str, list[list[dict]]] = defaultdict(list)
        for fn in sorted(glob.glob(str(ROOT / "runs/decisions" / run / "w*.jsonl"))):
            cur: dict[str, list[dict]] = {}
            with open(fn) as f:
                for line in f:
                    try:
                        d = json.loads(line)
                    except json.JSONDecodeError:
                        continue  # truncated last line of a killed run
                    g = d["g"]
                    if d["t"] == 0 or g not in cur:
                        if g in cur:
                            attempts[g].append(cur[g])
                        cur[g] = []
                    cur[g].append(d)
            for g, a in cur.items():
                attempts[g].append(a)
        R = Ragged()
        n_games = n_valid = 0
        t0 = time.time()
        for g, alist in attempts.items():
            rec = recs.get(g)
            valid_k = None
            if rec is not None:
                for k, a in enumerate(alist):
                    if len(a) == rec.get("decisions"):
                        valid_k = k
            for k, a in enumerate(alist):
                n_games += 1
                won = -1.0
                if k == valid_k and rec is not None:
                    won = 1.0 if rec["won"] else 0.0
                    n_valid += 1
                gkey = zlib.crc32(f"{run}/{g}/{k}".encode())
                for d in a:
                    if len(d["c"]) < 2:
                        continue
                    f = featurize(
                        d["phase"], d["s"], d["c"], d.get("info") or {}, version=version
                    )
                    R.add(
                        f,
                        y=int(d["i"]),
                        phase=PHASES.index(d["phase"]),
                        won=won,
                        prog=progress(d["s"]),
                        game=gkey,
                        run=run_i,
                        ante=int(d["s"].get("ante") or 0),
                    )
        print(
            f"{run}: {n_games} attempts ({n_valid} with outcome), {len(R)} decisions, {time.time() - t0:.0f}s",
            flush=True,
        )
        if len(R):
            parts.append(R.freeze())
    data = concat(parts)
    out.parent.mkdir(parents=True, exist_ok=True)
    data.save(out)
    (out.with_suffix(".json")).write_text(
        json.dumps({"runs": runs, "n": len(data), "feat_version": version})
    )
    print(f"saved {out}: {len(data)} decisions")


def soft_targets(torch, b, phase_t):
    gap = b["cx"][:, :, GAP_COL]
    tau = torch.tensor([TAU[p] for p in PHASES], device=gap.device)[phase_t].unsqueeze(
        1
    )
    z = (gap / tau).masked_fill(b["cm"] <= 0, -1e9)
    return torch.softmax(z, dim=1)


def train(args) -> None:
    import torch
    from balatro_rl.features import G_DIM_V
    from balatro_rl.policy_net import (
        NumpyPolicy,
        build_torch_net,
        export_npz,
        load_state_into,
        to_torch_batch,
    )
    from balatro_rl.rl_policy import RL_PHASES

    data = (
        Frozen.load(Path(args.data))
        if "," not in args.data
        else concat([Frozen.load(Path(p)) for p in args.data.split(",")])
    )
    n = len(data)
    game = data.col("game")
    held = (game % 10) == 0
    tr_idx, te_idx = np.nonzero(~held)[0], np.nonzero(held)[0]
    phase = data.col("phase")
    won = data.col("won").astype(np.float32)
    y = data.col("y")
    print(f"{n} decisions: train {len(tr_idx)}, held-out {len(te_idx)}", flush=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    g_dim = data.a["g"].shape[1]
    fv = next(v for v, g in G_DIM_V.items() if g == g_dim)
    net = build_torch_net(feat_version=fv).to(dev)
    if args.init:
        st = torch.load(ROOT / args.init, map_location=dev)
        sd = st.get("state_dict") or st.get("net")
        widened = load_state_into(net, sd)
        print(
            f"init from {args.init} (feature version {fv}; widened {widened})",
            flush=True,
        )
    opt = torch.optim.AdamW(
        [
            {"params": list(net.policy_parameters()), "weight_decay": 1e-4},
            {"params": list(net.value_parameters()), "weight_decay": 1e-2},
        ],
        lr=args.lr,
    )
    rng = np.random.default_rng(args.seed)
    out_dir = ROOT / "runs/bc" / args.name
    out_dir.mkdir(parents=True, exist_ok=True)
    steps_per_epoch = max(1, len(tr_idx) // args.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=args.lr, total_steps=args.epochs * steps_per_epoch
    )

    def run_batch(idx, train_mode):
        b = to_torch_batch(data.batch(idx), dev)
        ph = torch.as_tensor(phase[idx], device=dev)
        logits, v = net(b)
        tgt = soft_targets(torch, b, ph)
        logp = torch.log_softmax(logits, dim=1)
        pol = -(tgt * logp).sum(1)
        w = torch.as_tensor(won[idx], device=dev)
        vm = (w >= 0).float()
        vloss = ((v - w) ** 2 * vm).sum() / vm.sum().clamp(min=1.0)
        return logits, v, pol, vloss

    def evaluate(idx):
        net.eval()
        acc = defaultdict(lambda: [0, 0, 0.0, 0])
        vs, ws = [], []
        with torch.no_grad():
            for s in range(0, len(idx), 2048):
                bi = idx[s : s + 2048]
                logits, v, pol, _ = run_batch(bi, False)
                pred = logits.argmax(1).cpu().numpy()
                for k, i in enumerate(bi):
                    a = acc[PHASES[phase[i]]]
                    a[0] += int(pred[k] == y[i])
                    a[1] += 1
                    a[2] += float(pol[k])
                    o = data.ok[i]
                    a[3] += int(
                        data.a["cx"][o + pred[k], GAP_COL]
                        >= data.a["cx"][o + y[i], GAP_COL] - 1e-6
                    )
                vs.append(v.cpu().numpy())
                ws.append(won[bi])
        net.train()
        if not vs:
            return {}
        v, w = np.concatenate(vs), np.concatenate(ws)
        m = w >= 0
        res = {
            p: {
                "acc": round(a[0] / a[1], 4),
                "acc_tie": round(a[3] / a[1], 4),
                "n": a[1],
                "ce": round(a[2] / a[1], 4),
            }
            for p, a in acc.items()
        }
        tot = sum(a[1] for a in acc.values())
        res["all"] = {"acc": round(sum(a[0] for a in acc.values()) / tot, 4), "n": tot}
        if m.sum() > 10:
            res["value"] = {
                "mse": round(float(((v[m] - w[m]) ** 2).mean()), 4),
                "base_mse": round(float(((w[m].mean() - w[m]) ** 2).mean()), 4),
                "corr": round(float(np.corrcoef(v[m], w[m])[0, 1]), 4),
            }
        return res

    t0 = time.time()
    best_v, best_vstate = None, None
    for ep in range(args.epochs):
        perm = rng.permutation(tr_idx)
        tl = tv = 0.0
        for s in range(steps_per_epoch):
            bi = perm[s * args.batch : (s + 1) * args.batch]
            _, _, pol, vloss = run_batch(bi, True)
            loss = pol.mean() + args.vcoef * vloss
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            sched.step()
            tl += float(pol.mean().detach())
            tv += float(vloss.detach())
        ev = evaluate(te_idx)
        vm = ev.get("value", {}).get("mse")
        if vm is not None and (best_v is None or vm < best_v):
            best_v = vm
            best_vstate = {
                k: v.detach().clone()
                for k, v in net.state_dict().items()
                if k.startswith(("v_", "vhead"))
            }
        print(
            f"epoch {ep + 1}/{args.epochs} train ce {tl / steps_per_epoch:.4f} v {tv / steps_per_epoch:.4f} | held-out "
            + json.dumps(ev)
            + f" | {time.time() - t0:.0f}s",
            flush=True,
        )
    if best_vstate is not None:
        sd = net.state_dict()
        sd.update(best_vstate)
        net.load_state_dict(sd)
    torch.save({"state_dict": net.state_dict(), "cfg": net.cfg}, out_dir / "net.pt")
    meta = {
        "phases": list(RL_PHASES),
        "source": "bc",
        "data": args.data,
        "tau": TAU,
        "init": args.init,
    }
    export_npz(net, out_dir / "policy.npz", meta)
    # numpy forward must match torch
    npol = NumpyPolicy.load(out_dir / "policy.npz")
    net.eval()
    worst = 0.0
    with torch.no_grad():
        for i in te_idx[:200]:
            one = data.batch(np.array([i]))
            lt, vt = net(to_torch_batch(one, dev))
            k = int(one["cm"].sum())
            f = {
                "g": one["g"][0],
                "gid": one["gid"][0],
                "jid": one["jid"][0][: int(one["jm"].sum())],
                "jx": one["jx"][0][: int(one["jm"].sum())],
                "sid": one["sid"][0][: int(one["sm"].sum())],
                "cid": one["cid"][0][:k],
                "cx": one["cx"][0][:k],
            }
            ln, vn = npol.forward(f)
            worst = max(
                worst,
                float(np.abs(ln - lt[0, :k].cpu().numpy()).max()),
                abs(vn - float(vt[0])),
            )
    final = evaluate(te_idx)
    final["numpy_max_abs_diff"] = worst
    final["minutes"] = round((time.time() - t0) / 60, 1)
    (out_dir / "metrics.json").write_text(json.dumps(final, indent=1))
    print("final", json.dumps(final), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--runs", required=True)
    b.add_argument("--out", required=True)
    b.add_argument("--feat-version", type=int, default=1)
    t = sub.add_parser("train")
    t.add_argument("--data", required=True)
    t.add_argument("--name", required=True)
    t.add_argument("--epochs", type=int, default=8)
    t.add_argument("--batch", type=int, default=512)
    t.add_argument("--lr", type=float, default=1e-3)
    t.add_argument("--vcoef", type=float, default=1.0)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument(
        "--init",
        default="",
        help="start from a net.pt / ckpt.pt (input layers widened if needed)",
    )
    args = ap.parse_args()
    if args.cmd == "build":
        build(
            args.runs.split(","),
            ROOT / args.out if not Path(args.out).is_absolute() else Path(args.out),
            args.feat_version,
        )
    else:
        train(args)


if __name__ == "__main__":
    main()
