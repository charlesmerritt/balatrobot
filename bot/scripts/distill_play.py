"""Re-teach the play phase to a PPO net without touching what it learned elsewhere.

A PPO run that trained only the shop / pack / blind-select phases leaves the play-phase head untrained,
but its shared layers drift, so the net's card plays drift away from the planner's (ppo2 v179: tie-aware
agreement with the planner 87% vs 99% for BC). Before unfreezing SELECTING_HAND, this fine-tunes the
policy part of the net on BC data with two losses:

- SELECTING_HAND decisions: cross-entropy to the expert's soft targets (as scripts/bc.py);
- every other phase: KL(teacher || student) to the frozen starting net (keeps its shop policy).

The critic is copied unchanged. Writes runs/bc/<name>/{net.pt, metrics.json}; net.pt is
{"net", "ref"} (ref = the starting checkpoint's KL anchor), so `train.py --init runs/bc/<name>/net.pt`
keeps the original BC anchor.

    uv run python scripts/distill_play.py --init runs/rl/ppo2/ckpt.pt --name ppo2play
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from balatro_rl.dataset import Frozen, concat
from balatro_rl.features import G_DIM_V, PHASES
from bc import GAP_COL, soft_targets

PLAY = PHASES.index("SELECTING_HAND")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", required=True, help="PPO ckpt.pt ({'net', 'ref'})")
    ap.add_argument("--name", required=True)
    ap.add_argument("--data", default="runs/bc/data_v1v4_deck1.npz")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument(
        "--keep", type=float, default=1.0, help="weight of the keep-the-teacher loss"
    )
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    import torch
    from balatro_rl.policy_net import build_torch_net, load_state_into, to_torch_batch

    paths = [ROOT / p for p in args.data.split(",")]
    data = (
        Frozen.load(paths[0])
        if len(paths) == 1
        else concat([Frozen.load(p) for p in paths])
    )
    game, phase, y = data.col("game"), data.col("phase"), data.col("y")
    held = (game % 10) == 0
    tr_idx, te_idx = np.nonzero(~held)[0], np.nonzero(held)[0]
    fv = next(v for v, g in G_DIM_V.items() if g == data.a["g"].shape[1])
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    src = torch.load(ROOT / args.init, map_location=dev)
    teacher = build_torch_net(feat_version=fv).to(dev)
    load_state_into(teacher, src["net"])
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    net = build_torch_net(feat_version=fv).to(dev)
    load_state_into(net, src["net"])
    for p in net.value_parameters():
        p.requires_grad_(False)
    opt = torch.optim.AdamW(
        list(net.policy_parameters()), lr=args.lr, weight_decay=1e-4
    )
    steps = max(1, len(tr_idx) // args.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=args.lr, total_steps=args.epochs * steps
    )
    rng = np.random.default_rng(args.seed)

    def losses(bi):
        b = to_torch_batch(data.batch(bi), dev)
        ph = torch.as_tensor(phase[bi], device=dev)
        logits, _ = net(b)
        logp = torch.log_softmax(logits, 1)
        with torch.no_grad():
            tl, _ = teacher(b)
            tlogp = torch.log_softmax(tl.masked_fill(b["cm"] <= 0, -1e9), 1)
        play = ph == PLAY
        ce = -(soft_targets(torch, b, ph) * logp).sum(1)
        kl = (tlogp.exp() * (tlogp - logp)).masked_fill(b["cm"] <= 0, 0.0).sum(1)
        return logits, tl, play, ce, kl

    def evaluate():
        """Per phase: tie-aware agreement with the expert, and argmax agreement with the teacher."""
        net.eval()
        acc = defaultdict(lambda: [0, 0, 0])
        with torch.no_grad():
            for s in range(0, len(te_idx), 2048):
                bi = te_idx[s : s + 2048]
                logits, tl, *_ = losses(bi)
                pred, tpred = logits.argmax(1).cpu().numpy(), tl.argmax(1).cpu().numpy()
                for k, i in enumerate(bi):
                    a = acc[PHASES[phase[i]]]
                    o = data.ok[i]
                    a[0] += int(
                        data.a["cx"][o + pred[k], GAP_COL]
                        >= data.a["cx"][o + y[i], GAP_COL] - 1e-6
                    )
                    a[1] += int(pred[k] == tpred[k])
                    a[2] += 1
        net.train()
        return {
            p: {
                "expert_tie": round(a[0] / a[2], 4),
                "teacher": round(a[1] / a[2], 4),
                "n": a[2],
            }
            for p, a in acc.items()
        }

    print("before", json.dumps(evaluate()), flush=True)
    t0 = time.time()
    for ep in range(args.epochs):
        perm = rng.permutation(tr_idx)
        tot_ce = tot_kl = 0.0
        for s in range(steps):
            bi = perm[s * args.batch : (s + 1) * args.batch]
            _, _, play, ce, kl = losses(bi)
            pf = play.float()
            loss = (ce * pf).sum() / pf.sum().clamp(min=1) + args.keep * (
                kl * (1 - pf)
            ).sum() / (1 - pf).sum().clamp(min=1)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            sched.step()
            tot_ce += float((ce.detach() * pf).sum() / pf.sum().clamp(min=1))
            tot_kl += float(
                (kl.detach() * (1 - pf)).sum() / (1 - pf).sum().clamp(min=1)
            )
        print(
            f"epoch {ep + 1}/{args.epochs} play ce {tot_ce / steps:.4f} keep kl {tot_kl / steps:.4f} | "
            + json.dumps(evaluate())
            + f" | {time.time() - t0:.0f}s",
            flush=True,
        )
    final = evaluate()
    out = ROOT / "runs/bc" / args.name
    out.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"net": net.state_dict(), "ref": src["ref"], "cfg": net.cfg, "from": args.init},
        out / "net.pt",
    )
    (out / "metrics.json").write_text(
        json.dumps({"init": args.init, "data": args.data, **final}, indent=1)
    )
    print("final", json.dumps(final), flush=True)


if __name__ == "__main__":
    main()
