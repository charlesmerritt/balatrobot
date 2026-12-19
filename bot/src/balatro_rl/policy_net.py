"""Candidate-pointer policy + value network.

    state  s = MLP([g, E(boss), E(tag_small), E(tag_big), E(cur_blind),
                    mean/max over jokers MLP([E(key), jx]), sum E(consumables)])
    cand   h_k = MLP([cx_k, E(item_k), E(item2_k)])
    logit_k = MLP([s, h_k, s * h_k])          (masked softmax over candidates)
    value  V(s) = MLP(s_v), s_v from a *separate*, smaller encoder (own
           embeddings) so that value overfitting (few hundred games, every
           decision of a game shares one outcome) cannot leak into the
           policy features; expected return = P(win) (+ shaping)

Two implementations of the same forward pass:
- `PolicyNet` (torch) for training on the GPU;
- `NumpyPolicy` for the actors (tiny CPU forward per decision, no torch in
  the worker processes). `export_npz` / `NumpyPolicy.load` move weights
  between them; tests check that both give the same logits.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from balatro_rl.features import CX_DIM_V, G_DIM_V, JX_DIM
from balatro_rl.vocab import TOKENS

N_TOKENS = len(TOKENS)
EMB = 32
HID = 128
VEMB = 16
VHID = 64


def _torch():
    import torch
    from torch import nn

    return torch, nn


def build_torch_net(
    emb: int = EMB,
    hid: int = HID,
    vemb: int = VEMB,
    vhid: int = VHID,
    feat_version: int = 1,
):
    torch, nn = _torch()
    G_DIM, CX_DIM = G_DIM_V[feat_version], CX_DIM_V[feat_version]
    ctx = feat_version >= 3  # context tokens (unbuyable shop items), summed

    def mlp(i, h, o, out_act=True):
        layers = [nn.Linear(i, h), nn.ReLU(), nn.Linear(h, o)]
        if out_act:
            layers.append(nn.ReLU())
        return nn.Sequential(*layers)

    class PolicyNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.cfg = {
                "emb": emb,
                "hid": hid,
                "vemb": vemb,
                "vhid": vhid,
                "g_dim": G_DIM,
                "jx_dim": JX_DIM,
                "cx_dim": CX_DIM,
                "n_tokens": N_TOKENS,
                "feat_version": feat_version,
            }
            self.emb = nn.Embedding(N_TOKENS, emb)
            self.joker = mlp(emb + JX_DIM, hid, hid)
            self.state = mlp(
                G_DIM + 4 * emb + 2 * hid + emb * (2 if ctx else 1), hid, hid
            )
            self.cand = mlp(CX_DIM + 2 * emb, hid, hid)
            self.head = mlp(3 * hid, hid, 1, out_act=False)
            self.v_emb = nn.Embedding(N_TOKENS, vemb)
            self.v_joker = mlp(vemb + JX_DIM, vhid, vhid)
            self.v_state = mlp(
                G_DIM + 4 * vemb + 2 * vhid + vemb * (2 if ctx else 1), vhid, vhid
            )
            self.vhead = mlp(vhid, vhid, 1, out_act=False)

        def _encode(self, b, emb, joker, state):
            B = b["g"].shape[0]
            ge = emb(b["gid"]).reshape(B, -1)
            jt = joker(torch.cat([emb(b["jid"]), b["jx"]], dim=-1))  # B,J,H
            jm = b["jm"].unsqueeze(-1)
            jsum = (jt * jm).sum(1)
            jmean = jsum / jm.sum(1).clamp(min=1.0)
            jmax = (
                (jt * jm).max(1).values
            )  # ReLU outputs >= 0, so masked zeros are safe
            se = (emb(b["sid"]) * b["sm"].unsqueeze(-1)).sum(1)
            parts = [b["g"], ge, jmean, jmax, se]
            if ctx:
                parts.append((emb(b["xid"]) * b["xm"].unsqueeze(-1)).sum(1))
            return state(torch.cat(parts, dim=-1))

        def encode_state(self, b):
            return self._encode(b, self.emb, self.joker, self.state)

        def value(self, b):
            return self.vhead(
                self._encode(b, self.v_emb, self.v_joker, self.v_state)
            ).squeeze(-1)

        def value_parameters(self):
            for m in (self.v_emb, self.v_joker, self.v_state, self.vhead):
                yield from m.parameters()

        def policy_parameters(self):
            for m in (self.emb, self.joker, self.state, self.cand, self.head):
                yield from m.parameters()

        def forward(self, b):
            s = self.encode_state(b)
            B, K = b["cm"].shape
            ce = self.emb(b["cid"]).reshape(B, K, -1)
            h = self.cand(torch.cat([b["cx"], ce], dim=-1))
            se = s.unsqueeze(1).expand(-1, K, -1)
            logits = self.head(torch.cat([se, h, se * h], dim=-1)).squeeze(-1)
            logits = logits.masked_fill(b["cm"] <= 0, -1e9)
            return logits, self.value(b)

    return PolicyNet()


def feat_version_of(cfg: dict | None) -> int:
    """Feature version a saved net expects (nets saved before v2 have no key)."""
    cfg = cfg or {}
    if "feat_version" in cfg:
        return int(cfg["feat_version"])
    for v, g in G_DIM_V.items():
        if cfg.get("g_dim") == g:
            return v
    return 1


def feat_version_of_state(sd: dict, emb: int = EMB, hid: int = HID) -> int:
    cx = sd["cand.0.weight"].shape[1] - 2 * emb
    if cx == CX_DIM_V[3]:
        return 3
    g = sd["state.0.weight"].shape[1] - (4 * emb + 2 * hid + emb)
    for v, gd in G_DIM_V.items():
        if gd == g and v < 3:
            return v
    raise ValueError(f"unknown state input width {g}")


def load_state_into(net, sd: dict) -> list[str]:
    """Load `sd` into `net`, widening input layers where the new net has more
    input features (feature version 1 -> 2): old columns are copied to their
    new positions, the new columns start at zero, so the widened net computes
    exactly what the old one did. Returns the names of widened tensors."""
    torch, _ = _torch()
    cfg = net.cfg
    old_g = old_cx = None
    for v in (1, 2):
        if (
            sd["state.0.weight"].shape[1]
            == G_DIM_V[v] + 4 * cfg["emb"] + 2 * cfg["hid"] + cfg["emb"]
        ):
            old_g = G_DIM_V[v]
        if sd["cand.0.weight"].shape[1] == CX_DIM_V[v] + 2 * cfg["emb"]:
            old_cx = CX_DIM_V[v]
    own = net.state_dict()
    widened = []
    new = {}
    for k, w in sd.items():
        t = own[k]
        if t.shape == w.shape:
            new[k] = w
            continue
        if (
            k in ("state.0.weight", "v_state.0.weight")
            and cfg.get("feat_version", 1) >= 3
            and t.shape[1] - w.shape[1]
            == (cfg["emb"] if k == "state.0.weight" else cfg["vemb"])
        ):
            # v1 -> v3: same globals, a context-token sum appended at the end
            cut, add = w.shape[1], t.shape[1] - w.shape[1]
        elif k in ("state.0.weight", "v_state.0.weight") and old_g is not None:
            cut, add = old_g, cfg["g_dim"] - old_g
        elif k == "cand.0.weight" and old_cx is not None:
            cut, add = old_cx, cfg["cx_dim"] - old_cx
        else:
            raise ValueError(f"cannot load {k}: {tuple(w.shape)} -> {tuple(t.shape)}")
        z = torch.zeros(w.shape[0], add, dtype=w.dtype, device=w.device)
        new[k] = torch.cat([w[:, :cut], z, w[:, cut:]], dim=1)
        widened.append(k)
    net.load_state_dict(new)
    return widened


def to_torch_batch(batch: dict, device) -> dict:
    torch, _ = _torch()
    return {k: torch.as_tensor(v, device=device) for k, v in batch.items()}


def export_npz(net, path: Path, meta: dict | None = None) -> None:
    sd = {k: v.detach().cpu().numpy() for k, v in net.state_dict().items()}
    meta = dict(meta or {})
    meta["cfg"] = net.cfg
    sd["__meta__"] = np.frombuffer(json.dumps(meta).encode(), dtype=np.uint8)
    tmp = Path(str(path) + ".tmp.npz")
    np.savez(tmp, **sd)
    tmp.replace(path)


# ---------------------------------------------------------------------------
# numpy forward (actors)
# ---------------------------------------------------------------------------


def _mlp_np(W: dict, prefix: str, x: np.ndarray, out_act: bool = True) -> np.ndarray:
    h = x @ W[prefix + ".0.weight"].T + W[prefix + ".0.bias"]
    np.maximum(h, 0.0, out=h)
    o = h @ W[prefix + ".2.weight"].T + W[prefix + ".2.bias"]
    if out_act:
        np.maximum(o, 0.0, out=o)
    return o


class NumpyPolicy:
    def __init__(self, W: dict, meta: dict | None = None):
        self.W = W
        self.meta = meta or {}

    @staticmethod
    def load(path: str | Path) -> NumpyPolicy:
        z = np.load(path)
        W = {k: z[k].astype(np.float64) for k in z.files if k != "__meta__"}
        meta = (
            json.loads(bytes(z["__meta__"]).decode()) if "__meta__" in z.files else {}
        )
        return NumpyPolicy(W, meta)

    def _encode(self, f: dict, emb: str, joker: str, state: str) -> np.ndarray:
        W = self.W
        E = W[emb + ".weight"]
        ge = E[f["gid"]].reshape(-1)
        if len(f["jid"]):
            jt = _mlp_np(W, joker, np.concatenate([E[f["jid"]], f["jx"]], axis=-1))
            jmean, jmax = jt.mean(0), jt.max(0)
        else:
            H = W[joker + ".2.bias"].shape[0]
            jmean = jmax = np.zeros(H)
        se = E[f["sid"]].sum(0) if len(f["sid"]) else np.zeros(E.shape[1])
        parts = [f["g"], ge, jmean, jmax, se]
        if "xid" in f:
            parts.append(E[f["xid"]].sum(0) if len(f["xid"]) else np.zeros(E.shape[1]))
        return _mlp_np(W, state, np.concatenate(parts)[None, :])[0]

    def forward(self, f: dict) -> tuple[np.ndarray, float]:
        """Logits over this decision's candidates and V(s) for one featurize() dict."""
        W = self.W
        E = W["emb.weight"]
        s = self._encode(f, "emb", "joker", "state")
        sv = self._encode(f, "v_emb", "v_joker", "v_state")
        K = len(f["cid"])
        ce = E[f["cid"]].reshape(K, -1)
        h = _mlp_np(W, "cand", np.concatenate([f["cx"], ce], axis=-1))
        sk = np.broadcast_to(s, h.shape)
        logits = _mlp_np(
            W, "head", np.concatenate([sk, h, sk * h], axis=-1), out_act=False
        )[:, 0]
        v = float(_mlp_np(W, "vhead", sv[None, :], out_act=False)[0, 0])
        return logits, v


def softmax(x: np.ndarray) -> np.ndarray:
    z = x - x.max()
    e = np.exp(z)
    return e / e.sum()
