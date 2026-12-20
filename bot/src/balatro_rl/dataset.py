"""Ragged storage for featurized decisions (BC data and PPO batches).

Decisions have variable numbers of jokers / consumables / candidates, so
rows are concatenated with offsets and padded per minibatch (`batch(idx)`
returns the same layout as `features.collate`).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from balatro_rl.features import CX_DIM, JX_DIM
from balatro_rl.vocab import INDEX

_PAD = INDEX["<pad>"]


class Ragged:
    def __init__(self):
        self.g, self.gid = [], []
        self.jid, self.jx, self.sid, self.cid, self.cx = [], [], [], [], []
        self.nj, self.ns, self.nk = [], [], []
        self.cols: dict[str, list] = {}

    def add(self, f: dict, **cols) -> None:
        self.g.append(f["g"])
        self.gid.append(f["gid"])
        self.jid.append(f["jid"])
        self.jx.append(f["jx"])
        self.sid.append(f["sid"])
        self.cid.append(f["cid"])
        self.cx.append(f["cx"])
        self.nj.append(len(f["jid"]))
        self.ns.append(len(f["sid"]))
        self.nk.append(len(f["cid"]))
        for k, v in cols.items():
            self.cols.setdefault(k, []).append(v)

    def __len__(self) -> int:
        return len(self.g)

    def freeze(self) -> Frozen:
        def cat(xs, shape, dtype):
            xs = [x for x in xs if len(x)]
            return (
                np.concatenate(xs).astype(dtype) if xs else np.zeros(shape, dtype=dtype)
            )

        arrs = {
            "g": np.stack(self.g).astype(np.float32),
            "gid": np.stack(self.gid).astype(np.int64),
            "jid": cat(self.jid, (0,), np.int64),
            "jx": cat(self.jx, (0, JX_DIM), np.float32),
            "sid": cat(self.sid, (0,), np.int64),
            "cid": cat(self.cid, (0, 2), np.int64),
            "cx": cat(
                self.cx, (0, self.cx[0].shape[1] if self.cx else CX_DIM), np.float32
            ),
            "nj": np.asarray(self.nj, dtype=np.int64),
            "ns": np.asarray(self.ns, dtype=np.int64),
            "nk": np.asarray(self.nk, dtype=np.int64),
        }
        for k, v in self.cols.items():
            arrs["col_" + k] = np.asarray(v)
        return Frozen(arrs)


class Frozen:
    def __init__(self, arrs: dict):
        self.a = arrs
        self.oj = np.concatenate([[0], np.cumsum(arrs["nj"])])
        self.os = np.concatenate([[0], np.cumsum(arrs["ns"])])
        self.ok = np.concatenate([[0], np.cumsum(arrs["nk"])])

    def __len__(self) -> int:
        return len(self.a["g"])

    def col(self, k: str) -> np.ndarray:
        return self.a["col_" + k]

    def save(self, path: Path) -> None:
        np.savez(path, **self.a)

    @staticmethod
    def load(path: Path) -> Frozen:
        z = np.load(path, allow_pickle=False)
        return Frozen({k: z[k] for k in z.files})

    def batch(self, idx: np.ndarray) -> dict:
        a = self.a
        B = len(idx)
        nj, ns, nk = a["nj"][idx], a["ns"][idx], a["nk"][idx]
        J, S, K = max(1, int(nj.max())), max(1, int(ns.max())), max(1, int(nk.max()))
        out = {
            "g": a["g"][idx],
            "gid": a["gid"][idx],
            "jid": np.full((B, J), _PAD, dtype=np.int64),
            "jx": np.zeros((B, J, JX_DIM), dtype=np.float32),
            "jm": np.zeros((B, J), dtype=np.float32),
            "sid": np.full((B, S), _PAD, dtype=np.int64),
            "sm": np.zeros((B, S), dtype=np.float32),
            "cid": np.full((B, K, 2), _PAD, dtype=np.int64),
            "cx": np.zeros((B, K, a["cx"].shape[1]), dtype=np.float32),
            "cm": np.zeros((B, K), dtype=np.float32),
        }
        for b, i in enumerate(idx):
            n = nj[b]
            if n:
                o = self.oj[i]
                out["jid"][b, :n] = a["jid"][o : o + n]
                out["jx"][b, :n] = a["jx"][o : o + n]
                out["jm"][b, :n] = 1.0
            n = ns[b]
            if n:
                o = self.os[i]
                out["sid"][b, :n] = a["sid"][o : o + n]
                out["sm"][b, :n] = 1.0
            n = nk[b]
            o = self.ok[i]
            out["cid"][b, :n] = a["cid"][o : o + n]
            out["cx"][b, :n] = a["cx"][o : o + n]
            out["cm"][b, :n] = 1.0
        return out


def concat(parts: list[Frozen]) -> Frozen:
    keys = parts[0].a.keys()
    return Frozen({k: np.concatenate([p.a[k] for p in parts]) for k in keys})
