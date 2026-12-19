"""Network policy for the runner (`Policy` protocol) + trajectory recording.

`NetPolicy.choose(decision)`:
- phases outside `self.phases` (default: shop, booster packs, blind select)
  and single-candidate decisions go to the expert's argmax (the planner keeps
  the play phase until it is unfrozen with `phases=ALL_PHASES`);
- otherwise the decision is featurized from the same fair inputs the logs
  hold (`features.featurize`), the numpy network gives logits, and the action
  is sampled (training) or the argmax is taken (greedy evaluation).
- with `record=True` every network decision is appended to `self.steps`
  (features, action, behaviour log-prob, value, progress) for PPO.
"""

from __future__ import annotations

import math
import random
from pathlib import Path

import numpy as np

from balatro_rl.actions import Decision, ExpertPolicy
from balatro_rl.features import featurize, progress
from balatro_rl.policy_net import NumpyPolicy, feat_version_of, softmax

RL_PHASES = ("SHOP", "SMODS_BOOSTER_OPENED", "BLIND_SELECT")
ALL_PHASES = ("SHOP", "SMODS_BOOSTER_OPENED", "BLIND_SELECT", "SELECTING_HAND")


class NetPolicy:
    def __init__(
        self,
        net: NumpyPolicy,
        phases=RL_PHASES,
        greedy: bool = True,
        record: bool = False,
        seed: int | None = None,
        version: int = 0,
        drop_p: float = 0.0,
    ):
        self.net = net
        self.phases = tuple(phases)
        self.greedy = greedy
        self.record = record
        self.rng = random.Random(seed)
        self.version = version
        self.steps: list[dict] = []
        self.last_p: float | None = (
            None  # probability of the network's last choice (None: the expert decided)
        )
        self.expert = ExpertPolicy()
        self.name = "net" + ("" if greedy else "-sample")
        self.feat_version = feat_version_of((net.meta or {}).get("cfg"))
        # heuristic dropout (feature v3, ADR 0003): per decision, with this
        # probability every candidate is shown as unscored. Training games only.
        self.drop_p = drop_p if self.feat_version >= 3 else 0.0
        self._pre_drop: bool | None = None  # drawn by predraw_drop for the next choose

    @staticmethod
    def from_file(path: str | Path, greedy: bool = True, **kw) -> NetPolicy:
        net = NumpyPolicy.load(path)
        phases = tuple(net.meta.get("phases") or RL_PHASES)
        return NetPolicy(net, phases=kw.pop("phases", phases), greedy=greedy, **kw)

    def reset(self) -> None:
        self.steps = []

    def predraw_drop(self, phase: str) -> bool:
        """Draw this decision's heuristic dropout before its candidates are
        generated, so a dropped decision can skip the expert's valuations
        (GameRunner, Expert.decide(light=True)). choose uses the draw."""
        if self.drop_p <= 0 or phase not in self.phases:
            self._pre_drop = None
            return False
        self._pre_drop = self.rng.random() < self.drop_p
        return self._pre_drop

    def choose(self, decision: Decision) -> int:
        cands = decision.candidates
        self.last_p = None
        pre, self._pre_drop = self._pre_drop, None
        if decision.phase not in self.phases or len(cands) <= 1:
            return self.expert.choose(decision)
        cj = [a.to_json() for a in cands]
        if pre is not None:
            drop = pre
        else:
            drop = self.drop_p > 0 and self.rng.random() < self.drop_p
        f = featurize(
            decision.phase,
            decision.summary,
            cj,
            decision.info,
            version=self.feat_version,
            drop=drop,
        )
        logits, v = self.net.forward(f)
        p = softmax(logits)
        if self.greedy:
            idx = int(np.argmax(logits))
        else:
            u = self.rng.random()
            c = np.cumsum(p)
            idx = int(min(np.searchsorted(c, u * c[-1], side="right"), len(p) - 1))
        if self.record:
            if (
                self.feat_version >= 3
            ):  # wide candidate sets: halve what crosses the queue
                f = {**f, "cx": f["cx"].astype(np.float16)}
            self.steps.append(
                {
                    "f": f,
                    "drop": drop,
                    "a": idx,
                    "logp": float(math.log(max(p[idx], 1e-12))),
                    "v": v,
                    "prog": progress(decision.summary),
                    "phase": decision.phase,
                    # -1: a light (dropped) decision has no expert values to choose by
                    "expert": -1 if pre else int(self.expert.choose(decision)),
                }
            )
        self.last_p = float(p[idx])
        return idx
