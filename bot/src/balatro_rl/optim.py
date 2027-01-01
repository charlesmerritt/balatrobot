"""Optimizers by template, and a moving average of the weights.

Muon (Jordan et al. 2024) is adapted from PRNT (commit e10c2ec, MIT, see rust/LICENSE-PRNT).
"""

from __future__ import annotations

import copy
from typing import Any

import torch
from torch import nn

from balatro_rl.templates import OptimizerKind, OptimizerSpec


def _orthogonalised(g: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """Close to the nearest orthogonal matrix, by Newton-Schulz iteration."""
    x = g.bfloat16() if g.device.type == "cuda" else g.float()
    tall = x.shape[0] > x.shape[1]
    x = x.T if tall else x
    x = x / (x.norm() + 1e-7)
    for _ in range(steps):
        a = x @ x.T
        x = 3.4445 * x + (-4.7750 * a + 2.0315 * (a @ a)) @ x
    return (x.T if tall else x).to(g.dtype)


class Muon(torch.optim.Optimizer):
    """Momentum with orthogonalised updates, for hidden weight matrices."""

    def __init__(self, params: Any, lr: float, momentum: float = 0.95) -> None:
        super().__init__(params, {"lr": lr, "momentum": momentum})

    @torch.no_grad()
    def step(self, closure: Any = None) -> None:  # ty: ignore[invalid-method-override]
        if closure is not None:
            raise NotImplementedError("Muon takes no closure")
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                buf = self.state[p].setdefault("buf", torch.zeros_like(p))
                buf.mul_(group["momentum"]).add_(p.grad)
                update = _orthogonalised(p.grad.add(buf, alpha=group["momentum"]))
                scale = max(1.0, p.shape[0] / p.shape[1]) ** 0.5
                p.add_(update, alpha=-group["lr"] * scale)


class Optimizers:
    """Every optimizer of a model, stepped as one, with a common learning-rate schedule."""

    def __init__(self, model: nn.Module, spec: OptimizerSpec) -> None:
        self.kind = spec.kind
        named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
        self.parts: list[torch.optim.Optimizer]
        if spec.kind is OptimizerKind.ADAM:
            self.parts = [torch.optim.Adam([p for _, p in named], lr=spec.lr, eps=1e-5)]
        else:
            muon = [p for n, p in named if n.startswith("blocks.") and p.ndim == 2]
            chosen = {id(p) for p in muon}
            rest = [p for _, p in named if id(p) not in chosen]
            self.parts = [
                Muon(muon, lr=spec.lr_muon),
                torch.optim.AdamW(rest, lr=spec.lr, weight_decay=0.0),
            ]

    def set_rates(self, spec: OptimizerSpec, share: float) -> None:
        """The rates after `share` (0 to 1) of the stage."""
        if spec.kind is not self.kind:
            raise ValueError("a stage cannot change the kind of optimizer")
        fall = 1 + (spec.final_lr_share - 1) * min(max(share, 0.0), 1.0)
        for part in self.parts:
            rate = spec.lr_muon if isinstance(part, Muon) else spec.lr
            for group in part.param_groups:
                group["lr"] = rate * fall

    def zero_grad(self) -> None:
        for part in self.parts:
            part.zero_grad(set_to_none=True)

    def step(self) -> None:
        for part in self.parts:
            part.step()

    def state_dict(self) -> list[dict[str, Any]]:
        return [part.state_dict() for part in self.parts]

    def load_state_dict(self, state: list[dict[str, Any]]) -> None:
        for part, s in zip(self.parts, state, strict=True):
            part.load_state_dict(s)


class Average[M: nn.Module]:
    """A moving average of a model's weights, with a short warm-up."""

    def __init__(self, model: M, decay: float) -> None:
        self.decay = decay
        self.updates = 0
        self.model: M = copy.deepcopy(model)
        self.model.eval().requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        self.updates += 1
        d = min(self.decay, (1 + self.updates) / (10 + self.updates))
        for avg, p in zip(self.model.parameters(), model.parameters(), strict=True):
            avg.lerp_(p, 1 - d)
