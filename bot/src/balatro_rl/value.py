"""Critics: one number (`scalar`), or a spread over fixed bins (`hl_gauss`, Farebrother et al. 2024)."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from balatro_rl.templates import ValueKind, ValueSpec


class ValueHead(nn.Module):
    """An estimate of the return from a state, and the loss that teaches it."""

    edges: torch.Tensor
    centers: torch.Tensor

    def __init__(
        self, width: int, spec: ValueSpec, value_range: tuple[float, float]
    ) -> None:
        super().__init__()
        self.kind = spec.kind
        self.lo, self.hi = value_range
        bins = spec.bins if spec.kind is ValueKind.HL_GAUSS else 1
        edges = torch.linspace(self.lo, self.hi, spec.bins + 1)
        self.sigma = spec.sigma * (self.hi - self.lo) / spec.bins
        self.register_buffer("edges", edges, persistent=False)
        self.register_buffer("centers", (edges[:-1] + edges[1:]) / 2, persistent=False)
        self.net = nn.Sequential(
            nn.Linear(width, width), nn.GELU(), nn.Linear(width, bins)
        )
        # Start at 0, not at the middle of the range.
        last = self.net[-1]
        assert isinstance(last, nn.Linear)
        nn.init.orthogonal_(last.weight, gain=0.01)
        with torch.no_grad():
            last.bias.zero_()
            if self.kind is ValueKind.HL_GAUSS:
                last.bias.copy_(
                    self.target_probs(torch.zeros(1))[0].clamp_min(1e-6).log()
                )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """The estimate, and the raw output `loss` takes."""
        raw = self.net(x)
        if self.kind is ValueKind.SCALAR:
            return raw.squeeze(-1), raw
        return (raw.softmax(-1) * self.centers).sum(-1), raw

    def target_probs(self, target: torch.Tensor) -> torch.Tensor:
        t = target.clamp(self.lo, self.hi).unsqueeze(-1)
        cdf = 0.5 * (1 + torch.erf((self.edges - t) / (self.sigma * math.sqrt(2))))
        p = (cdf[..., 1:] - cdf[..., :-1]).clamp_min(0)
        return p / p.sum(-1, keepdim=True).clamp_min(1e-8)

    def loss(self, raw: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """One loss per row."""
        if self.kind is ValueKind.SCALAR:
            return 0.5 * (raw.squeeze(-1) - target) ** 2
        return -(self.target_probs(target) * F.log_softmax(raw, -1)).sum(-1)
