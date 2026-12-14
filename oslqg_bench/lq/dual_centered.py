"""Complete-information centering and marginal parametrization of informed tests.

All matrix recursions here are for the unrestricted uniform saddle
domain. Predicted probabilities concern informed response tests only.
They are never sampled by the uninformed player.
"""

import torch
from torch import nn

from .dual_actor import center, simplex
from .dual_binary import state
from .dual_tests import reduce_stage, terminal


class TypeValues(nn.Module):
    """State costs and maximizing commands for each known type."""

    def __init__(self, game):
        super().__init__()
        child = terminal(game)
        types = len(child.matrix)
        self.common = all(
            torch.equal(t, t[:1].expand_as(t))
            for t in (
                torch.as_tensor(getattr(game, k), dtype=torch.double)
                for k in ("Q", "R", "S")
            )
        )
        values = []
        gains = []
        curvature = []
        for _ in range(game.cfg.K):
            step = reduce_stage(game, child)
            child = step.combine(torch.eye(types, dtype=torch.double))
            values.append(child.matrix)
            gains.append(torch.linalg.solve(step.G, step.B))
            curvature.append(step.G)
        for key, seq in [
            ("values", values),
            ("gains", gains),
            ("curvature", curvature),
        ]:
            self.register_buffer(key, torch.stack(seq[::-1]).detach())

    def forward(self, k, x):
        if not 0 <= k < len(self.values) or x.ndim != 2 or not torch.isfinite(x).all():
            raise ValueError("Invalid stage or public state")
        s = state(x)
        d = 0.5 * torch.einsum("bi,tij,bj->bt", s, self.values[k], s)
        v = torch.einsum("tij,bj->bti", self.gains[k], s)
        return d, v

    def command(self, k, x, p):
        """Only for common Q,R,S. The value need not have this property."""
        if not self.common:
            raise ValueError("Requires common quadratic terms")
        d, v = self(k, x)
        if (
            p.shape != d.shape
            or not torch.isfinite(p).all()
            or p.min() < 0
            or (p.sum(1) - 1).abs().max() > 1e-10
        ):
            raise ValueError("Invalid type marginal")
        return (p[..., None] * v).sum(1)


class MarginalNet(nn.Module):
    """One marginal per public dual state, allowing exact simplex faces."""

    def __init__(self, game, center_x, scale_x, width=32):
        super().__init__()
        self.reference = TypeValues(game)
        self.register_buffer(
            "mean", torch.as_tensor(center_x, dtype=torch.double).clone()
        )
        self.register_buffer(
            "scale", torch.as_tensor(scale_x, dtype=torch.double).clone()
        )
        if (
            self.mean.shape != (len(game.A),)
            or self.mean.shape != self.scale.shape
            or not torch.isfinite(self.mean).all()
            or not torch.isfinite(self.scale).all()
            or (self.scale <= 0).any()
        ):
            raise ValueError("Invalid normalization")
        n = len(game.Q)
        K = game.cfg.K
        self.log_scale = nn.Parameter(torch.zeros(K, dtype=torch.double))
        self.delta = nn.Sequential(
            nn.Linear(len(self.mean) + n + K, width),
            nn.Tanh(),
            nn.Linear(width, width),
            nn.Tanh(),
            nn.Linear(width, n),
        ).double()
        nn.init.zeros_(self.delta[-1].weight)
        nn.init.zeros_(self.delta[-1].bias)
        self.register_buffer("time", torch.eye(K, dtype=torch.double))

    def forward(self, k, x, z):
        d, _ = self.reference(k, x)
        if z.shape != d.shape or not torch.isfinite(z).all():
            raise ValueError("Invalid target")
        r = center(z - d) / self.log_scale[k].exp()
        inputs = torch.cat(
            [(x - self.mean) / self.scale, r, self.time[k].expand(len(x), -1)], 1
        )
        p = simplex(r + self.delta(inputs))
        if not torch.isfinite(p).all() or (p.sum(1) - 1).abs().max() > 1e-10:
            raise ArithmeticError("Invalid marginal")
        return p
