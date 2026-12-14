"""Learn independent targets, eliminate the mixture by a finite master LP.

This layer assumes a pure-announcement backup for the supplied stage. It
does not turn an approximate informed response into a security certificate.
"""

import numpy as np
import torch
from torch import nn

from .atomic import mix
from .dual_actor import center


def master(z, b):
    """Compute the exact finite-menu shortfall and its regular envelope VJP.

    z has shape (batch,I), b has shape (batch,number of columns,I).
    Returned weights and targets are for execution only.
    """
    if z.ndim != 2 or b.ndim != 3 or b.shape[::2] != z.shape or not b.shape[1]:
        raise ValueError("Inconsistent master dimensions")
    if not torch.isfinite(z).all() or not torch.isfinite(b).all():
        raise ArithmeticError("Nonfinite master data")
    with torch.no_grad():
        if b.shape[1:] == (2, 2):
            # For incomparable binary columns, interpolate their type
            # differences, then clamp outside their span.
            slope = b[:, :, 1] - b[:, :, 0]
            gap = slope[:, 1] - slope[:, 0]
            if ((b[:, 1] - b[:, 0]).prod(-1) > 1.0e-10).any():
                raise ArithmeticError("Dominated binary proposals")
            d = z[:, 1] - z[:, 0]
            w = ((d - slope[:, 0]) / torch.where(gap != 0, gap, 1.0)).clamp(0, 1)
            w = torch.where(gap == 0, torch.zeros_like(w), w)
            weights = torch.stack((1 - w, w), -1)
            delta = b[:, 1] - b[:, 0]
            p1 = (-delta[:, 0] / torch.where(gap != 0, gap, 1.0)).clamp(0, 1)
            p1 = torch.where(d < slope.min(1).values, 0.0, p1)
            p1 = torch.where(d > slope.max(1).values, 1.0, p1)
            normal = torch.stack((1 - p1, p1), -1)
        else:
            weights = torch.zeros_like(b[:, :, 0])
            normal = torch.empty_like(z)
            for i, (row, t) in enumerate(
                zip(b.cpu().numpy(), z.cpu().numpy(), strict=True)
            ):
                result = mix(row, t)
                weights[i, result.indices] = z.new_tensor(result.probabilities)
                normal[i] = z.new_tensor(result.normal)
        avg = (weights[:, :, None] * b).sum(1)
        targets = z[:, None, :] + b - avg[:, None, :]
        t = (z - avg).max(1).values
        dual = (normal * z).sum(1) - (normal[:, None, :] * b).sum(2).max(1).values
        torch.testing.assert_close(t, dual, atol=2e-9, rtol=1.0e-9)
        torch.testing.assert_close((weights[:, :, None] * targets).sum(1), z)
    linear = (normal * (z - (weights[:, :, None] * b).sum(1))).sum(1)
    return t + (linear - linear.detach()), weights, targets


class ColumnActor(nn.Module):
    """No priced actions, targets, or priors from an analytical solution."""

    def __init__(self, nx, types, horizon, width=64):
        super().__init__()
        self.types = types
        self.heads = nn.ModuleList()
        for _ in range(horizon):
            head = nn.Sequential(
                nn.Linear(nx + types, width),
                nn.SiLU(),
                nn.Linear(width, width),
                nn.SiLU(),
                nn.Linear(width, types**2),
            )
            with torch.no_grad():
                head[-1].bias.view(types, types).add_(
                    np.sqrt(types) * center(torch.eye(types))
                )
            self.heads.append(head)

    def forward(self, stage, k, x, context, *, include_identity=False):
        """At the first move context is a prior. Thereafter it is a dual target."""
        a = torch.cat((x, center(context) if k else context), dim=-1)
        y = center(self.heads[k](a).view(-1, self.types, self.types))
        if k and include_identity:
            y = torch.cat((y, context[:, None]), dim=1)
        values, v = stage.pure(x[:, None, :], y)
        b = y - values.unsqueeze(-1)
        if k:
            loss, w, targets = master(context, b)
        else:
            if (
                (context < 0).any()
                or not torch.isfinite(context).all()
                or (context.sum(1) - 1).abs().max() > 1e-10
            ):
                raise ValueError("Expected a known prior")
            loss, idx = (-(context[:, None] * b).sum(-1)).min(1)
            w = torch.nn.functional.one_hot(idx, self.types).to(context)
            targets = b.detach()
        return loss, w, targets, v
