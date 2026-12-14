"""Full-horizon primal signaling for two types with shared quadratic terms.

At h decisions to go the value has the form
    sum_i p_i V_i,h(x) + p_0 p_1 C_h,
where V_i,h is the complete-information Riccati value. Completing the
square for a mixture of the two linear terms adds d_h p_0 p_1 on an
edge. The split below has child probabilities p and posteriors
(1-s)p + s e_i. It leaves (1-s^2)p_0 p_1 expected conditional variance.
Thus C_h = (1-s_h^2)(C_{h-1}+d_h). This is exact for this policy class.
The extrema s=0,1 also attain the two extreme feasible expected variances.
This reduction concerns the unconstrained primal model only.
"""

import torch
from torch import nn

from .lq.tree.riccati_tree import _local_lq_saddle_batched
from .tasks import PlanningGame


def split(p, strength):
    """Rows are the branch laws given each type, columns index public branches."""
    return (1 - strength) * p.expand(2, 2) + strength * torch.eye(
        2, dtype=p.dtype, device=p.device
    )


def coefficients(game, depth):
    for matrix in (game.R, game.S, game.Q):
        if not torch.equal(matrix[0], matrix[1]):
            raise ValueError(
                "Full-horizon reduction requires type-independent R, S and Q."
            )
    p, r, c = game.Q, game.q, game.c
    a, b, tau = game.A, torch.cat((game.B1, game.B2), dim=1), game.cfg.tau
    rows = []
    for _ in range(depth):
        h = tau * torch.block_diag(game.R[0], -game.S[0]) + b.T @ p[0] @ b
        m = game.du
        torch.linalg.cholesky(h[:m, :m])
        torch.linalg.cholesky(-h[m:, m:])
        delta = b.T @ (r[1] - r[0])
        d = 0.5 * delta @ torch.linalg.solve(h, delta)
        p, r, c, gain, offset, _, _ = _local_lq_saddle_batched(
            a, game.B1, game.B2, tau, game.R, game.S, p, r, c
        )
        rows.append((p[0], r, c, gain[0], offset, d))
    return tuple(torch.stack(parts) for parts in zip(*rows, strict=True))


class FullHorizonPlanner(nn.Module):
    """Learn one continuous split per remaining time, with state feedback."""

    def __init__(self, task, depth, width, device):
        super().__init__()
        self.task = task
        self.depth = depth
        self.method = "riccati"
        self.game = PlanningGame(task, depth, device).double()
        self.game.dtype = torch.float64
        # Build from the original doubles, avoiding roundoff in long recursions.
        for name in ("A", "B1", "B2", "R", "S", "Q", "q", "c"):
            getattr(self.game, name).copy_(self.game.A.new_tensor(getattr(task, name)))
        data = coefficients(self.game, depth)
        for name, value in zip(
            ("P", "r", "c", "gain", "offset", "delta"), data, strict=True
        ):
            self.register_buffer(name, value)
        self.register_buffer(
            "times", torch.eye(depth, dtype=torch.float64, device=device)
        )
        self.net = nn.Sequential(
            nn.Linear(depth, width), nn.SiLU(), nn.Linear(width, 1)
        ).to(device=device, dtype=torch.float64)

    def strengths(self):
        # sqrt maps the sigmoid to the fraction of variance explained.
        return self.net(self.times).flatten().sigmoid().sqrt()

    def corrections(self, strengths):
        c = self.delta.new_zeros(())
        values = []
        for d, s in zip(self.delta[: len(strengths)], strengths, strict=True):
            c = (1 - s.square()) * (c + d)
            values.append(c)
        return torch.stack(values)

    def training_loss(self):
        # State and prior contribute only an additive term and a positive scale
        # for interior priors. Train on every remaining horizon in each update.
        return self.corrections(self.strengths()).mean()

    def value(self, x, p, strengths):
        k = len(strengths) - 1
        return (
            0.5 * x @ self.P[k] @ x
            + p @ (self.r[k] @ x + self.c[k])
            + p.prod() * self.corrections(strengths)[k]
        )

    def commands(self, x, p, remaining, strength):
        if not 1 <= remaining <= self.depth:
            raise ValueError("Remaining steps exceed the full-horizon checkpoint.")
        k = remaining - 1
        alpha = split(p, strength)
        # Here row b also equals the posterior after branch b by Bayes' rule.
        controls = self.gain[k] @ x + alpha @ self.offset[k]
        return controls, alpha
