"""Pure dual execution on verified common-curvature binary grids.

The neural model initializes z from the prior. The action at each
remaining stage is the optimizer for the updated dual state. No test
policies or off-path labels are stored. This interface uses only the
closed binary recursion and does not assert that all LQ games are pure.
"""

from copy import deepcopy

import torch

from .dual_binary import backward


class PurePolicy:
    def __init__(self, game, model):
        if model.horizon != game.cfg.K or model.mean.dtype != torch.double:
            raise ValueError("Inconsistent horizon or precision")
        self.stages = backward(game, device=model.mean.device)
        self.model = deepcopy(model).requires_grad_(False).eval()
        # Keep the trained initialization only. Calling a branch network
        # after the opening would define a different policy.
        self.model.branches = None
        self.tau = game.cfg.tau
        self.R, self.S = [
            torch.as_tensor(a, device=model.mean.device, dtype=torch.double).clone()
            for a in (game.R, game.S)
        ]

    @torch.no_grad()
    def initialize(self, x, p):
        z = self.model.root(x, p)
        if not torch.isfinite(z).all():
            raise ArithmeticError("Invalid initial target")
        return z

    @torch.no_grad()
    def act(self, k, x, z):
        if not 0 <= k < len(self.stages):
            raise IndexError(k)
        v = self.stages[k].pure(x, z)[1]
        if not torch.isfinite(v).all():
            raise ArithmeticError("Invalid announcement")
        return v

    @torch.no_grad()
    def advance(self, z, u, v):
        """Use the completed command pair only."""

        def quad(a, M):
            return torch.einsum("...i,kij,...j->...k", a, M, a)

        out = z - 0.5 * self.tau * (quad(u, self.R) - quad(v, self.S))
        if not torch.isfinite(out).all():
            raise ArithmeticError("Invalid updated target")
        return out
