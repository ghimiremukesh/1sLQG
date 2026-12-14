"""Pure dual execution on verified common-curvature binary grids.

Initialize z analytically from the prior or use a learned initializer. The action at each
remaining stage is the optimizer for the updated dual state. No test
policies or off-path labels are stored. This interface uses only the
closed binary recursion and does not assert that all LQ games are pure.
"""

from copy import deepcopy

import torch

from .dual_binary import backward


class PurePolicy:
    def __init__(self, game, model=None):
        if model is not None and (
            model.horizon != game.cfg.K or model.mean.dtype != torch.double
        ):
            raise ValueError("Inconsistent horizon or precision")
        device = game.A.device if torch.is_tensor(game.A) else None
        if model is not None:
            device = model.mean.device
        self.stages = backward(game, device=device)
        self.model = (
            None if model is None else deepcopy(model).requires_grad_(False).eval()
        )
        # Keep the trained initialization only. Calling a branch network
        # after the opening would define a different policy.
        if self.model is not None:
            self.model.branches = None
        self.tau = game.cfg.tau
        self.R, self.S = [
            torch.as_tensor(a, device=device, dtype=torch.double).clone()
            for a in (game.R, game.S)
        ]

    @torch.no_grad()
    def initialize(self, x, p):
        if (
            p.shape != (*x.shape[:-1], 2)
            or not torch.isfinite(p).all()
            or (p < 0).any()
            or (p.sum(-1) - 1).abs().max() > 1e-12
        ):
            raise ValueError("Expected a probability pair at every start")
        z = (
            self.stages[0].support(x, p)
            if self.model is None
            else self.model.root(x, p)
        )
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
