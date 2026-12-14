"""Empirical single-command P2 on the uniform comparison domain.

The network optimizes a finite family of informed response histories.
This need not find the worst history. In particular the initial target
is an estimated multiplier, not a certified supporting vector.
"""

from dataclasses import dataclass

import torch
from torch import nn

from .dual_response_tree import ResponseTree


@dataclass
class Proposal:
    loss: torch.Tensor
    v: torch.Tensor
    target: torch.Tensor
    mass: torch.Tensor


class ResponseNet(nn.Module):
    """Use public data and all remaining stages, for any number of types.

    Paths up to the penultimate move represent possible informed tests.
    At the final stage every test can use each type separately. Suffixes
    common to several tests are aggregated at later public states.
    """

    def __init__(self, game, paths, center, scale, *, width=64):
        super().__init__()
        self.K = game.cfg.K
        self.I = len(game.Q)
        paths = torch.as_tensor(paths)
        if (
            paths.ndim != 2
            or paths.shape[1] != self.K - 1
            or len(paths) == 0
            or (paths.numel() and (paths.dtype != torch.long or (paths < 0).any()))
        ):
            raise ValueError("Invalid informed history family")
        self.game = game
        self.paths = paths.long().cpu().clone()
        self._cache = {}
        self.register_buffer(
            "center", torch.as_tensor(center, dtype=torch.double).clone()
        )
        self.register_buffer(
            "scale", torch.as_tensor(scale, dtype=torch.double).clone()
        )
        if (
            self.center.shape != (len(game.A),)
            or self.scale.shape != self.center.shape
            or not torch.isfinite(self.center).all()
            or not torch.isfinite(self.scale).all()
            or (self.scale <= 0).any()
        ):
            raise ValueError("Invalid public normalization")
        n = len(game.A) + self.I + 1

        def head():
            return nn.Sequential(
                nn.Linear(n, width),
                nn.Tanh(),
                nn.Linear(width, width),
                nn.Tanh(),
                nn.Linear(width, len(paths) * self.I),
            ).double()

        self.root = head()
        self.dual = head()

    def family(self, k):
        if not isinstance(k, int) or not 0 <= k < self.K:
            raise ValueError("Invalid stage")
        device = self.center.device
        key = k, device
        if key not in self._cache:
            if k == self.K - 1:
                h = self.paths[:1, k:]
                index = torch.zeros(len(self.paths), dtype=torch.long)
            else:
                h, index = torch.unique(self.paths[:, k:], dim=0, return_inverse=True)
            label = torch.arange(self.I).repeat(len(h))
            paths = torch.cat((h.repeat_interleave(self.I, 0), label[:, None]), 1)
            self._cache[key] = (
                ResponseTree(self.game, paths, label, start=k, device=device),
                index.to(device),
            )
        return self._cache[key]

    def forward(self, x, *, prior=None, z=None, k=0, envelope=True):
        """Minimize loss. At the root constrain type masses to the prior.

        For a given z minimize V minus the weighted target. At a fixed
        prior differentiate V with respect to the prior while holding
        the conditionals fixed. Its derivative on the simplex is given
        by typewise average costs, up to a common additive constant.
        """
        tree, index = self.family(k)
        if (prior is None) == (z is None):
            raise ValueError("Pass either prior or target")
        root = prior is not None
        if root and (
            k != 0 or (prior <= 0).any() or (prior.sum(-1) - 1).abs().max() > 1e-12
        ):
            raise ValueError("Expected an interior prior at the root")
        param = prior if root else z - z.mean(-1, keepdim=True)
        if param.shape != (len(x), self.I) or not torch.isfinite(param).all():
            raise ValueError("Invalid public parameter")
        inp = torch.cat(
            (
                (x - self.center) / self.scale,
                param,
                x.new_full((len(x), 1), k / self.K),
            ),
            1,
        )
        logits = (self.root if root else self.dual)(inp).reshape(len(x), -1, self.I)
        if root:
            weights = logits.softmax(1) * prior[:, None, :]
        else:
            weights = logits.flatten(1).softmax(1).reshape_as(logits)
        mass = weights.new_zeros(len(x), len(tree.types) // self.I, self.I).index_add(
            1, index, weights
        )
        r = tree.solve(x, mass.flatten(1), envelope=envelope)
        if root:
            target = (r.costs.reshape_as(mass) * mass).sum(1) / prior
            loss = r.value
        else:
            target = z
            loss = r.value - (mass.sum(1) * z).sum(1)
        return Proposal(loss, r.announcement, target, mass)

    def advance(self, z, u, v):
        """After observing both physical commands subtract the stage cost."""
        t, _ = self.family(0)
        if (
            z.shape != (len(u), self.I)
            or u.shape != (len(z), t.nu)
            or v.shape != (len(z), t.nv)
        ):
            raise ValueError("Expected a public command pair")

        def quad(a, H):
            return torch.einsum("bi,tij,bj->bt", a, H, a)

        out = z - 0.5 * t.tau * (quad(u, t.R) - quad(v, t.S))
        if not torch.isfinite(out).all():
            raise ValueError("Invalid update")
        return out
