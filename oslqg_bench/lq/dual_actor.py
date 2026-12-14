"""Amortized, mean-preserving lower-game splits. No physical action head."""

import torch
from torch import nn


def center(z):
    return z - z.mean(dim=-1, keepdim=True)


def simplex(logits):
    """Euclidean projection. Piecewise differentiable inside each active set."""
    ordered = logits.sort(dim=-1, descending=True).values
    rank = torch.arange(1, logits.shape[-1] + 1, device=logits.device)
    threshold = ((ordered.cumsum(-1) - 1) / rank).amax(-1, keepdim=True)
    return (logits - threshold).clamp_min(0)


def split(z, logits, offsets, *, interior=False):
    """Produce at most I labels, preserving z even when a label is inactive."""
    if z.shape != logits.shape or offsets.shape != (*z.shape, z.shape[-1]):
        raise ValueError("Inconsistent split dimensions")
    w = logits.softmax(-1) if interior else simplex(logits)
    d = center(offsets)
    return w, z.unsqueeze(-2) + (d - (w.unsqueeze(-2) @ d))


class DualActor(nn.Module):
    """One policy per game. The prior is required only at initialization."""

    def __init__(self, nx, types, horizon, *, width=64, interior=False, separate=False):
        super().__init__()
        if min(nx, types, horizon, width) < 1:
            raise ValueError("Invalid dimensions")
        self.horizon = horizon
        self.interior = interior
        self.separate = separate
        self.register_buffer("mean", torch.zeros(nx))
        self.register_buffer("scale", torch.ones(nx))
        self.register_buffer("dual_scale", torch.ones(()))

        def head(inputs, outputs):
            return nn.Sequential(
                nn.Linear(inputs, width),
                nn.SiLU(),
                nn.Linear(width, width),
                nn.SiLU(),
                nn.Linear(width, outputs),
            )

        self.initial = head(nx + types, types)

        def make_branch():
            return head(nx + types + 1, types * (types + 1))

        self.branches = (
            nn.ModuleList(make_branch() for _ in range(horizon))
            if separate
            else make_branch()
        )

    @torch.no_grad()
    def spread_initial_offsets(self, scale):
        """Optional initialization in centered type coordinates.

        A regular simplex separates branch targets at initialization. This
        only changes trainable biases. Exchangeable labels, free masses and
        all target offsets remain available throughout training.
        """
        if not 0 < scale < float("inf"):
            raise ValueError("Invalid initialization scale")
        n = self.initial[-1].out_features
        eye = torch.eye(n, device=self.mean.device, dtype=self.mean.dtype)
        for head in self.branches if self.separate else [self.branches]:
            bias = head[-1].bias.view(n, n + 1)
            bias[:, 1:].add_(scale * center(eye))

    @torch.no_grad()
    def normalize_from(self, states, targets):
        if (
            states.ndim != 2
            or targets.ndim != 2
            or not (torch.isfinite(states).all() and torch.isfinite(targets).all())
            or min(len(states), len(targets)) < 1
        ):
            raise ValueError("Expected finite normalization samples")
        self.mean.copy_(states.mean(0))
        scale = states.std(0, correction=0)
        self.scale.copy_(torch.where(scale > 1e-10, scale, 1.0))
        d = center(targets).square().mean().sqrt()
        self.dual_scale.copy_(torch.where(d > 1e-10, d, 1.0))

    def root(self, x, p):
        if (
            not torch.isfinite(p).all()
            or (p < 0).any()
            or (p.sum(-1) - 1).abs().max() > 1e-6
        ):
            raise ValueError("Expected a simplex prior")
        a = torch.cat(((x - self.mean) / self.scale, p), -1)
        return self.dual_scale * center(self.initial(a))

    def forward(self, k, x, z):
        if not 0 <= k < self.horizon:
            raise IndexError(k)
        t = torch.full_like(z[..., :1], (self.horizon - k) / self.horizon)
        a = torch.cat(
            ((x - self.mean) / self.scale, center(z) / self.dual_scale, t), -1
        )
        head = self.branches[k] if self.separate else self.branches
        out = head(a).reshape(*z.shape, z.size(-1) + 1)
        return split(
            z, out[..., 0], self.dual_scale * out[..., 1:], interior=self.interior
        )


def branch_loss(actor, stage, k, x, z):
    """Differentiate through the supplied current pure-branch solve."""
    w, y = actor(k, x, z)
    value, v = stage.pure(x.unsqueeze(-2), y)
    return (w * value).sum(-1), w, y, v


class DualPolicy:
    """Frozen learned decisions. No information about the current informed move."""

    def __init__(self, game, actor, stages):
        from copy import deepcopy

        if len(stages) != game.cfg.K or actor.horizon != game.cfg.K:
            raise ValueError("Incorrect horizon")
        self.actor = deepcopy(actor).eval().requires_grad_(False)
        self.stages = stages
        self.tau = game.cfg.tau
        self.R, self.S = (
            torch.as_tensor(a, dtype=actor.mean.dtype, device=actor.mean.device).clone()
            for a in (game.R, game.S)
        )

    @torch.no_grad()
    def root(self, x, p):
        return self.actor.root(x, p)

    @torch.no_grad()
    def decide(self, k, x, z):
        loss, w, y, v = branch_loss(self.actor, self.stages[k], k, x, z)
        if (w < 0).any() or not all(torch.isfinite(t).all() for t in (loss, w, y, v)):
            raise ArithmeticError("Invalid dual decision")
        torch.testing.assert_close(w.sum(-1), torch.ones_like(loss))
        torch.testing.assert_close((w[..., None] * y).sum(-2), z)
        return w, y, v

    @torch.no_grad()
    def advance(self, target, u, v):
        """Called only after a label was sampled and both actions were revealed."""

        def costs(a, M):
            return torch.einsum("...i,tij,...j->...t", a, M, a)

        return target - self.tau * (costs(u, self.R) - costs(v, self.S)) / 2
