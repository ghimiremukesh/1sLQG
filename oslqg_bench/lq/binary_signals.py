"""Conditional logits on a complete binary time grid.

A uniform subtree with identical continuations is stored once. Its two
identical actions are a single physical choice. This identity is for the
unencoded objective on a symmetric solution branch. Artificially separating
two duplicate actions during execution would give a different policy.
"""

import torch

from .flight_tree import initialization


class BinarySignals:
    """Conditional probabilities for any complete binary decision grid."""

    def __init__(self, steps, seed, branching):
        if not 1 <= steps <= 62:
            raise ValueError("Expected between 1 and 62 levels")
        levels = initialization(steps, seed, branching)
        self.histories = tuple(
            tuple((int(i) >> j) & 1 for j in reversed(range(k)))
            for k, level in enumerate(levels)
            for i in level
        )
        index = {h: i for i, h in enumerate(self.histories)}
        paths = []
        # For each branching edge, add its log probability to all its leaves.
        # The final segment contains no further type-dependent draws.
        source = []
        dest = []
        for h in self.histories:
            for a in (0, 1):
                e = h + (a,)
                if e in index:
                    continue
                for k, b in enumerate(e):
                    source.append(2 * index[e[:k]] + b)
                    dest.append(len(paths))
                paths.append(e + (0,) * (steps - len(e)))
        self.paths = tuple(paths)
        self.source = torch.tensor(source)
        self.dest = torch.tensor(dest)
        self.seed = seed

    def initial(self, bias=3.0):
        g = torch.Generator().manual_seed(self.seed)
        noise = (
            torch.randn(len(self.histories), 2, 2, dtype=torch.float64, generator=g)
            * 0.15
        )
        return noise + noise.new_tensor([bias / 2, -bias / 2])

    def masses(self, logits, prior):
        """Return joint probabilities in leaf by type order."""
        if logits.shape != (len(self.histories), 2, 2) or logits.dtype != torch.float64:
            raise ValueError("Expected double conditional logits")
        prior = torch.as_tensor(prior, dtype=logits.dtype, device=logits.device)
        if (
            prior.shape != (2,)
            or (prior < 0).any()
            or abs(prior.sum().item() - 1) > 1e-12
        ):
            raise ValueError("Invalid prior")
        logp = logits.log_softmax(-1).transpose(1, 2).reshape(-1, 2)
        logmass = logits.new_zeros((len(self.paths), 2))
        logmass.index_add_(
            0, self.dest.to(logits.device), logp[self.source.to(logits.device)]
        )
        return prior * logmass.exp()
