"""Conditional logits on the complete CartPole time grid.

A uniform subtree with identical continuations is stored once. Its two
identical actions are a single physical choice. This identity is for the
unencoded objective on a symmetric solution branch. Artificially separating
two duplicate actions during execution would give a different policy.
"""

import numpy as np
import torch

from .cartpole_tree import CartPoleTree
from .flight_tree import initialization
from .primal_control import Decision, FrozenSignals, encode_opening


class Signals:
    def __init__(self, seed, branching):
        levels = initialization(50, seed, branching)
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
                paths.append(e + (0,) * (50 - len(e)))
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

    def physical(self, arm):
        if arm == "lq":
            return CartPoleTree(self.paths, "original", np.inf)
        return CartPoleTree(self.paths, arm)


def envelope(solver, x, mass, *, warm=None, tol=1.0e-11):
    """First derivative of the local physical value wrt signaling masses only."""
    if mass.dtype != torch.float64:
        raise ValueError("Expected double masses")
    result = solver.solve(x, mass.detach().cpu().numpy(), warm=warm, tol=tol)
    value = (mass * mass.new_tensor(result.prices)).sum()
    return value, result


class CartPoleFeedback(FrozenSignals):
    """A frozen signaling tree with physical feedback through terminal time.

    The physical commands are clipped before separating distinct labels.
    A single outgoing edge carries no information and never needs a shift.
    The derivative is local to fixed clipping and encoding decisions.
    """

    def __init__(self, root, mass, delta=1e-3):
        super().__init__(root, mass, delta)
        if 3 * delta > 1:
            raise ValueError("Invalid separation")
        self.limit = min(1.0, root.bound)

    def decide(self, state, history):
        h = tuple(history)
        if h not in self.layers:
            self.layers[h] = self.root.continuation(h)
        tree = self.layers[h]
        m = self.mass[self.root.groups[h]]
        m = m / m.sum()
        y = tree.solve(state, m, tol=1.0e-12)
        branches = sorted(tree.children[()])
        idx = [tree.index[b] for b in branches]
        u = y.variables[idx, 4:5]
        raw = np.clip(u, -self.limit, self.limit)
        actions = encode_opening(branches, raw, self.limit, self.delta)
        jac = {}
        shifted = []
        joint = {}
        for j, b in enumerate(branches):
            a = b[0]
            joint[a] = m[tree.groups[b]].sum(0)
            D = y.feedback[idx[j], 0:1].copy()
            if abs(u[j, 0]) >= self.limit:
                D.fill(0)
            jac[a] = D
            if abs(actions[a][0] - raw[j, 0]) > self.delta:
                shifted.append(a)
        return Decision(actions, joint, jac, tuple(shifted))
