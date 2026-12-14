"""Dense-logit flight training with analytically summed uniform subtrees.

Indices in each level use binary public histories, starting at zero.
Every omitted row represents two zero logits per type, including in the
backward pass. Only the type-weighted terminal flight game is supported.
"""

from dataclasses import dataclass

import numpy as np
import torch


def initialization(K, seed, branching=0.08):
    """Randomly initialize a prefix-closed collection of histories.

    With probability branching both children receive random initializations.
    Otherwise only the first child does. The other subtree starts uniform.
    All thirty decision levels have trainable signals.
    """
    if not 0 <= branching <= 1 or K < 1:
        raise ValueError("Invalid initialization")
    rng = np.random.default_rng(seed)
    levels = [np.array([0])]
    for _ in range(K - 1):
        a = levels[-1] * 2
        levels.append(np.sort(np.r_[a, a[rng.random(len(a)) < branching] + 1]))
    return levels


@dataclass
class Score:
    primal: torch.Tensor
    simultaneous: torch.Tensor
    encoding: torch.Tensor
    innovation: torch.Tensor


def _solve(M, l):
    # M stores P, q, c in its last dimension.
    P, q, c = M.unbind(-1)
    d = 1 + l * P
    return torch.stack((P / d, q / d, c - l * q.square() / d), -1)


class FlightTree:
    def __init__(self, task, levels):
        if task.name != "flight-landing" or len(levels) != task.steps:
            raise ValueError("Expected the complete private-weight flight task")
        self.K = task.steps
        self.levels = levels
        self.widths = [len(a) for a in levels]
        self.count = sum(self.widths)
        self.indices = []
        parents = np.array([0])
        for a in levels:
            a = np.asarray(a)
            idx = np.searchsorted(parents, a)
            if (
                not len(a)
                or (np.diff(a) <= 0).any()
                or (idx >= len(parents)).any()
                or not np.array_equal(parents[idx], a)
            ):
                raise ValueError("Invalid active prefixes")
            self.indices.append(torch.as_tensor(idx))
            parents = np.column_stack([2 * a, 2 * a + 1]).ravel()
        select = [0, 1, 2, 6, 7, 8]
        self.project = torch.tensor(np.linalg.matrix_power(task.A, self.K)[select])
        self.effort = torch.tensor([task.R[0, 0, 0], task.S[0, 0, 0]]) * task.dt / 2
        h = []
        for t in range(self.K):
            F = np.linalg.matrix_power(task.A, self.K - 1 - t) @ np.c_[task.B1, task.B2]
            np.testing.assert_allclose(
                F[select], np.eye(6) * F[0, 0], atol=1e-14, rtol=0
            )
            h.append(F[0, 0])
        self.h = torch.tensor(h, dtype=torch.float64)
        self.l = self.h[:, None] ** 2 / self.effort
        self.tail = torch.cat(
            [self.l.flip(0).cumsum(0).flip(0), self.l.new_zeros(1, 2)]
        )
        W = np.diagonal(task.Q, axis1=1, axis2=2)[:, :3] / 2
        target = task.targets
        ref = np.stack((W, W * target, W * target**2), -1)
        self.terminal = torch.tensor(ref.reshape(2, 9))
        for i in range(2):
            q = np.r_[ref[i, :, 1], np.zeros(3)]
            block = np.r_[W[i], np.zeros(3)]
            if (
                not np.array_equal(task.Q[i], 2 * np.diag(np.r_[block, -block]))
                or not np.array_equal(task.q[i], 2 * np.r_[-q, q])
                or task.c[i] != 0
                or not np.array_equal(task.R[i], task.R[0, 0, 0] * np.eye(3))
                or not np.array_equal(task.S[i], task.S[0, 0, 0] * np.eye(3))
                or np.min(W[i]) <= 0
                or self.effort.min() <= 0
            ):
                raise ValueError(
                    "Expected two independent trackers with common effort weights"
                )

    def evaluate(self, x, p, logits, delta=None, *, actions=None):
        """Batched primal value, optionally with exact simultaneous scoring.

        logits[batch, history, type, label] are in level order. Scoring
        freezes the primal controls including the original action encoder.
        """
        n = len(x)
        if (
            x.shape != (n, 12)
            or p.shape != (n, 2)
            or logits.shape != (n, self.count, 2, 2)
            or (p <= 0).any()
            or (p.sum(1) - 1).abs().max() > 1e-12
            or (delta is not None and not 0 < delta < np.inf)
        ):
            raise ValueError("Invalid states, probabilities, logits or separation")
        alpha = logits.softmax(-1).split(self.widths, 1)
        y = (x @ self.project.T).reshape(n, 2, 3)
        belief = p[:, None]
        mass = belief.new_ones(n, 1)
        weights = []
        joint = []
        beliefs = []
        variance = []
        for t, idx in enumerate(self.indices):
            parent = belief[:, idx]
            cond = (parent.unsqueeze(-1) * alpha[t]).transpose(2, 3)
            w = cond.sum(-1)
            weights.append(w)
            belief = (cond / w.unsqueeze(-1)).flatten(1, 2)
            if delta is not None:
                mass = (mass[:, idx, None] * w).flatten(1, 2)
                joint.append(mass)
                diff = belief[:, :, 0] - parent[:, :, 0].repeat_interleave(2, dim=1)
                variance.append((mass * diff.square()).sum(1))
            beliefs.append(belief)
        terminal = (torch.cat(beliefs, 1) @ self.terminal).view(n, -1, 3, 3)
        terms = terminal.split([2 * m for m in self.widths], 1)
        continuation = None
        edges = []
        players = [0, 1] if delta is None else [0, 1, 1]
        for t in reversed(range(self.K)):
            M = _solve(terms[t].unsqueeze(2), self.tail[t + 1, players, None])
            if continuation is not None:
                M = M.index_copy(1, self.indices[t + 1], continuation)
            edge = _solve(M[:, :, :2], self.l[t, :, None])
            w = weights[t][..., None, None, None]
            base = (w * edge.unflatten(1, (-1, 2))).sum(2)
            if delta is not None:
                edges.append((M[:, :, 0, 0, 0], edge[:, :, 0, :, :2]))
                avg = (w.squeeze(-1) * M[:, :, 2].unflatten(1, (-1, 2))).sum(2)
                sim = _solve(avg, self.l[t, 1])
                base = torch.cat([base, sim.unsqueeze(2)], 2)
            continuation = base
        P, q, c = continuation[:, 0].unbind(-1)
        values = ((P * y[:, players] - 2 * q) * y[:, players] + c).sum(-1)
        primal = values[:, 0] - values[:, 1]
        if not torch.isfinite(values).all():
            raise ArithmeticError("Invalid value or posterior")
        if delta is None:
            return primal
        extra = primal.new_zeros(n)
        Y = y[:, 0, None]
        for t, (post, feedback) in enumerate(reversed(edges)):
            current = Y[:, self.indices[t]].repeat_interleave(2, dim=1)
            P, q = feedback.unbind(-1)
            u = self.h[t] / self.effort[0] * (q - P * current)
            close = (u[:, 1::2] - u[:, ::2]).norm(dim=-1) <= delta
            u = u.clone()
            u[:, 1::2, 0] += 3 * delta * close
            Y = current + self.h[t] * u
            if actions is not None:
                actions.append((u, joint[t], beliefs[t]))
            curvature = self.effort[0] + self.h[t] ** 2 * post[:, 1::2]
            extra += (joint[t][:, 1::2] * curvature * close).sum(1)
            if t + 1 < self.K:
                # All labels in a uniform suffix are retained. Half are shifted.
                dormant = torch.ones(post.shape[1], dtype=torch.bool)
                dormant[self.indices[t + 1]] = False
                if dormant.any():
                    W = terms[t][:, dormant, 0, 0, None]
                    P = W / (1 + W * self.tail[t + 2 :, 0])
                    H = self.effort[0] + self.h[t + 1 :] ** 2 * P
                    extra += 0.5 * (joint[t][:, dormant] * H.sum(-1)).sum(1)
        extra = extra * (3 * delta) ** 2
        return Score(
            primal, values[:, 0] - values[:, 2] + extra, extra, torch.stack(variance, 1)
        )
