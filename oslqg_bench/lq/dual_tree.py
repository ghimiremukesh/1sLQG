"""Finite P2 feedback trees with differentiable typewise Riccati responses."""

from dataclasses import dataclass
from math import prod

import numpy as np
import torch
from torch.nn.functional import pad

from .security import HistoryPolicy, SequenceGame, _fit_stage


@dataclass(frozen=True)
class FeedbackTree:
    """Rows act on [1, u_0, ..., u_{t-1}]. Labels are P2's own draws."""

    rows: tuple
    probabilities: tuple
    conditional: tuple
    security: np.ndarray
    du: int
    timing: str

    def save(self, stream):
        arrays = {
            f"{key}_{i}": a
            for key in ("rows", "probabilities", "conditional")
            for i, a in enumerate(getattr(self, key))
        }
        np.savez_compressed(
            stream,
            steps=len(self.rows),
            du=self.du,
            timing=self.timing,
            security=self.security,
            **arrays,
        )

    @classmethod
    def load(cls, stream):
        with np.load(stream, allow_pickle=False) as data:

            def levels(key):
                return tuple(data[f"{key}_{i}"] for i in range(int(data["steps"])))

            timing = str(data["timing"])
            return cls(
                levels("rows"),
                levels("probabilities"),
                levels("conditional") if timing == "lower" else (),
                data["security"],
                int(data["du"]),
                timing,
            )

    def _node(self, labels):
        node = 0
        for level, a in enumerate(labels):
            width = self.probabilities[level].shape[1]
            if not isinstance(a, (int, np.integer)) or not 0 <= a < width:
                raise ValueError("Invalid label")
            node = node * width + a
        return node

    def choices(self, history, labels=()):
        """Return conditional probabilities and physical actions before u_t."""
        t = len(labels)
        if t >= len(self.rows):
            raise ValueError("No more actions")
        node = self._node(labels)
        u = np.asarray(history, dtype=float)
        if (
            not ((t == 0 and u.shape == (0,)) or u.shape == (t, self.du))
            or not np.isfinite(u).all()
        ):
            raise ValueError("Provide exactly the completed P1 controls")
        h = np.r_[1.0, u.ravel()]
        p = self.probabilities[t][node].copy()
        idx = slice(node * len(p), (node + 1) * len(p))
        return p, self.rows[t][idx] @ h

    def split(self, dual, history, labels=()):
        """Lower game. Subtract the realized typewise stage costs after play."""
        if self.timing != "lower":
            raise ValueError("Pre-response splitting is defined for lower timing")
        p, actions = self.choices(history, labels)
        node = self._node(labels)
        dual = np.asarray(dual, dtype=float)
        if dual.shape != self.security.shape or not np.isfinite(dual).all():
            raise ValueError("Expected one finite dual coordinate per type")
        h = np.r_[1.0, np.asarray(history).ravel()]
        E = self.conditional[len(labels)][node * len(p) : (node + 1) * len(p)]
        b = (h @ E @ h) / 2
        return p, actions, dual + (b - p @ b)

    def leaf(self, labels):
        """Freeze the draws. Future labels remain unavailable during play."""
        k = len(self.rows)
        if len(labels) != k:
            raise ValueError("Expected one draw per step")
        self._node(labels)
        gain = np.zeros((k, self.rows[0].shape[1], k, self.du))
        offset = np.zeros(gain.shape[:2])
        node = 0
        for t, a in enumerate(labels):
            node = node * self.probabilities[t].shape[1] + a
            row = self.rows[t][node]
            offset[t] = row[:, 0]
            gain[t, :, :t] = row[:, 1:].reshape(len(row), t, self.du)
        return HistoryPolicy(offset, gain)


def _scaling(H, n):
    """Preserve completed histories under lower-triangular whitening."""
    m = len(H) - n - 1

    def factor(block):
        return np.linalg.cholesky(block[::-1, ::-1])[::-1, ::-1].T

    right = np.eye(n + 1)
    try:
        U = factor(H[:n, :n])
        V = np.tril(np.linalg.inv(factor(-H[n:-1, n:-1])))
        center = np.linalg.solve(H[:-1, :-1], -H[:-1, -1])
    except np.linalg.LinAlgError:
        return np.eye(m), right, np.zeros(m)
    right[1:, 1:] = U
    right[1:, 0] = -U @ center[:n]
    return V, right, center[n:]


class DualTree:
    """Fit causal gains and conditional logits for a specified branching profile.

    Lower timing exposes the current label to P1. Simultaneous timing exposes
    only past labels. Both give conservative security if past labels are private.
    """

    def __init__(self, game: SequenceGame, prior, widths, *, timing="lower"):
        self.game = game
        self.widths = tuple(widths)
        if timing not in ("lower", "simultaneous"):
            raise ValueError("Invalid timing")
        self.timing = timing
        if len(self.widths) != game.steps or any(
            not isinstance(w, (int, np.integer)) or w < 1 for w in self.widths
        ):
            raise ValueError("Expected positive integer widths for every move")
        self.prior = torch.as_tensor(game._prior(prior))
        self.H = torch.as_tensor(game.matrix, dtype=torch.double)
        n = game.steps * game.du
        mean = np.tensordot(self.prior.numpy(), game.matrix, axes=1)
        self.left, self.right, self.shift = map(torch.as_tensor, _scaling(mean, n))
        self.eye = torch.eye(n + 1, dtype=torch.double)
        self.shapes = []
        count = 1
        for t, w in enumerate(self.widths):
            self.shapes.extend([(count, w - 1), (count * w, game.dv, 1 + t * game.du)])
            count *= w
        self.leaves = count

    def initial(self, seed=0):
        z = np.zeros(sum(map(prod, self.shapes)))
        if self.leaves > 1:
            z = np.random.default_rng(seed).normal(0, 0.003, len(z))
        return z

    def _tree(self, z):
        parts = iter(
            a.reshape(s)
            for a, s in zip(
                z.split(list(map(prod, self.shapes))), self.shapes, strict=True
            )
        )
        rows, probs = [], []
        for _ in self.widths:
            probs.append(pad(next(parts), (0, 1)).softmax(1))
            row = next(parts)
            rows.append(
                pad(row, (0, len(self.eye) - row.shape[-1])).repeat_interleave(
                    self.leaves // len(row), dim=0
                )
            )
        V = (
            self.left @ torch.cat(rows, dim=1) @ self.right
            + self.shift[:, None] * self.eye[0]
        )
        return V, probs

    def evaluate(self, z, mu=0.0, *, export=False):
        V, probs = self._tree(z)
        T = torch.cat(
            [
                self.eye[1:].expand(self.leaves, -1, -1),
                V,
                self.eye[:1].expand(self.leaves, -1, -1),
            ],
            dim=1,
        )
        D = T[:, None].mT @ self.H @ T[:, None]
        D = (D + D.mT) / 2
        du, dv = self.game.du, self.game.dv
        barrier = 0.0
        reach = z.new_ones(1)
        masses = []
        for p in probs:
            reach = (reach[:, None] * p).flatten()
            masses.append(reach)

        def average(M, p):
            return (M.unflatten(0, p.shape) * p[..., None, None, None]).sum(1)

        conditional = []
        for t in reversed(range(self.game.steps)):
            p = probs[t]
            lower = self.timing == "lower"
            if not lower:
                D = average(D, p)
            C = D[..., -du:, -du:]
            B = D[..., -du:, :-du]
            L = torch.linalg.cholesky(C)
            E = D[..., :-du, :-du] - B.mT @ torch.cholesky_solve(B, L)
            E = (E + E.mT) / 2
            if mu:
                weights = masses[t] if lower else masses[t].reshape(p.shape).sum(1)
                barrier = barrier + weights @ (
                    2 * L.diagonal(dim1=-2, dim2=-1).log().sum(-1)
                )
            if export and lower:
                conditional.append(E.detach().numpy())
            D = average(E, p) if lower else E
        sigma = D[0, :, 0, 0] / 2
        if not export:
            return self.prior @ (sigma + mu * barrier)
        rows = tuple(
            V[:: self.leaves // p.numel(), t * dv : (t + 1) * dv, : 1 + t * du]
            .detach()
            .numpy()
            .copy()
            for t, p in enumerate(probs)
        )
        return FeedbackTree(
            rows,
            tuple(p.detach().numpy() for p in probs),
            tuple(reversed(conditional)),
            sigma.detach().numpy(),
            du,
            self.timing,
        )

    def fit(self, *, seed=0, maxiter=500):
        def objective(raw, mu):
            z = torch.tensor(raw, requires_grad=True)
            try:
                loss = -self.evaluate(z, mu)
            except torch.linalg.LinAlgError:
                return np.inf, None
            (grad,) = torch.autograd.grad(loss, z)
            return loss.item(), grad.detach().numpy()

        z = self.initial(seed)
        if not np.isfinite(objective(z, 0.0)[0]):
            z = np.zeros_like(z)
            if not np.isfinite(objective(z, 0.0)[0]):
                raise ValueError("Initial response lacks strict curvature")
        stages = []
        for mu in (1e-3, 1e-5, 1e-7, 0.0):
            z, steps, status = _fit_stage(objective, z, mu, maxiter)
            stages.append((mu, steps, status))
        return self.evaluate(torch.as_tensor(z), export=True), stages
