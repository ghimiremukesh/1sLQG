"""Public-context feedback for the two scalar games with private effort costs."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.linalg import solve_triangular

from .amortized_security import ContextPair, context_features
from .causal import causal_game
from .security import HistoryPolicy, SequenceGame


def signed_factor(H):
    """Backward elimination in order v0,u0,v1,u1,... . Preserve causality."""
    n = len(H) // 2
    idx = np.arange(2 * n).reshape(2, n).T[:, ::-1].ravel()
    M = H[np.ix_(idx, idx)].copy()
    for j in reversed(range(len(idx))):
        s = 1.0 if j % 2 else -1.0
        if s * M[j, j] <= 0:
            raise ValueError("Invalid stage pivot")
        r = M[j, : j + 1] * s / np.sqrt(s * M[j, j])
        M[:j, :j] -= s * np.outer(r[:-1], r[:-1])
        M[j, : j + 1] = r
    order = np.argsort(idx)
    return np.tril(M)[np.ix_(order, order)]


def interpolation(a, b, radius):
    """Fit the two trajectories subject to a causal contraction constraint."""
    k = len(a)
    L = np.zeros((k, k))
    # P = I - L' L. At step t choose a row supported on [0,t).
    # The largest safe projection on the difference a is sqrt(a' P a).
    P = np.eye(k)
    for t in range(1, k):
        y = a[:t]
        d = P[:t, :t] @ y
        e = y @ d
        if e <= 1e-26:
            continue
        ratio = np.clip(b[t] / np.sqrt(e), -radius, radius)
        L[t, :t] = ratio * d / np.sqrt(e)
        P[:t, :t] -= np.outer(L[t, :t], L[t, :t])
    return L


@dataclass(frozen=True)
class EffortPolicy:
    center: np.ndarray
    denominator: np.ndarray
    W: np.ndarray
    D: np.ndarray
    radius: float

    def __call__(self, x, p):
        f = context_features(x, p, self.center.shape[-1] // 2 - 1)
        p = np.asarray(p)
        feat = np.r_[f[:-2], 1.0]
        z = (self.center @ np.kron(p, feat)) / (p @ self.denominator)
        k = len(self.D)
        U, V = z[:, :k], z[:, k:]
        physical = U + V @ self.D.T
        a, b = np.split(self.W @ np.r_[physical[1] - physical[0], V[1] - V[0]], 2)
        L = interpolation(a, b, self.radius)
        # Translate the causal equations back to the physical control history.
        J = self.W[k:] - L @ self.W[:k]
        G = solve_triangular(J[:, k:], -J[:, :k], lower=True)
        G = np.tril(G, -1)
        offset = V[0] - G @ physical[0]
        return ContextPair(
            HistoryPolicy(offset[:, None], G.reshape(k, 1, k, 1)), U[:, :, None], self.D
        )

    def save(self, path):
        with Path(path).open("xb") as stream:
            np.savez_compressed(stream, **vars(self))

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as d:
            return cls(**d)


def conditional(seq, p):
    """Private future responses sharing a common v0. Used for training only."""
    k = seq.steps
    keep = [k, -1]
    tail = np.r_[0:k, k + 1 : 2 * k]
    H = seq.matrix
    T = np.tile(np.eye(2 * k + 1)[:, keep], (2, 1, 1))
    T[:, tail, :] = -np.linalg.solve(H[:, tail][:, :, tail], H[:, tail][:, :, keep])
    Q = T.transpose(0, 2, 1) @ H @ T
    den = -Q[:, 0, 0]
    if min(den) <= 0:
        raise ValueError("Opening is not strictly concave")
    return (T @ np.array([p @ Q[:, 0, 1] / (p @ den), 1.0]))[:, :-1], den


def train_effort(game, states, priors, feedback):
    """Learn the shared conditional map, then select the contraction cap by security."""
    seqs = [SequenceGame.condense(game, x) for x in states]
    n = seqs[0].steps
    if seqs[0].du != 1 or seqs[0].dv != 1:
        raise ValueError("Scalar controls required")
    D = np.zeros((n, n))
    if feedback:
        D = causal_game(game, seqs[0])[1]
    T = np.eye(2 * n + 1)
    T[:n, n:-1] = D
    # A common lower Hessian for both type costs: cheapest P1, costliest P2.
    H = seqs[0].matrix[0, :-1, :-1].copy()
    H[n:, n:] -= game.cfg.tau * (np.max(game.S) - np.array(game.S)[0, 0, 0]) * np.eye(n)
    for M in seqs[0].matrix:
        if np.linalg.eigvalsh(M[:-1, :-1] - H).min() < -1e-9:
            raise ValueError("No common lower Hessian")
    W = signed_factor(H)
    X = []
    Y = []
    for seq, x, p in zip(seqs, states, priors, strict=True):
        reduced = SequenceGame(T.T @ seq.matrix @ T, n, 1, 1)
        z, den = conditional(reduced, p)
        X.append(np.kron(p, np.r_[x, 1]))
        Y.append(z.ravel() * (p @ den))
    coef, _, rank, _ = np.linalg.lstsq(X, Y, rcond=None)
    if rank != coef.shape[0]:
        raise ValueError("Insufficient training contexts")
    weights = coef.T.reshape(2, 2 * n, -1)

    def fit(r):
        model = EffortPolicy(weights, den, W, D, r)
        obj = np.mean(
            [
                p @ seq.best_response(model(x, p).p2)[0]
                for seq, x, p in zip(seqs, states, priors, strict=True)
            ]
        )
        return obj, model

    return max(
        (fit(r) for r in [0.5, 0.7, 0.85, 0.93, 0.97, 0.99]), key=lambda v: v[0]
    )[1]
