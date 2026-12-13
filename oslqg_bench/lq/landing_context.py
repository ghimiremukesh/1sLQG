"""Frozen strategies for landing games with separable private terminal costs."""

import numpy as np
from scipy.linalg import eigh

from .amortized_security import context_features
from .security import HistoryPolicy, SequenceGame


def augmented(g):
    """Physical payoff Hessian acting on (U,V,x,1)."""
    A, B, C, Q, q, c = map(np.asarray, (g.A, g.B1, g.B2, g.Q, g.q, g.c))
    k = g.cfg.K
    W = np.column_stack(
        [np.linalg.matrix_power(A, t) @ b for b in (B, C) for t in reversed(range(k))]
        + [np.linalg.matrix_power(A, k)]
    )
    H = np.pad(W.T @ Q @ W, ((0, 0), (0, 1), (0, 1)))
    H[:, :-1, -1] = q @ W
    H[:, -1, :-1] = q @ W
    H[:, -1, -1] = 2 * c
    m = k * (B.shape[1] + C.shape[1])
    H[:, :m, :m] = SequenceGame.condense(g, np.zeros(len(A))).matrix[:, :m, :m]
    return H


def eliminate(H, n):
    """Eliminate the first n controls from the two quadratic forms."""
    np.linalg.cholesky(H[:, :n, :n])
    M = np.linalg.solve(H[:, :n, :n], -H[:, :n, n:])
    return H[:, n:, n:] + H[:, n:, :n] @ M, M


def factors(H, n):
    """Simultaneously diagonalize a positive definite two-type pencil."""
    w, E = eigh(H[0, :n, :n], H[1, :n, :n])
    if w.min() <= 0:
        raise ValueError("Indefinite pencil")
    return w, E, -E.T @ H[:, :n, n:]


def forward(model, key, a, f):
    weights = np.array([a, 1 - a])
    rhs = weights @ (model[key + "rhs"] @ f)
    return model[key + "E"] @ (rhs / (a * model[key + "w"] + 1 - a))


class LandingPolicy:
    def __init__(self, model):
        self.model = model

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as d:
            return cls(dict(d))

    @classmethod
    def fit(cls, g, gains, posteriors):
        H = augmented(g)
        n = g.cfg.K * 3
        if np.any(H[:, :n, n : 2 * n]):
            raise ValueError("P1 and P2 costs must be separable")
        data = {"gains": np.stack(gains), "posteriors": posteriors}

        def store(key, M, j):
            data[key + "w"], data[key + "E"], data[key + "rhs"] = factors(M, j)

        for b in range(2):
            t = n - 9 + 3 * b
            idx = np.r_[t:n, 0:t, 2 * n : H.shape[1]]
            S, data[f"tail{b}"] = eliminate(H[:, idx][:, :, idx], n - t)
            store(f"u{b}", S, t)
        for j, G in enumerate(gains):
            HistoryPolicy(np.zeros((g.cfg.K, 3)), G)
            T = np.eye(H.shape[1])
            T[n : 2 * n, :n] = G.reshape(n, n)
            S, _ = eliminate(T.T @ H @ T, n)
            data[f"value{j}"] = S
            store(f"v{j}", -S, n)
        return cls(data)

    def __call__(self, x, p):
        """No online fit. Return path types, joint masses, controls and P2."""
        m = self.model
        f = context_features(x, p, m["posteriors"].shape[1] - 1)
        f = np.r_[f[:-2], 1.0]
        p = np.asarray(p)
        if min(p) <= 0:
            raise ValueError("Use an interior prior")
        a, b = np.clip(m["posteriors"] @ f, 0, 1)
        if a >= b:
            raise ValueError("Context outside the fitted posterior range")
        prob = np.clip((b - p[0]) / (b - a), 0, 1)
        types, mass, paths = [], [], []
        for branch, (w, q) in enumerate(
            ((prob, min(p[0], a)), (1 - prob, max(p[0], b)))
        ):
            if w == 0:
                continue
            prefix = forward(m, f"u{branch}", q, f)
            tail = m[f"tail{branch}"] @ np.r_[prefix, f]
            for i, r in enumerate((q, 1 - q)):
                if r > 0:
                    types.append(i)
                    mass.append(w * r)
                    paths.append(np.r_[prefix, tail[i]].reshape(-1, 3))
        # Each expert predicts its guaranteed value with a stored quadratic.
        candidates = []
        for j, gain in enumerate(m["gains"]):
            d = forward(m, f"v{j}", p[0], f)
            y = np.r_[d, f]
            value = p @ (y @ m[f"value{j}"] @ y) / 2
            candidates.append((value, HistoryPolicy(d.reshape(-1, 3), gain)))
        value, policy = max(candidates, key=lambda item: item[0])
        return np.array(types), np.array(mass), np.stack(paths), policy, value
