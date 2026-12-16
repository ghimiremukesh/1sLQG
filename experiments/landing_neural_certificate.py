"""Numerical lower certificates for the fixed neural landing controller.

After eliminating the dynamics, write y = (1, hidden outputs, P1 controls).
For each type the payoff is y' Q y. Let h = tanh(z), r = z - h. Both h and r
are odd nondecreasing functions of z. Thus (h_i - h_j)(r_i - r_j) >= 0,
also with j reflected about zero or replaced by a fixed anchor. If

    Q + diag(d, 0) - sum(nonnegative multipliers * product matrices) > 0,

then y' Q y >= -sum(d), because |h_i| <= 1 and d[1:] >= 0. The search is
heuristic. Replay checks the matrix directly in the original coordinates.
These are floating-point PSD checks with slack, not interval arithmetic.
"""

import argparse

import numpy as np
from scipy.linalg import eigh
from scipy.optimize import minimize

_KNOTS = np.array([0.0, 0.75, -0.75, 2.0, -2.0])
_H = np.tanh(_KNOTS)
_R = _KNOTS - _H


def condense(a, w):
    """Return quadratic payoffs and the maps from y to r for both types."""
    # Identical running costs mean command()'s payoff difference stays zero.
    if any(not np.array_equal(M[0], M[1]) for M in (a.R, a.S)):
        raise ValueError(
            "The landing relaxation requires type-independent running costs"
        )
    n, m, steps = len(a.x), a.C.shape[1], len(w)
    A = w[:, : a.d * (n + 2)].reshape(steps, n + 2, a.d)
    B = w[:, a.d * (n + 2) :].reshape(steps, -1, m) * a.vscale
    cut = 1 + (steps - 1) * a.d
    basis = np.eye(cut + steps * a.B.shape[1])
    hidden = basis[1:cut].reshape(steps - 1, a.d, -1)
    U = basis[cut:].reshape(steps, a.B.shape[1], -1)
    X = a.x[:, None] * basis[0]
    Q = np.zeros((2, len(basis), len(basis)))
    rows = []
    for t in range(steps):
        z = (
            A[t, :-2].T @ ((X - a.center[t, :, None] * basis[0]) / a.scale[t, :, None])
            + A[t, -1, :, None] * basis[0]
        )
        if t == 0:
            h = np.tanh(z[:, :1]) * basis[0]  # Initial state is fixed.
        else:
            h = hidden[t - 1]
            rows.append(z - h)
        V = a.base[t] @ np.vstack([X, basis[0]]) + B[t].T @ np.vstack([h, basis[0]])
        Q += U[t].T @ a.R @ U[t] - V.T @ a.S @ V
        X = a.A @ X + a.B @ U[t] + a.C @ V
    Y = np.vstack([X, basis[0]])
    Q += Y.T @ a.P @ Y
    return (Q + Q.transpose(0, 2, 1)) / 4, np.vstack(rows)


def _pairs(count, width):
    # Only within-step pairs, to limit the number of multipliers.
    offsets = np.arange(0, count, width)[:, None]
    return tuple((offsets + v).ravel() for v in np.triu_indices(width, 1))


def _matrix(Q, Z, pairs, x):
    """Subtract the weighted sector products and add the diagonal shift."""
    i, j = pairs
    k = len(Z) + 1
    stop = k + len(Z) * len(_H)
    tau = x[k:stop].reshape(len(Z), len(_H))
    diff, plus = x[stop:].reshape(2, len(i))
    T = np.zeros((len(Z), len(Z)))
    T[i, j] = T[j, i] = plus - diff
    T[np.diag_indices(len(Z))] = tau.sum(1) + sum(
        np.bincount(idx, diff + plus, minlength=len(Z)) for idx in pairs
    )
    P = Q.copy()
    P[np.diag_indices(k)] += x[:k]
    P[1:k] -= T @ Z
    P[0] += (tau @ _H) @ Z
    P[0, 1:k] += tau @ _R
    P[0, 0] -= tau.sum(0) @ (_H * _R)
    return (P + P.T) / 2


def verify(a, w, multipliers):
    """Verify both types without trusting the optimizer or a stored value."""
    Q, Z = condense(a, w)
    pairs = _pairs(len(Z), a.d)
    k = 1 + len(Z)
    expected = k + len(Z) * len(_H) + 2 * len(pairs[0])
    if (
        multipliers.shape != (2, expected)
        or not np.isfinite(multipliers).all()
        or np.any(multipliers[:, 1:] < 0)
    ):
        raise ValueError("Invalid landing multipliers")
    for M, x in zip(Q, multipliers, strict=True):
        P = _matrix(M, Z, pairs, x)
        if not np.isfinite(P).all():
            raise ValueError("Non-finite landing quadratic")
        margin = 1e-10 * max(1.0, np.linalg.norm(P, ord=np.inf))
        np.linalg.cholesky(P - margin * np.eye(len(P)))
    return -a.p @ multipliers[:, :k].sum(1)


def _search(Q, Z, width):
    """Approximate SDP dual via a penalty on negative eigenvalues."""
    k, n = len(Z) + 1, len(Q)
    pairs = _pairs(len(Z), width)
    i, j = pairs
    raw = Q, Z
    # Complete the square and whiten the unbounded informed controls.
    T = np.eye(n)
    T[k:, :k] = -np.linalg.solve(Q[k:, k:], Q[k:, :k])
    T[k:, k:] = np.linalg.inv(np.linalg.cholesky(Q[k:, k:]).T)
    Q, Z = T.T @ Q @ T, Z @ T
    diag = np.abs(Q[:k, :k]).sum(1) + 0.005
    norm = np.sqrt(np.r_[diag, np.ones(n - k)])
    weight = 1 / np.outer(norm, norm)
    scale = np.sqrt(diag[1:]) / np.linalg.norm(Z / norm, axis=1)
    scales = np.r_[
        diag, np.repeat(scale, len(_H)), np.tile(np.minimum(scale[i], scale[j]), 2)
    ]
    x = np.zeros_like(scales)
    x[:k] = 1
    correction = np.zeros_like(Q)

    def negative(P):
        values, vectors = eigh(
            P * weight - alpha * correction, subset_by_value=(-np.inf, 0.0)
        )
        return values, (vectors * (-values)) @ vectors.T

    def objective(x):
        y = x * scales
        values, D = negative(_matrix(Q, Z, pairs, y))
        D *= weight
        M = Z @ D[1:k].T
        product = (
            M.diagonal()[:, None]
            - (Z @ D[0])[:, None] * _H
            - D[0, 1:k, None] * _R
            + D[0, 0] * (_H * _R)
        )
        off = M[i, j] + M[j, i]
        diagonal = M[i, i] + M[j, j]
        grad = np.r_[
            alpha - D.diagonal()[:k], product.ravel(), diagonal - off, diagonal + off
        ]
        return alpha * y[:k].sum() + 0.5 * (values @ values), grad * scales

    bounds = [(None, None)] + [(0, None)] * (len(x) - 1)
    for alpha in [0.1, 0.03, 0.01, 0.003, 0.001]:
        x = minimize(
            objective,
            x,
            method="L-BFGS-B",
            jac=True,
            bounds=bounds,
            options={"maxiter": 65, "ftol": 1e-13, "maxcor": 15},
        ).x
        P = _matrix(Q, Z, pairs, x * scales)
        correction = negative(P)[1] / alpha

    # Repair the Schur complement, including slack for numerical replay.
    P = _matrix(*raw, pairs, x * scales)
    P -= 1e-8 * max(1.0, np.linalg.norm(P, ord=np.inf)) * np.eye(n)
    G = P[:k, :k] - P[:k, k:] @ np.linalg.solve(P[k:, k:], P[k:, :k])
    smallest = eigh(G * weight[:k, :k], subset_by_index=(0, 0), eigvals_only=True)[0]
    x[:k] += max(0.0, -smallest) + 1e-5
    return x * scales


def generate(seed, *, folder=None):
    """Regenerate one certificate archive, including every trained checkpoint."""
    from .cams_riccati import BASE, network

    if folder is None:
        folder = BASE / "riccati" / str(seed)
    a, weights, doc, digest = network(folder, certificates=False)
    if doc["seed"] != seed:
        raise ValueError("Wrong dual seed")
    rows = []
    for step, w in zip(a.steps[1:], weights[1:], strict=True):
        Q, Z = condense(a, w)
        row = np.stack([_search(M, Z, a.d) for M in Q])
        print(seed, step, verify(a, w, row), flush=True)
        rows.append(row)
    np.savez_compressed(
        folder / "landing-certificate.npz",
        sha256=digest,
        steps=a.steps[1:],
        multipliers=rows,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed", type=int)
    generate(parser.parse_args().seed)
