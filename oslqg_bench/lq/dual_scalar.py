"""Matrix-only binary backups with one scalar P2 control.

Retain exact quadratic pieces or explicitly decline unsupported closure.
The branch optimizer enumerates roots numerically, not in exact arithmetic.
"""

import itertools
from dataclasses import dataclass

import numpy as np
from numpy.polynomial import polynomial as P

from .dual_quadratic import BinaryPricing


def _roots(p):
    p = P.polytrim(p)
    if len(p) < 2:
        return []
    return [
        float(z.real) for z in P.polyroots(p) if abs(z.imag) < 1e-7 * (1 + abs(z.real))
    ]


def _forms(game):
    A, B, D, R, S, Q, q, c = [
        np.asarray(getattr(game, k), float)
        for k in ("A", "B1", "B2", "R", "S", "Q", "q", "c")
    ]
    n, d = B.shape
    if (
        D.shape != (n, 1)
        or Q.shape != (2, n, n)
        or game.cfg.K < 1
        or not 0 < game.cfg.tau < np.inf
    ):
        raise ValueError("Expected binary scalar-announcement game")
    for t in (R, S, Q):
        if not np.array_equal(t, t.transpose(0, 2, 1)):
            raise ValueError("Expected symmetric costs")
    T = np.zeros((n + 1, n + 2 + d))
    T[:n, :n] = A
    T[n, n] = 1.0
    T[:n, n + 1 : n + 2] = D
    T[:n, n + 2 :] = B

    def power(H):
        return np.stack([H.mean(0), (H[1] - H[0]) / 2, np.zeros_like(H[0])])

    H = np.zeros((2, n + 1, n + 1))
    H[:, :n, :n] = Q / 2
    H[:, n, :n] = H[:, :n, n] = q / 2
    H[:, n, n] = c
    stage = np.zeros((2, T.shape[1], T.shape[1]))
    stage[:, n + 1, n + 1] = -S[:, 0, 0]
    stage[:, n + 2 :, n + 2 :] = R
    if not all(np.isfinite(a).all() for a in (stage, H, T)):
        raise ValueError("Nonfinite primitives")
    return power(H), T, power(stage) * game.cfg.tau / 2, d


def _reduce(M, T, stage, d):
    H = T.T @ M @ T + stage
    if H[1:, -d:, -d:].any() or H[2, -d:].any():
        raise NotImplementedError(
            "Informed pivot or cross term exceeds polynomial representation"
        )
    np.linalg.cholesky(H[0, -d:, -d:])
    out = H[:, :-d, :-d].copy()
    for i in range(2):
        for j in range(2):
            out[i + j] -= H[i, :-d, -d:] @ np.linalg.solve(
                H[0, -d:, -d:], H[j, -d:, :-d]
            )
    return (out + out.transpose(0, 2, 1)) / 2


def _quadratic(H):
    a = H[0, -1, -1]
    if a >= 0 or H[1, -1, -1] != 0 or H[2, -1].any():
        raise NotImplementedError(
            "Scalar command reduction requires common negative pivot"
        )
    R = H[:, :-1, :-1].copy()
    for i in range(2):
        for j in range(2):
            R[i + j] -= np.outer(H[i, -1, :-1], H[j, -1, :-1]) / a
    chord = R.copy()
    chord[0] += H[2, :-1, :-1]
    chord[2] -= H[2, :-1, :-1]
    eig = np.linalg.eigvalsh(H[2, :-1, :-1])
    if eig.min() >= 0:
        return [R]
    if eig.max() <= 0:
        return [chord]
    return [R, chord]


def _at(H, x):
    s = np.r_[x, 1.0]
    return np.stack((s @ H[:, :-1, :-1] @ s, 2 * (H[:, -1, :-1] @ s), H[:, -1, -1]))


@dataclass
class ScalarStage:
    # For each cell in the mean coordinate, H is the minimum over pieces.
    cells: list
    knots: tuple

    def pure(self, x, y):
        """CPU, fixed states. Return loss with a target VJP and detached actions."""
        import torch

        if (
            x.requires_grad
            or y.device.type != "cpu"
            or x.device.type != "cpu"
            or y.size(-1) != 2
        ):
            raise ValueError("Expected fixed CPU states and binary dual targets")
        states = x.expand(*y.shape[:-1], -1).reshape(-1, x.shape[-1]).numpy()
        z = y.detach().reshape(-1, 2).numpy()
        rows = [
            _pure(self.cells, self.knots, a, b) for a, b in zip(states, z, strict=True)
        ]
        t, v, m = y.new_tensor(rows).reshape(*y.shape[:-1], 3).unbind(-1)
        p = torch.stack(((1 - m) / 2, (1 + m) / 2), -1)
        return t + ((y - y.detach()) * p).sum(-1), v.unsqueeze(-1)

    def pricing(self, x):
        if all(len(parts) == 1 for parts in self.cells):
            return BinaryPricing(
                np.array([[_at(parts[0], x) for parts in self.cells]]), means=self.knots
            )
        if len(self.cells) != 1 or len(self.cells[0]) != 2:
            raise NotImplementedError("No rectangular pricing grid")
        a, b = (_at(H, x) for H in self.cells[0])
        diff = a - b
        if np.any(diff[:, 1]) or np.any(diff[:, 0] + diff[:, 2]):
            raise NotImplementedError("No common mean factor")
        cuts = sorted(set(_roots(diff[:, 0])))
        mid = (
            [0.0]
            if not cuts
            else [
                cuts[0] - 1,
                *[(i + j) / 2 for i, j in itertools.pairwise(cuts)],
                cuts[-1] + 1,
            ]
        )
        blocks = np.array([[a if P.polyval(t, diff[:, 0]) <= 0 else b] for t in mid])
        return BinaryPricing(blocks, actions=cuts)

    def propagate(self):
        if len(self.cells) == 1 and len(self.cells[0]) == 1:
            return ScalarStage([_quadratic(self.cells[0][0])], ())
        # Extract a common state term affine in m. The remaining pricing
        # problem then has the same witnesses at every x.
        first = self.cells[0][0]
        common = first.copy()
        common[:, -2:, -2:] = 0
        if common[2].any() or common[:, -1].any():
            raise NotImplementedError("State interaction prevents chord propagation")
        for cell in self.cells:
            for h in cell:
                if (h - common)[:, :-2].any():
                    raise NotImplementedError("State-dependent breakpoints")
        oracle = self.pricing(np.zeros(first.shape[-1] - 2))
        priors = np.array([[1.0, 0.0], [0.5, 0.5], [0.0, 1.0]])
        cols = [oracle(p) for p in priors]
        parts = []
        for i in (0, 1):
            for col in cols:
                if all(
                    abs(priors[k] @ col.guarantee - cols[k].upper) <= 1.0e-10
                    for k in (i, i + 1)
                ):
                    M = common[:, :-1, :-1].copy()
                    M[0, -1, -1] = col.guarantee.mean()
                    M[1, -1, -1] = (col.guarantee[1] - col.guarantee[0]) / 2
                    parts.append([M])
                    break
            else:
                raise NotImplementedError("Unresolved chord interval")
        return ScalarStage(parts, (0.0,))


def backward(game):
    terminal, T, stage, d = _forms(game)
    value = ScalarStage([[terminal]], ())
    out = []
    for k in reversed(range(game.cfg.K)):
        row = ScalarStage(
            [[_reduce(M, T, stage, d) for M in cell] for cell in value.cells],
            value.knots,
        )
        out.append(row)
        if k:
            value = row.propagate()
    return tuple(reversed(out))


def _pure(cells, knots, x, y, polished=None):
    """Enumerate the upper envelope of endpoint and interior maximum tests."""
    roots = [0.0]
    pieces = []
    tests = []
    limits = (-1.0, *knots, 1.0)
    for cell, l, r in zip(cells, limits[:-1], limits[1:], strict=True):
        for H in cell:
            f = -_at(H, x)
            f[0, :2] += [y.mean(), (y[1] - y[0]) / 2]
            a, b, c = f.T
            tests.append((f, l, r))
            for m in (l, r):
                pieces.append((a + b * m + c * m * m, np.ones(1)))
            if c.any():
                roots.extend(_roots(c))
                for endpoint in (l, r):
                    roots.extend(_roots(b + 2 * c * endpoint))
                pieces.append((P.polysub(4 * P.polymul(c, a), P.polymul(b, b)), 4 * c))
    # A negative-curvature endpoint in H ensures coercivity of the loss.
    if not any(
        D.size == 1 and D[0] == 1 and len(N) == 3 and N[2] > 0 for N, D in pieces
    ):
        raise NotImplementedError("Coercivity unverified")
    for j, (N, D) in enumerate(pieces):
        roots.extend(
            _roots(P.polysub(P.polymul(P.polyder(N), D), P.polymul(N, P.polyder(D))))
        )
        for A, B in pieces[:j]:
            roots.extend(_roots(P.polysub(P.polymul(A, D), P.polymul(N, B))))
    if polished is not None:
        roots.append(polished)
    v = np.unique(roots)
    vals = []
    means = []
    grads = []
    for f, l, r in tests:
        a, b, c = P.polyval(v, f)
        vertex = -b / (2 * np.where(c < 0, c, 1.0))
        for m in (
            np.full_like(v, l),
            np.full_like(v, r),
            np.where(c < 0, vertex.clip(l, r), l),
        ):
            vals.append(a + m * (b + m * c))
            means.append(m)
            grads.append(P.polyval(m, f[1]) + 2 * v * P.polyval(m, f[2]))
    loss = np.max(vals, axis=0)
    j = int(loss.argmin())
    if polished is not None:
        idx = np.searchsorted(v, polished)
        if loss[idx] <= loss[j] + 2e-14 * (1 + abs(loss[j])):
            j = idx
    active = np.abs(np.stack(vals)[:, j] - loss[j]) < 1e-8
    g = np.stack(grads)[active, j]
    q = np.stack(means)[active, j]
    i, h = g.argmin(), g.argmax()
    if polished is None and (g[i] > 1.0e-9 or g[h] < -1.0e-9):
        # Near a vanishing denominator, polynomial root subtraction loses
        # precision. Refine the two stationary equations before eliminating m.
        idx = int(np.argmax(np.stack(vals)[:, j]))
        f, l, r = tests[idx // 3]
        t = means[idx][j]
        if l < t < r:
            from scipy.optimize import root

            def equations(pair):
                a, b = pair
                return [
                    P.polyval(b, f[1]) + 2 * a * P.polyval(b, f[2]),
                    P.polyval(a, f[:, 1]) + 2 * b * P.polyval(a, f[:, 2]),
                ]

            a, b = root(equations, [v[j], t], tol=1.0e-12).x
            if l < b < r and np.isfinite(a):
                return _pure(cells, knots, x, y, polished=a)
    if g[i] > 1e-6 or g[h] < -1e-6 or not np.isfinite(loss[j]):
        raise ArithmeticError(
            f"Unresolved scalar epigraph stationarity {v[j]}, {g[i]}, {g[h]}, {y}"
        )
    # Only use the selected envelope derivative on regular branches.
    if g[i] >= 0:
        m = q[i]
    elif g[h] <= 0:
        m = q[h]
    else:
        m = (g[h] * q[i] - g[i] * q[h]) / (g[h] - g[i])
    if not np.isfinite(m) or abs(m) > 1 + 1e-12:
        raise ArithmeticError("Invalid scalar envelope multiplier")
    return loss[j], v[j], m
