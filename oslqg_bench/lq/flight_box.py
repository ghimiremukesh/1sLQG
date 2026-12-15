"""Ordered linear flight game on a fixed law, with physical command boxes.

Eliminate commands in terms of the two signed terminal gradients per axis.
The derivative of the value with respect to joint leaf masses is the array
of path costs at the saddle. See docs/flight-history.md for the derivation.
"""

from dataclasses import dataclass

import numpy as np

from .navigation_box import Prefixes

POS = np.array([0, 1, 2, 6, 7, 8])


@dataclass
class LinearFlight:
    value: float
    path_cost: np.ndarray
    u: np.ndarray
    v: np.ndarray
    residual: float
    iterations: int
    opening_gain: np.ndarray | None = None


class FlightBox:
    def __init__(self, tree):
        if tree.simultaneous:
            raise ValueError("Expected ordered, fixed-law flight")
        self.tree = tree
        task = tree.task
        self.prefix = p = Prefixes(np.asarray(tree.paths), False)
        if not np.array_equal(p.index, tree.trace):
            raise ValueError("Inconsistent command indices")
        self.project = np.linalg.matrix_power(task.A, tree.remaining)[POS]
        self.h = task.dt * (1 - 0.65 ** np.arange(tree.remaining, 0, -1))
        self.effort = task.dt * np.array([task.R[0, 0, 0], task.S[0, 0, 0]])
        self.edge_h = self.h[tree.depth - len(tree.prefix) - 1]

    def axis(self, w, y, T, b, limit, tol, maxiter, *, sensitivity=False):
        p = self.prefix
        reach = p.sum(w)
        n = len(w)
        inv = np.linalg.inv(T)
        z = np.zeros((n, 2))
        gain = self.edge_h[:, None] / self.effort

        def evaluate(z):
            avg = (
                np.column_stack([p.sum(w * z[:, j]) for j in range(2)]) / reach[:, None]
            )
            raw = -gain * avg
            a = np.clip(raw, -limit, limit)
            end = y + np.einsum("lki,k->li", a[p.index], self.h)
            r = np.einsum("lij,lj->li", inv, z - b) - end
            return r, raw, a, end

        def jacobian(raw):
            J = np.zeros((n, 2, n, 2))
            idx = np.arange(n)
            J[idx, :, idx, :] = inv
            for j in range(2):
                factor = self.h**2 / self.effort[j]
                free = (abs(raw[:, j]) < limit)[p.index]
                # w[k]/reach[e] is bounded by one along path k.
                increments = free * factor * (w[:, None] / reach[p.index])
                sums = np.pad(increments.cumsum(1), ((0, 0), (1, 0)))
                J[:, j, :, j] += sums[p.rows, p.common].T
            return J.reshape(2 * n, 2 * n)

        for it in range(maxiter + 1):
            r, raw, a, end = evaluate(z)
            err = abs(r).max()
            if not np.isfinite(err):
                raise ArithmeticError("Nonfinite flight residual")
            if err <= tol:
                if not sensitivity:
                    return a, end, err, it
                if np.min(abs(abs(raw) - limit)) <= 1.0e-8:
                    raise ArithmeticError("Ambiguous linear command bound")
                dz = np.linalg.solve(jacobian(raw), np.tile(np.eye(2), (n, 1))).reshape(
                    n, 2, 2
                )
                roots = self.tree.levels[0]
                da = -gain[roots, 0, None] * np.column_stack(
                    [p.sum(w * dz[:, 0, j])[roots] / reach[roots] for j in range(2)]
                )
                da[abs(raw[roots, 0]) >= limit] = 0.0
                return a, end, err, it, da
            if it == maxiter:
                break
            # Leaf columns carry their original weights. Multiplying first by
            # the inverse reach and only then by w can overflow for rare leaves.
            dz = np.linalg.solve(jacobian(raw), -r.ravel()).reshape(n, 2)
            for k in range(32):
                candidate = z + (0.5**k) * dz
                if abs(evaluate(candidate)[0]).max() < err:
                    z = candidate
                    break
            else:
                raise ArithmeticError("Linear flight residual did not decrease")
        raise ArithmeticError("Linear flight iteration budget exhausted")

    def solve(self, x, mass, *, limit=1.0, tol=1e-11, maxiter=80, sensitivity=False):
        t = self.tree
        task = t.task
        x = np.asarray(x, float)
        m = np.asarray(mass, float)
        if (
            x.shape != (12,)
            or not np.isfinite(x).all()
            or m.shape != (len(t.paths), 2)
            or not np.isfinite(m).all()
            or (m < 0).any()
            or (m.sum(1) <= 0).any()
            or abs(m.sum() - 1) > 1e-12
            or not limit > 0
            or not 0 < tol < 1
            or maxiter < 0
        ):
            raise ValueError("Invalid flight problem")
        w = m.sum(1)
        p = m / w[:, None]
        start = (self.project @ x).reshape(2, 3)
        a = np.empty((len(t.edges), 2, 3))
        end = np.zeros((len(m), 12))
        sign = np.array([1.0, -1.0])
        residual = iterations = 0
        opening = np.empty((len(t.levels[0]), 3, 12)) if sensitivity else None
        for j in range(3):
            ids = np.array([j, j + 6])
            T = sign[None, :, None] * np.einsum(
                "lt,tij->lij", p, task.Q[:, ids][:, :, ids]
            )
            b = sign * (p @ task.q[:, ids])
            result = self.axis(
                w, start[:, j], T, b, limit, tol, maxiter, sensitivity=sensitivity
            )
            cmd, y, err, it = result[:4]
            if sensitivity:
                opening[:, j] = result[4] @ self.project[[j, j + 3]]
            a[:, :, j] = cmd
            end[:, ids] = y
            residual = max(residual, err)
            iterations = max(iterations, it)
        stage = 0.5 * (a**2).sum(2) @ (sign * self.effort)
        costs = (
            stage[t.trace].sum(1)[:, None]
            + 0.5 * np.einsum("li,tij,lj->lt", end, task.Q, end)
            + end @ task.q.T
            + task.c
        )
        if not np.isfinite(costs).all():
            raise ArithmeticError("Nonfinite path costs")
        return LinearFlight(
            float((costs * m).sum()),
            costs,
            a[:, 0],
            a[:, 1],
            float(residual),
            iterations,
            opening,
        )


class BoxFeedback:
    """Supply only P1's sibling controls to the simultaneous evaluator."""

    def __init__(self, tree, mass):
        if tree.simultaneous or not tree.at_reset:
            raise ValueError("Expected the original ordered tree")
        self.tree = tree
        self.mass = np.array(mass, float, copy=True)
        if (
            self.mass.shape != (len(tree.paths), 2)
            or not np.isfinite(self.mass).all()
            or (self.mass < 0).any()
            or (self.mass.sum(1) <= 0).any()
            or abs(self.mass.sum() - 1) > 1e-12
        ):
            raise ValueError("Invalid joint masses")

    def __call__(self, public, history, past):
        return self._decide(public, history, past, False)

    def linearize(self, public, history, past):
        return self._decide(public, history, past, True)

    def _decide(self, public, history, past, sensitivity):
        if len(history) != len(past):
            raise ValueError("Expected completed command pairs")
        sub, leaves, _ = self.tree.continuation(history)
        m = self.mass[leaves]
        r = FlightBox(sub).solve(public, m / m.sum(), sensitivity=sensitivity)
        u = r.u[sub.levels[0]]
        if not sensitivity:
            return u
        from .flight_history import PUBLIC

        gain = np.zeros((*u.shape, 24))
        gain[:, :, PUBLIC] = r.opening_gain
        return u, gain
