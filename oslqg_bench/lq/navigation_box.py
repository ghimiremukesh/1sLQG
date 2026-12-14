"""Projected navigation tracking with an explicit primal-dual residual.

Each tracker minimizes its positive tracking and effort cost. The game
cost is the first optimum minus the second optimum. Only evaluation of
a simultaneous opponent uses the shorter completed-action prefix.
"""

from dataclasses import dataclass

import numpy as np

from ..tasks import make_task


@dataclass
class Tracking:
    value: float
    lower: float
    gap: float
    prices: np.ndarray
    controls: np.ndarray
    residual: float
    steps: int


class Prefixes:
    """Group each path's commands by the available public information."""

    def __init__(self, paths, shared):
        n, k = paths.shape
        keys = np.zeros(n, dtype=np.int64)
        groups = []
        count = 0
        for level in range(k):
            after = 2 * keys + paths[:, level]
            _, idx = np.unique(keys if shared else after, return_inverse=True)
            groups.append(count + idx)
            count += idx.max() + 1
            keys = after
        self.index = np.stack(groups, 1)
        self.count = count
        self.common = np.sum(self.index[:, None, :] == self.index[None, :, :], axis=2)
        self.rows = np.arange(n)[:, None]

    def sum(self, val):
        return np.bincount(
            self.index.ravel(),
            weights=np.broadcast_to(val[:, None], self.index.shape).ravel(),
            minlength=self.count,
        )


class Tracker:
    def __init__(self, prefix, weights, h, rho, limit):
        self.p = prefix
        self.w = weights
        self.sqrt = np.sqrt(weights)
        self.mass = prefix.sum(weights)
        self.reach = self.mass[prefix.index]
        self.h = h
        self.rho = rho
        self.limit = limit

    def residual(self, z, b):
        conditional = self.p.sum(self.w * z) / self.mass
        raw = conditional[self.p.index] * self.h / self.rho
        a = -np.clip(raw, -self.limit, self.limit)
        r = b + a @ self.h
        phi = self.w @ (
            0.5 * z * z - b * z + self.rho * (-raw * a - 0.5 * a * a).sum(1)
        )
        return z - r, a, raw, phi

    def solve(self, b, tol, maxiter):
        z = np.zeros_like(b)
        for it in range(maxiter + 1):
            g, a, raw, phi = self.residual(z, b)
            norm = abs(g).max()
            if not np.isfinite(norm):
                raise ArithmeticError("Nonfinite tracker")
            if norm <= tol:
                gap = self.w @ g**2
                return a, norm, gap, -2 * phi, it
            if it == maxiter:
                break
            increments = (abs(raw) < self.limit) * (self.h**2 / self.rho) / self.reach
            sums = np.pad(increments.cumsum(1), ((0, 0), (1, 0)))
            gram = sums[self.p.rows, self.p.common]
            H = np.eye(len(z)) + self.sqrt[:, None] * gram * self.sqrt
            dz = np.linalg.solve(H, -self.sqrt * g) / self.sqrt
            slope = self.w @ (g * dz)
            alpha = 1.0
            for _ in range(40):
                trial = z + alpha * dz
                new, _, _, energy = self.residual(trial, b)
                # At roundoff accept a step only if the physical residual falls.
                if energy < phi + 1.0e-4 * alpha * slope or (
                    energy <= phi + 1.0e-14 * (1 + abs(phi))
                    and abs(new).max() < 0.5 * norm
                ):
                    z = trial
                    break
                alpha *= 0.5
            else:
                raise ArithmeticError("Tracking line search failed")
        raise ArithmeticError("Tracking iteration limit")


class NavigationBox:
    def __init__(self, paths):
        self.task = t = make_task("navigation")
        self.paths = np.asarray(paths)
        if (
            self.paths.ndim != 2
            or self.paths.shape[1] != t.steps
            or not len(self.paths)
            or not np.isin(self.paths, [0, 1]).all()
            or len(np.unique(self.paths, axis=0)) != len(self.paths)
        ):
            raise ValueError("Supply distinct full-length binary paths")
        self.paths = self.paths.astype(np.int64)
        self.edge = Prefixes(self.paths, False)
        self.parent = Prefixes(self.paths, True)
        self.project = np.linalg.matrix_power(t.A, t.steps)[[0, 1, 4, 5]]
        self.h = 0.2 * (1 - 0.75 ** np.arange(t.steps - 1, -1, -1))
        self.rho = t.dt * np.array([t.R[0, 0, 0], t.S[0, 0, 0]]) / 2
        for k in range(t.steps):
            F = np.linalg.matrix_power(t.A, t.steps - 1 - k) @ np.c_[t.B1, t.B2]
            np.testing.assert_allclose(
                F[[0, 1, 4, 5]], self.h[k] * np.eye(4), rtol=0, atol=1e-14
            )

    def tracking(
        self, x, mass, player, *, simultaneous=False, limit=1.0, tol=1.0e-11, maxiter=80
    ):
        x = np.asarray(x, dtype=float)
        m = np.asarray(mass, dtype=float)
        if (
            x.shape != (8,)
            or not np.isfinite(x).all()
            or m.shape != (len(self.paths), 2)
            or (m < 0).any()
            or (m.sum(1) <= 0).any()
            or not np.isclose(m.sum(), 1.0, atol=1.0e-12, rtol=0)
            or player not in (1, 2)
            or (simultaneous and player != 2)
            or not limit > 0
            or not 0 < tol < 1
        ):
            raise ValueError("Invalid state, law or information pattern")
        p = self.parent if simultaneous else self.edge
        y = (self.project @ x).reshape(2, 2)[player - 1]
        w = m.sum(1)
        target = m @ self.task.targets / w[:, None]
        rho = self.rho[player - 1]
        solver = Tracker(p, w, self.h, rho, limit)
        controls = []
        residual = steps = gap = lower = 0
        for j in range(2):
            a, r, g, d, it = solver.solve(y[j] - target[:, j], tol, maxiter)
            controls.append(a)
            residual = max(residual, r)
            steps = max(steps, it)
            gap += g
            lower += d
        controls = np.stack(controls, 2)
        terminal = y + np.einsum("lkd,k->ld", controls, self.h)
        prices = ((terminal[:, None, :] - self.task.targets) ** 2).sum(-1) + rho * (
            controls**2
        ).sum((1, 2))[:, None]
        variance = ((target[:, None, :] - self.task.targets) ** 2).sum(-1)
        lower += np.sum(variance * m)
        value = np.sum(prices * m)
        if not np.isclose(value - lower, gap, atol=1.0e-12, rtol=0):
            raise ArithmeticError("Inconsistent dual bound")
        return Tracking(value, lower, gap, prices, controls, residual, steps)


@dataclass
class Evaluation:
    cost: float
    lower_track_cost: float
    response_gap: float
    u: np.ndarray
    v: np.ndarray
    shifts: float
    clipping: float
    active: float


def evaluate(t, x, mass, *, bounded, delta=1.0e-3):
    """Freeze P1 signals and track from realized projected positions.

    A shift at an earlier level changes that subtree's initial position.
    Zeroing the elapsed gains lets one solve all disjoint suffixes together.
    The simultaneous maximizing response is computed independently.
    """
    if not 0 < delta <= 1 / 3:
        raise ValueError("Invalid action separation")
    m = np.asarray(mass, dtype=float)
    reply = t.tracking(x, m, 2, simultaneous=True)
    w = m.sum(1)
    target = m @ t.task.targets / w[:, None]
    y = np.broadcast_to((t.project @ x)[:2], target.shape).copy()
    u = np.zeros_like(reply.controls)
    limit = 1.0 if bounded else np.inf
    shifts = clipping = active = 0.0
    for k, h in enumerate(t.h):
        factors = t.h.copy()
        factors[:k] = 0.0
        solver = Tracker(t.edge, w, factors, t.rho[0], limit)
        for j in range(2):
            a, *_ = solver.solve(y[:, j] - target[:, j], 1.0e-11, 80)
            u[:, k, j] = a[:, k]
        raw = u[:, k]
        clipping += w @ (abs(raw) > 1).any(1)
        active += w @ (abs(raw) >= 1 - 1.0e-10).any(1)
        np.clip(raw, -1.0, 1.0, out=raw)
        # The array of actions is indexed by leaves. Set all descendants
        # of a shifted child to the same encoded command.
        _, group = np.unique(t.parent.index[:, k], return_inverse=True)
        sibling = np.full(group.max() + 1, -1)
        zero = t.paths[:, k] == 0
        sibling[group[zero]] = np.flatnonzero(zero)
        ref = sibling[group]
        shift = (~zero) & (ref >= 0) & (np.linalg.norm(raw - raw[ref], axis=1) <= delta)
        raw[shift, 0] += np.where(
            raw[shift, 0] + 3 * delta <= 1.0, 3 * delta, -3 * delta
        )
        shifts += w @ shift
        if (
            abs(raw).max() > 1.0
            or (np.linalg.norm(raw[shift] - raw[ref[shift]], axis=1) <= delta).any()
        ):
            raise ArithmeticError("Invalid encoder")
        y += h * raw
    prices = ((y[:, None, :] - t.task.targets) ** 2).sum(-1) + t.rho[0] * (u**2).sum(
        (1, 2)
    )[:, None]
    p1 = float((m * prices).sum())
    return Evaluation(
        p1 - reply.value,
        reply.lower,
        reply.gap,
        u,
        reply.controls,
        shifts,
        clipping,
        active,
    )
