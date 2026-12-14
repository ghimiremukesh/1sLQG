"""Local stationary candidates for the full 30-move flight game.

Solutions of the free-flight equations require replay in the native simulator.
"""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.sparse import csr_matrix, vstack

from .flight_compiled import batch
from .flight_history import Rollout
from .flight_switch import Switches
from .flight_transition import transition


@lru_cache(maxsize=1)
def _linearization():
    import casadi as ca

    x = ca.SX.sym("state", 12)
    a = ca.SX.sym("command", 3)
    y = transition()(x, a)
    return ca.Function("linearization", [x, a], [y, ca.jacobian(y, ca.vertcat(x, a))])


@lru_cache(maxsize=100)
def _batch(n):
    return _linearization().map(n)


@dataclass
class Candidate:
    rollout: Rollout
    stationarity: float
    iterations: int
    switch_mu: np.ndarray
    switch_slope: np.ndarray


class Pattern:
    def __init__(self, tree, observed, *, guards=(), compiled=False, tangents=None):
        self.tangents = tangents
        self.batch = batch if compiled else _batch
        if tree.simultaneous:
            raise ValueError("Expected an ordered primal tree")
        self.tree = tree
        self.x0 = observed.states[-1].copy()
        self.live = np.flatnonzero(observed.live)
        self.end = np.flatnonzero(observed.terminal)
        self.levels = observed.levels
        if len(self.live) != len(tree.edges) or not np.all(
            tree.depth[self.end] == tree.task.steps
        ):
            raise ValueError("Expected all thirty moves")
        m = observed.reach[self.end]
        w = m.sum(1)
        self.w = np.repeat(w, 6)
        p = m / w[:, None]
        task = tree.task
        pos = [0, 1, 2, 6, 7, 8]
        sign = np.array([1, 1, 1, -1, -1, -1])
        self.Q = (
            np.einsum("nt,tij->nij", p, task.Q[:, pos][:, :, pos]) * sign[None, :, None]
        )
        self.q = (p @ task.q[:, pos]) * sign
        self.effort = task.dt * np.r_[np.diag(task.R[0]), np.diag(task.S[0])]
        self.D = (observed.reach[self.live].sum(1)[:, None] * self.effort).ravel()
        self.warm = np.c_[observed.u, observed.v].copy()
        self.reach = observed.reach
        self.leaf_ends = observed.end

        self.compact = np.full(len(tree.edges), -1, dtype=int)
        self.compact[self.live] = np.arange(len(self.live))
        self.ancestry = []
        path = self.end.copy()
        while (path >= 0).any():
            keep = np.flatnonzero(path >= 0)
            self.ancestry.append((keep, path[keep]))
            path[keep] = tree.parent[path[keep]]

        self.switches = Switches(self, guards)
        self.weight = np.r_[self.w, self.switches.reach]
        self.guarded = (
            tangents.prepare(self.switches) if hasattr(tangents, "prepare") else None
        )

    def project(self, a):
        """Compute terminal positions and their sparse command Jacobian."""
        N = len(self.tree.edges)
        x = np.full((N + 1, 2, 12), np.nan)
        x[-1] = self.x0.reshape(2, 12)
        jac = np.full((N, 2, 12, 15), np.nan)
        for idx in self.levels:
            z = x[self.tree.parent[idx]].reshape(-1, 12)
            commands = a[idx].reshape(-1, 3).T
            if self.tangents is None:
                y, G = self.batch(len(z))(z.T, commands)
                jac[idx] = np.asarray(G).T.reshape(-1, 2, 15, 12).swapaxes(2, 3)
            else:
                y, _ = batch(len(z), monitor=True)(z.T, commands)
            x[idx] = np.asarray(y).T.reshape(-1, 2, 12)
            if self.guarded is None:
                self.switches.apply(idx, x, a, jac)
            else:
                self.guarded.apply(idx, x, a)
        if self.guarded is not None:
            self.guarded.finish(jac)
        if self.tangents is not None:
            # Root one-sided and pinned switch derivatives are supplied by
            # Switches.apply. Never replace them with interior derivatives.
            ordinary = np.ones((N, 2), dtype=bool)
            if self.tree.at_reset:
                ordinary[self.levels[0]] = False
            for e, v in self.switches.groups:
                ordinary[e, v] = False
            if ordinary.any():
                inputs = np.c_[
                    x[self.tree.parent][ordinary], a.reshape(N, 2, 3)[ordinary]
                ]
                out = (
                    self.tangents.numpy(inputs)
                    if self.guarded is not None
                    else self.tangents(inputs)
                )
                if (
                    out.shape != (len(inputs), 16, 12)
                    or not np.isfinite(out).all()
                    or np.max(abs(out[:, 0] - x[:-1][ordinary])) > 1.0e-10
                ):
                    raise ArithmeticError("Unverified batched flight transition")
                jac[ordinary] = out[:, 1:].swapaxes(1, 2)
            if not np.isfinite(jac).all():
                raise ArithmeticError("Missing flight derivatives")
        C = np.broadcast_to(np.eye(12)[:3], (len(self.end), 2, 3, 12)).copy()
        rows, cols, entries = [], [], []
        for ids, idx in self.ancestry:
            G = C[ids] @ jac[idx]
            C[ids] = G[..., :12]
            cols.append(self.compact[idx])
            rows.append(ids)
            entries.append(G[..., 12:])
        lr = np.concatenate(rows)
        ec = np.concatenate(cols)
        block = np.concatenate(entries)
        j = np.arange(2)[None, :, None, None] * 3
        i = lr[:, None, None, None] * 6 + j + np.arange(3)[None, None, :, None]
        k = ec[:, None, None, None] * 6 + j + np.arange(3)[None, None, None, :]
        i, k = np.broadcast_arrays(i, k)
        L = csr_matrix(
            (block.ravel(), (i.ravel(), k.ravel())), shape=(len(self.w), len(self.D))
        )
        H = self.switches.matrix(jac)
        return np.r_[x[self.end, :, :3].ravel(), self.switches.values], vstack(
            (L, H), format="csr"
        )

    def signed(self, y):
        return (np.einsum("ijk,ik->ij", self.Q, y.reshape(-1, 6)) + self.q).ravel()

    def direction(self, y, L, a, z, tol=1.0e-11, proximal=0.0, *, released=()):
        offset = y - L @ a
        n = len(self.w)
        K = L.T.multiply(self.weight).tocsr().multiply((1 / self.D)[:, None]).tocsr()

        if z is None:
            z = np.r_[self.signed(y[:n]), np.zeros(len(y) - n)]
            free = abs(a) < 1.0 - 1.0e-5
            mask = np.r_[np.zeros(n, dtype=bool), np.ones(len(y) - n, dtype=bool)]
            if mask.any():
                z[mask] += np.linalg.lstsq(
                    K[free][:, mask].toarray(), -(a + K @ z)[free], rcond=None
                )[0]

        def residual(z):
            raw = (proximal * a - K @ z) / (1.0 + proximal)
            command = np.clip(raw, -1, 1)
            if released:
                command[list(released)] = raw[list(released)]
            Y = offset + L @ command
            r = z[:n] - self.signed(Y[:n])
            r = np.r_[r, -Y[n:]]
            return r, raw, command, Y

        for _ in range(75):
            r, raw, u, _ = residual(z)
            if np.max(np.abs(r)) <= tol:
                return u, z
            mask = np.abs(raw) < 1
            if released:
                mask[list(released)] = True
            M = (L.multiply(mask[None, :]) @ K).toarray()
            M /= 1.0 + proximal
            J = M.copy()
            J[:n] = (self.Q @ M[:n].reshape(-1, 6, len(z))).reshape(n, len(z))
            J[np.arange(n), np.arange(n)] += 1.0
            try:
                dz = np.linalg.solve(J, -r)
            except np.linalg.LinAlgError as exc:
                raise ArithmeticError("Singular local guard system") from exc
            for j in range(28):
                trial = z + (0.5**j) * dz
                if np.linalg.norm(residual(trial)[0]) < np.linalg.norm(r):
                    z = trial
                    break
            else:
                raise ArithmeticError("Projected terminal solve stalled")
        raise ArithmeticError("Projected terminal solve exceeded budget")

    def solve(
        self,
        mass,
        *,
        tol=1e-7,
        budget=60,
        damping=1.0,
        proximal=0.0,
        initialize=False,
        interior_pins=False,
    ):
        if not 0 < damping <= 1 or tol <= 0 or not 0 <= proximal < np.inf or budget < 1:
            raise ValueError("Invalid local solve settings")
        # A candidate pinned acceleration can determine an interior command.
        # Allow its Newton iterate to cross the box, then require strict
        # interiority and recheck the original projected stationarity.
        released = (
            tuple(
                sorted(
                    {6 * e + 3 * v + axis for e, v, _, axis, _ in self.switches.spec}
                )
            )
            if interior_pins
            else ()
        )
        z = None if initialize else np.zeros_like(self.weight)
        a = self.warm.copy()
        for k in range(budget):
            y, L = self.project(a)
            raw = a[self.live].ravel()
            u, z = self.direction(y, L, raw, z, proximal=proximal, released=released)
            a[self.live] = (raw + damping * (u - raw)).reshape(-1, 6)
            if (1.0 + proximal) * np.max(abs(raw - u)) <= tol:
                # Return the projected command, not a convex combination
                # that approaches the active bound only asymptotically.
                if damping < 1:
                    a[self.live] = u.reshape(-1, 6)
                break
        else:
            raise ArithmeticError("No convergence in local flight solve")
        if released and np.any(abs(a.ravel()[list(released)]) >= 1.0):
            raise ArithmeticError("Pinned command outside the strict interior")
        r = self.tree.play(self.x0, mass, a[:, :3], a[:, 3:])
        if not np.array_equal(r.end, self.leaf_ends) or not np.array_equal(
            r.reach, self.reach
        ):
            raise ArithmeticError("Pattern or mass changed")
        actual = r.states[self.end][:, [0, 1, 2, 12, 13, 14]].ravel()
        y, L = self.project(a)
        n = len(self.w)
        theta = z[n:]
        z = z[:n]
        if np.max(abs(y[n:]), initial=0) > tol or np.max(abs(y[:n] - actual)) > tol:
            raise ArithmeticError("Inconsistent controller switches")
        z = self.signed(actual)
        G, slope = self.switches.adjoint(z, theta)
        u = a[self.live].ravel()
        if np.any(theta > tol) or np.any(theta < slope - tol):
            raise ArithmeticError("Switch multiplier outside one-sided derivatives")
        np.testing.assert_allclose(
            G, L.T @ (self.weight * np.r_[z, theta]), atol=1.0e-10, rtol=1.0e-10
        )
        G = u + G / self.D
        err = np.max(abs(np.clip(u - G, -1, 1) - u))
        if not np.isfinite(err) or err > 50 * tol:
            raise ArithmeticError(f"Invalid final residuals {err}")
        return Candidate(r, err, k + 1, theta, slope)


def _seed_player(p, a, player, maxiter):
    """Condition on the opponent's trial commands to locate active switches."""
    from scipy.optimize import minimize

    n = len(p.live)
    ix = np.arange(6 * n).reshape(n, 6)[:, 3 * player : 3 * (player + 1)].ravel()
    sign = 1 - 2 * player
    b = a[p.live].ravel()
    stage = p.D[ix]
    scale = 1 / np.sqrt(stage)
    pos_sign = np.tile([1, 1, 1, -1, -1, -1], len(p.end))
    last = cache = None

    def calc(v):
        nonlocal last, cache
        if np.array_equal(last, v):
            return cache
        b[ix] = v * scale
        a[p.live] = b.reshape(-1, 6)
        y, L = p.project(a)
        g = p.signed(y)
        # Only terms varying with the current player's controls are needed.
        val = (
            stage @ (b[ix] ** 2) + sign * (p.w * pos_sign * y) @ (g + p.q.ravel())
        ) / 2
        grad = (stage * b[ix] + (L.T @ (p.w * g))[ix]) * scale
        last = v.copy()
        cache = (val, grad)
        return cache

    res = minimize(
        lambda v: calc(v)[:2],
        b[ix] / scale,
        method="SLSQP",
        jac=True,
        bounds=list(zip(-1 / scale, 1 / scale, strict=True)),
        options={"ftol": 1e-11, "maxiter": maxiter},
    )
    calc(res.x)
    if not np.isfinite(a).all():
        raise ArithmeticError("Nonfinite initialization")
    np.clip(a, -1.0, 1.0, out=a)
    return bool(res.success), int(res.nfev)


def initialize_pattern(tree, observed, mass, *, sweeps, switch_tol=1.0e-5, maxiter=100):
    """Find an initial active set. Only a later solve can establish stationarity."""
    from .flight_switch import detect

    if sweeps < 1 or maxiter < 1 or not 0 < switch_tol < 1:
        raise ValueError("Invalid initialization settings")
    p = Pattern(tree, observed)
    a = p.warm.copy()
    report = []
    for _ in range(sweeps):
        for i in range(2):
            report.append(_seed_player(p, a, i, maxiter))
    r = tree.play(p.x0, mass, a[:, :3], a[:, 3:])
    if not np.array_equal(r.end, p.leaf_ends) or not np.array_equal(r.reach, p.reach):
        raise ArithmeticError("Initialization changed the complete tree")
    return Pattern(tree, r, guards=detect(tree, r, tol=switch_tol)), report
