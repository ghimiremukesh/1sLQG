"""Fixed 30-move flight histories with free-flight derivatives.

Controls supplied here describe an execution. Caller is responsible for
implementing P1 feedback and making completed labels observable in any
simultaneous policy evaluation. Replay in the native simulator before using
a result. Contact impulses are outside the free-flight derivative model.
"""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from .flight_transition import transition

PUBLIC = np.r_[0:6, 12:18]


@lru_cache(maxsize=2)
def _single(reverse):
    import casadi as ca

    f = transition()
    if reverse:
        x = ca.SX.sym("x", 12)
        u = ca.SX.sym("u", 3)
        lam = ca.SX.sym("lam", 12)
        g = ca.gradient(ca.dot(f(x, u), lam), ca.vertcat(x, u))
        f = ca.Function("vjp", [x, u, lam], [g])
    return f


@lru_cache(maxsize=128)
def _plant(n, reverse):
    return _single(reverse).map(n)


def lifted(public):
    """Attitude is identity and angular velocity zero at the public reset."""
    x = np.asarray(public, dtype=float)
    if x.shape != (12,) or not np.isfinite(x).all():
        raise ValueError("Invalid public reset")
    z = np.zeros(24)
    z[PUBLIC] = x
    return z


def _rows(x):
    return x.reshape(-1, x.shape[-1] // 2).T


@dataclass
class Rollout:
    states: np.ndarray
    live: np.ndarray
    terminal: np.ndarray
    end: np.ndarray
    cost: float
    path_cost: np.ndarray
    reach: np.ndarray
    u: np.ndarray
    v: np.ndarray
    levels: tuple


@dataclass
class Pullback:
    start: np.ndarray
    u: np.ndarray
    v: np.ndarray


class FlightHistory:
    """Edges indexed from zero, with an extra slot for the root state at -1."""

    def __init__(self, task, paths, *, simultaneous=False):
        if (
            task.name not in ("flight-bullet", "flight-landing")
            or task.steps != 30
            or task.dt != 0.1
        ):
            raise ValueError("Expected the native flight task")
        a = np.asarray(paths)
        if (
            a.ndim != 2
            or a.shape[1] != task.steps
            or not len(a)
            or not np.isin(a, [0, 1]).all()
            or len(np.unique(a, axis=0)) != len(a)
        ):
            raise ValueError("Supply distinct complete paths")
        self._index(task, tuple(tuple(row) for row in a.astype(int)), simultaneous, ())

    def _index(self, task, paths, simultaneous, prefix):
        self.prefix = prefix
        self.at_reset = not prefix
        self.paths = paths
        self.remaining = task.steps - len(prefix)
        levels = range(1, self.remaining + 1)
        self.task = task
        self.simultaneous = simultaneous
        self.edges = tuple(
            sorted(
                {h[:k] for h in self.paths for k in levels},
                key=lambda h: (len(h), h),
            )
        )
        self.index = {h: i for i, h in enumerate(self.edges)}
        N = len(self.edges)
        self.parent = np.array([self.index.get(h[:-1], -1) for h in self.edges])
        self.response = (
            tuple([()] + [h for h in self.edges if len(h) < self.remaining])
            if simultaneous
            else self.edges
        )
        self.vid = self.parent + 1 if simultaneous else np.arange(N)
        self.depth = np.array([len(h) + len(prefix) for h in self.edges])
        self.levels = tuple(
            np.flatnonzero(self.depth == k + len(prefix)) for k in levels
        )
        self.trace = np.array([[self.index[h[:k]] for k in levels] for h in self.paths])
        self.ushape = (N, 3)
        self.vshape = (len(self.response), 3)

    def continuation(self, history):
        """Condition an ordered tree on completed labels. The terminal time stays fixed."""
        h = tuple(history)
        if self.simultaneous or not self.at_reset:
            raise ValueError("Condition the original ordered tree")
        if h and (h not in self.index or len(h) >= self.task.steps):
            raise ValueError("Expected a reached nonterminal prefix")
        if not h:
            return self, np.arange(len(self.paths)), np.arange(len(self.edges))
        leaves = np.array(
            [j for j, path in enumerate(self.paths) if path[: len(h)] == h]
        )
        sub = FlightHistory.__new__(FlightHistory)
        sub._index(self.task, tuple(self.paths[j][len(h) :] for j in leaves), False, h)
        edges = np.array([self.index[h + b] for b in sub.edges])
        return sub, leaves, edges

    def play(self, x0, mass, u, v):
        m = np.asarray(mass, float)
        x0 = np.asarray(x0, float)
        u = np.asarray(u, float).copy()
        v = np.asarray(v, float).copy()
        if (
            x0.shape != (24,)
            or m.shape != (len(self.paths), 2)
            or u.shape != self.ushape
            or v.shape != self.vshape
            or not all(np.isfinite(t).all() for t in (x0, m, u, v))
            or abs(m.sum() - 1) > 1.0e-12
            or (m < 0).any()
            or np.min(m.sum(1)) <= 0
            or np.max(abs(u)) > 1
            or np.max(abs(v)) > 1
        ):
            raise ValueError("Invalid state, law or bounded commands")
        N = len(self.edges)
        states = np.full((N + 1, 24), np.nan)
        states[-1] = x0
        terminal = self.depth == self.task.steps
        live = np.ones(N, dtype=bool)
        for idx in self.levels:
            parent = states[self.parent[idx]]
            a = np.hstack((u[idx], v[self.vid[idx]]))
            nxt = np.asarray(
                _plant(2 * len(idx), False)(_rows(parent), _rows(a))
            ).T.reshape(-1, 24)
            if not np.isfinite(nxt).all():
                raise ArithmeticError("Nonfinite flight transition")
            states[idx] = nxt
        end = self.trace[:, -1]
        t = self.task
        reach = np.zeros((N, 2))
        np.add.at(reach, self.trace.ravel(), np.repeat(m, self.remaining, axis=0))
        a = v[self.vid]
        stage = (
            0.5
            * t.dt
            * (
                np.einsum("ni,tij,nj->nt", u, t.R, u)
                - np.einsum("ni,tij,nj->nt", a, t.S, a)
            )
        )
        x = states[end][:, PUBLIC]
        g = 0.5 * np.einsum("ni,tij,nj->nt", x, t.Q, x) + x @ t.q.T + t.c
        path_cost = stage[self.trace].sum(1) + g
        return Rollout(
            states,
            live,
            terminal,
            end,
            float(np.sum(path_cost * m)),
            path_cost,
            reach,
            u,
            v,
            self.levels,
        )

    def pullback(
        self, r, *, payoff=1.0, altitude=None, feedback=None, fixed_reset=False
    ):
        """Derivative of payoff * J + sum altitude[e,i] * height[e,i].

        feedback[e] is the derivative of the applied P1 command wrt
        the parent state if the caller supplied a state feedback law.
        For fixed_reset, use feasible command derivatives at opening ties.
        The initial condition is then constant and has zero pullback.
        """
        t = self.task
        if feedback is not None and feedback.shape != (len(self.edges), 3, 24):
            raise ValueError("Invalid P1 feedback Jacobians")
        if fixed_reset and (
            not self.at_reset or r.states[-1].reshape(2, 12)[:, 3:].any()
        ):
            raise ValueError("Expected a stationary level reset")
        adj = np.zeros_like(r.states)
        idx = np.flatnonzero(r.terminal)
        x = r.states[idx][:, PUBLIC]
        adj[np.ix_(idx, PUBLIC)] = payoff * (
            np.einsum("nt,tij,nj->ni", r.reach[idx], t.Q, x) + r.reach[idx] @ t.q
        )
        if altitude is not None:
            z = np.asarray(altitude, float)
            if z.shape != (len(self.edges), 2) or np.any(z[~r.live] != 0):
                raise ValueError("Altitude derivatives need live edges")
            adj[:-1, [2, 14]] += z
        gu = payoff * t.dt * np.einsum("nt,tij,nj->ni", r.reach, t.R, r.u)
        gv = -payoff * t.dt * np.einsum("nt,tij,nj->ni", r.reach, t.S, r.v[self.vid])
        for idx in reversed(r.levels):
            pid = self.parent[idx]
            a = np.hstack((r.u[idx], r.v[self.vid[idx]]))
            grad = np.asarray(
                _plant(2 * len(idx), True)(
                    _rows(r.states[pid]), _rows(a), _rows(adj[idx])
                )
            ).T.reshape(-1, 2, 15)
            if fixed_reset and (pid < 0).all() and (abs(a) == 1).any():
                from .flight_switch import _equations

                initial = _equations((), True)
                for j, e in enumerate(idx):
                    for v in (0, 1):
                        cmd = a[j, 3 * v : 3 * v + 3]
                        if np.any(abs(cmd) == 1):
                            part = slice(12 * v, 12 * v + 12)
                            _, D = initial(np.r_[r.states[-1, part], cmd])
                            grad[j, v] = np.asarray(D).T @ adj[e, part]
            gu[idx] += grad[:, 0, 12:]
            gv[idx] += grad[:, 1, 12:]
            prop = grad[:, :, :12].reshape(-1, 24)
            if feedback is not None:
                prop += np.einsum("nij,ni->nj", feedback[idx], gu[idx])
            np.add.at(adj, pid, prop)
        if not all(np.isfinite(t).all() for t in (adj, gu, gv)):
            raise ArithmeticError("Nonfinite flight derivative")
        if self.simultaneous:
            combined = np.zeros_like(r.v)
            np.add.at(combined, self.vid, gv)
            gv = combined
        return Pullback(np.zeros(24) if fixed_reset else adj[-1], gu, gv)


@dataclass
class Replay:
    cost: float
    lengths: np.ndarray
    state_error: float
    path_error: float
    full_horizon: bool
    contacts: int

    def check(self, tol=1e-10):
        if (
            self.contacts
            or not self.full_horizon
            or not (self.state_error <= tol and self.path_error <= tol)
        ):
            raise ArithmeticError(
                f"Unverified free flight: state={self.state_error}, cost={self.path_error}, "
                f"full_horizon={self.full_horizon}, contacts={self.contacts}"
            )


def replay(tree, r, engine, seed, mass, *, leaves=None):
    """Reapply full command sequences in PyBullet, scoring actual terminal moves.

    This checks an execution, not the information pattern of arbitrary input
    commands. A discrepancy requires running the policy on the true states.
    Private engine fields are used only for independent verification.
    """
    import pybullet
    from scipy.spatial.transform import Rotation

    if not tree.at_reset:
        raise ValueError("Replay the full game from reset")
    # Workers replay disjoint sets of complete leaves, each from a fresh reset.
    # Partial costs retain their original joint masses, without renormalization.
    ids = np.arange(len(tree.trace)) if leaves is None else np.asarray(leaves)
    if (
        ids.ndim != 1
        or not len(ids)
        or ids.dtype.kind not in "iu"
        or np.min(ids) < 0
        or np.max(ids) >= len(tree.trace)
        or len(np.unique(ids)) != len(ids)
    ):
        raise ValueError("Expected a nonempty subset of distinct leaves")
    costs = np.zeros_like(r.path_cost[ids])
    lengths = []
    contacts = 0
    error = 0.0
    for j, path in enumerate(tree.trace[ids]):
        x = lifted(engine.reset(seed, 0))
        if not np.allclose(x, r.states[-1], rtol=0, atol=1e-12):
            raise ValueError("Wrong replay start")
        for k, e in enumerate(path):
            a, b = r.u[e], r.v[tree.vid[e]]
            public, done, _ = engine.advance(a, b)
            if done:
                raise ArithmeticError("Unexpected termination in fixed flight game")
            obs = engine.obs
            reconstructed = np.c_[
                public.reshape(2, 6),
                Rotation.from_quat(obs[:, 3:7]).as_rotvec(),
                obs[:, 13:16],
            ]
            if r.live[e]:
                delta = np.max(abs(reconstructed.ravel() - r.states[e]))
                if not np.isfinite(delta):
                    raise ArithmeticError("Nonfinite simulator replay")
                error = max(error, delta)
            # End-of-move contacts are a diagnostic. A transient impact can
            # also be detected by the independent state comparison.
            contacts += int(
                bool(pybullet.getContactPoints(physicsClientId=engine.plant.CLIENT))
            )
            for i in range(2):
                costs[j, i] += tree.task.cost(public, a, b, i, k + 1 == tree.task.steps)
        lengths.append(k + 1)
    lengths = np.asarray(lengths)
    return Replay(
        float(np.sum(costs * np.asarray(mass)[ids])),
        lengths,
        float(error),
        float(np.max(abs(costs - r.path_cost[ids]))),
        np.array_equal(tree.depth[r.end[ids]], lengths),
        contacts,
    )
