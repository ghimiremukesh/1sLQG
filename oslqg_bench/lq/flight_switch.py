"""Local derivatives for active acceleration clips inside a flight move."""

from functools import lru_cache

import numpy as np
from scipy.sparse import csr_matrix

from .flight_transition import tracker


def detect(tree, r, *, tol=1e-6):
    """Identify near-switch candidates on the live tree of a feasible rollout."""
    idx = np.flatnonzero(r.live)
    z = r.states[tree.parent[idx]].reshape(-1, 12)
    a = np.hstack((r.u[idx], r.v[tree.vid[idx]])).reshape(-1, 3)
    _, err = tracker(monitor=True).map(len(z))(z.T, a.T)
    data = np.asarray(err).T.reshape(len(idx), 2, 10, 3)
    guards = []
    for i, vehicle, tick, axis in zip(
        *np.where(abs(abs(data) - 1.0) < tol), strict=True
    ):
        e = idx[i]
        if (
            tree.at_reset
            and tree.parent[e] == -1
            and (tick == 0 or (tick == 1 and axis < 2))
        ):
            continue
        # A fixed incoming velocity can place the command endpoint just
        # inside the clip. Moving into the box only increases the slack.
        # The second horizontal tick has the same property for a level
        # vehicle at zero angular velocity (the rotor frame is lagged).
        if not tree.at_reset and tree.parent[e] == -1:
            state = r.states[-1].reshape(2, 12)[vehicle]
            command = a[2 * i + vehicle, axis]
            error = data[i, vehicle, tick, axis]
            fixed = tick == 0 or (tick == 1 and axis < 2 and not state[6:].any())
            if fixed and abs(command) == 1 and 0 < command * error < 1:
                continue
        guards.append(
            (
                int(e),
                int(vehicle),
                int(tick),
                int(axis),
                int(np.sign(data[i, vehicle, tick, axis])),
            )
        )
    return tuple(guards)


@lru_cache(maxsize=64)
def _equations(keys, initial):
    import casadi as ca

    f = tracker(keys, initial=initial)
    q = ca.SX.sym("combined", 15 + len(keys))
    if keys:
        y, raw = f(q[:12], q[12:15], q[15:])
        output = ca.vertcat(y, raw)
    else:
        output = f(q[:12], q[12:15])
    return ca.Function("constrained_tick", [q], [output, ca.jacobian(output, q)])


class Switches:
    def __init__(self, pattern, guards):
        self.spec = tuple(guards)
        self.groups = {}
        self.by_edge = {}
        for j, (e, v, k, d, s) in enumerate(self.spec):
            if (
                not 0 <= e < len(pattern.compact)
                or pattern.compact[e] < 0
                or v not in (0, 1)
                or not 0 <= k < 10
                or d not in (0, 1, 2)
                or s not in (-1, 1)
            ):
                raise ValueError("Invalid active acceleration guard")
            self.groups.setdefault((e, v), []).append(j)
            self.by_edge.setdefault(e, set()).add(v)
        if len({g[:4] for g in self.spec}) != len(self.spec):
            raise ValueError("Duplicate guard")
        self.reach = np.array([pattern.reach[e].sum() for e, *_ in self.spec])
        self.sign = np.array([s for *_, s in self.spec])
        self.pattern = pattern
        self.pinned = self.sign.copy()
        self.values = np.empty(len(self.spec))
        self.cache = {}

    def apply(self, idx, x, a, jac):
        for e in idx:
            parent = self.pattern.tree.parent[e]
            initial = self.pattern.tree.at_reset and parent < 0
            vehicles = (0, 1) if initial else self.by_edge.get(e, ())
            for v in vehicles:
                ids = self.groups.get((e, v), [])
                keys = tuple(self.spec[i][2:4] for i in ids)
                inp = np.r_[x[parent, v], a[e, 3 * v : 3 * v + 3], self.pinned[ids]]
                out, D = _equations(keys, initial)(inp)
                out = np.asarray(out).ravel()
                D = np.asarray(D)
                x[e, v] = out[:12]
                jac[e, v] = D[:12, :15]
                if ids:
                    self.values[ids] = self.sign[ids] * out[12:] - 1
                    self.cache[e, v] = D

    def matrix(self, jac):
        self.jac = jac
        H = np.zeros((len(self.spec), len(self.pattern.D)))
        for (e, v), ids in self.groups.items():
            g = self.cache[e, v][12:, :15] * self.sign[ids, None]
            while e >= 0:
                j = 6 * self.pattern.compact[e] + 3 * v
                H[ids, j : j + 3] = g[:, 12:]
                e = self.pattern.tree.parent[e]
                if e >= 0:
                    g = g[:, :12] @ jac[e, v]
        return csr_matrix(H)

    def adjoint(self, z, theta):
        """Independent conditional switch slopes and signed action gradient."""
        p = self.pattern
        costate = np.zeros((len(p.tree.edges) + 1, 2, 12))
        costate[p.end, :, :3] = (p.w * z).reshape(-1, 2, 3)
        db = np.zeros_like(theta)
        da = np.zeros((len(p.live), 2, 3))
        for idx in reversed(p.levels):
            g = (costate[idx, :, None, :] @ self.jac[idx]).squeeze(2)
            for j, e in enumerate(idx):
                for v in self.by_edge.get(e, ()):
                    ids = self.groups[e, v]
                    w = np.r_[
                        costate[e, v], theta[ids] * self.reach[ids] * self.sign[ids]
                    ]
                    grad = w @ self.cache[e, v]
                    g[j, v] = grad[:15]
                    db[ids] = grad[15:] / self.reach[ids]
            da[p.compact[idx]] = g[:, :, 12:]
            np.add.at(costate, p.tree.parent[idx], g[:, :, :12])
        return da.ravel(), db * self.sign
