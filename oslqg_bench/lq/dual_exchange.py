"""Lower-game P2 decisions from typewise guarantees.

The pricing oracle must return a feasible pure column and a global upper
bound at the requested prior. A local search value is insufficient.
"""

from dataclasses import dataclass

import numpy as np

from .atomic import mix


@dataclass(frozen=True)
class Column:
    action: np.ndarray
    guarantee: np.ndarray
    upper: float


@dataclass(frozen=True)
class Decision:
    actions: np.ndarray
    probabilities: np.ndarray
    targets: np.ndarray
    guarantees: np.ndarray
    lower: float
    upper: float
    calls: int

    def advance(self, branch, costs):
        """After both controls are observed, subtract all typewise stage costs."""
        costs = np.asarray(costs, float)
        if costs.shape != (self.targets.shape[1],) or not np.isfinite(costs).all():
            raise ValueError("Invalid typewise costs")
        if not 0 <= branch < len(self.actions):
            raise IndexError(branch)
        return self.targets[branch] - costs


def _price(oracle, p):
    col = oracle(p.copy())
    if (
        col.guarantee.shape != p.shape
        or col.action.ndim != 1
        or not col.action.size
        or not np.isfinite(np.r_[col.guarantee, col.action, col.upper]).all()
    ):
        raise ValueError("Invalid pricing result")
    if col.upper < p @ col.guarantee - 1e-10:
        raise ArithmeticError("Inconsistent pricing upper bound")
    return col


def initialize(oracle, prior, *, tol=1e-8):
    """Known-prior lower value interval. The initial target has zero offset."""
    p = np.asarray(prior, float)
    if (
        p.ndim != 1
        or p.size == 0
        or not np.isfinite(p).all()
        or min(p) < 0
        or abs(sum(p) - 1) > 1e-12
        or not 0 < tol < np.inf
    ):
        raise ValueError("Invalid prior or tolerance")
    col = _price(oracle, p)
    lower = float(p @ col.guarantee)
    if col.upper - lower > tol:
        raise ArithmeticError("Unresolved initial pricing interval")
    return Decision(
        col.action[None],
        np.ones(1),
        col.guarantee[None],
        col.guarantee[None],
        lower,
        max(lower, col.upper),
        1,
    )


def solve(oracle, target, *, tol=1e-8, budget=100, vertices=False):
    """Return a dual shortfall interval and at most I announcements."""
    z = np.asarray(target, float)
    if (
        z.ndim != 1
        or not z.size
        or not np.isfinite(z).all()
        or not 0 < tol < np.inf
        or budget < 2
    ):
        raise ValueError("Invalid target or stopping conditions")
    # Subtract a common shift to improve conditioning of the LP.
    offset = z.mean()
    centered = z - offset
    lower = -np.inf
    cols = []
    if vertices and budget >= z.size + 2:
        # Interpolate differences only to propose a supporting normal.
        # The returned interval uses fresh global pricing and a feasible column.
        trials = list(np.eye(z.size))
        for p in trials:
            c = _price(oracle, p)
            cols.append(c)
            lower = max(lower, float(p @ centered - c.upper))
            upper = float(max(centered - c.guarantee))
            if lower > upper + 1e-9:
                raise ArithmeticError("Pricing contradicts feasible columns")
            if upper - lower <= tol:
                return Decision(
                    c.action[None],
                    np.ones(1),
                    z[None],
                    c.guarantee[None],
                    min(lower, upper) + offset,
                    upper + offset,
                    len(cols),
                )
            if len(cols) == z.size:
                B = np.stack([a.guarantee for a in cols])
                A = np.block(
                    [
                        [B.T, np.ones((z.size, 1))],
                        [np.ones((1, z.size)), np.zeros((1, 1))],
                    ]
                )
                try:
                    proposal = np.linalg.solve(A, np.r_[centered, 1.0])[:-1]
                except np.linalg.LinAlgError:
                    break
                if (
                    np.isfinite(proposal).all()
                    and min(proposal) > 0
                    and abs(proposal.sum() - 1) < 1e-10
                ):
                    trials.append(proposal / proposal.sum())
    if not cols:
        cols.append(_price(oracle, np.full(z.size, 1 / z.size)))
    for count in range(len(cols) + 1, budget + 1):
        guarantees = np.stack([c.guarantee for c in cols])
        r = mix(guarantees, centered)
        c = _price(oracle, r.normal)
        lower = max(lower, float(r.normal @ centered - c.upper))
        if lower > r.value + 1e-9:
            raise ArithmeticError("Pricing contradicts feasible columns")
        if r.value - lower <= tol:
            return Decision(
                np.stack([cols[j].action for j in r.indices]),
                r.probabilities,
                r.duals + offset,
                guarantees[r.indices],
                min(lower, r.value) + offset,
                r.value + offset,
                count,
            )
        cols.append(c)
    raise ArithmeticError("Unresolved dual exchange interval")


def last_stage(H, h, c, nu):
    """Pricing for unrestricted costs .5 [u,v]^T H_i [u,v]+h_i^T [u,v]+c_i."""
    H, h, c = (np.asarray(x, float) for x in (H, h, c))
    if (
        h.ndim != 2
        or not 0 < nu < h.shape[1]
        or H.shape != (*h.shape, h.shape[1])
        or c.shape != (len(h),)
        or not all(np.isfinite(x).all() for x in (H, h, c))
        or not np.allclose(H, H.swapaxes(1, 2), rtol=0, atol=1e-12)
    ):
        raise ValueError("Invalid stage quadratics")
    A = H[:, :nu, :nu]
    np.linalg.cholesky(A)
    B = H[:, :nu, nu:]
    inv = np.linalg.solve(A, np.concatenate((B, h[:, :nu, None]), axis=2))
    Q = H[:, nu:, nu:] - B.swapaxes(1, 2) @ inv[:, :, :-1]
    q = h[:, nu:] - (B.swapaxes(1, 2) @ inv[:, :, [-1]])[:, :, 0]
    d = c - 0.5 * (h[:, :nu] * inv[:, :, -1]).sum(1)

    def price(p):
        M = np.einsum("i,ijk->jk", p, Q)
        np.linalg.cholesky(-M)
        v = np.linalg.solve(-M, p @ q)
        b = 0.5 * np.einsum("j,ijk,k->i", v, Q, v) + q @ v + d
        return Column(v, b, float(p @ b))

    return price


def terminal_oracle(game, x):
    """Build the final lower-game pricing problem from the LQ primitives.

    The same current P2 command enters every type. The informed response
    is eliminated separately for each type after the announcement.
    """
    A, B1, B2, R, S, Q, q, c = (
        np.asarray(getattr(game, k), float)
        for k in ("A", "B1", "B2", "R", "S", "Q", "q", "c")
    )
    t = game.cfg.tau
    if not 0 < t < np.inf or np.shape(x) != (A.shape[1],):
        raise ValueError("Expected one public state and a positive step duration")
    y = A @ x
    B = np.c_[B1, B2]
    nu = B1.shape[1]
    H = B.T @ Q @ B
    H[:, :nu, :nu] += t * R
    H[:, nu:, nu:] -= t * S
    h = (Q @ y + q) @ B
    d = (0.5 * (Q @ y) + q) @ y + c
    return last_stage(H, h, d, nu)
