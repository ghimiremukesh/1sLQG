"""Binary private effort with common terminal costs and scalar controls.

A continuing history at each time has a conditional exit logit for type 0.
The proof in the accompanying note concerns the upper (primal) game only.
"""

from dataclasses import dataclass

import numpy as np


@dataclass
class Evaluation:
    value: np.ndarray
    gradient: np.ndarray  # d(value)/d(exit log odds)
    gains: np.ndarray  # continuing feedback, [batch,time,player,state]
    a: np.ndarray
    b: np.ndarray
    prefix: np.ndarray
    weights: np.ndarray  # type 0 exit distribution, including no exit


def _edge(A, B, P, r, s):
    F = B.T @ P
    H = F @ B
    F = F @ A
    h = r + H[..., 0, 0]
    d = s - H[..., 1, 1]
    t = H[..., 0, 1]
    if not ((h > 0).all() and (d > 0).all()):
        raise ValueError("Non-strict Riccati pivot")
    C = h + t * t / d
    u = -(F[..., 0, :] + (t / d)[..., None] * F[..., 1, :]) / C[..., None]
    v = (F[..., 1, :] + t[..., None] * u) / d[..., None]
    gains = np.stack([u, v], -2)
    out = A.T @ P @ A + F.swapaxes(-1, -2) @ gains
    return (
        (out + out.swapaxes(-1, -2)) / 2,
        gains,
        np.stack([np.sqrt(C), np.sqrt(d), t / d], -1),
    )


class OrderedEffort:
    def __init__(self, task):
        if (
            task.R.shape != (2, 1, 1)
            or task.S.shape != (2, 1, 1)
            or task.R[1, 0, 0] <= task.R[0, 0, 0]
            or not np.array_equal(task.S[0], task.S[1])
            or not np.array_equal(task.Q[0], task.Q[1])
            or task.q.any()
            or task.c.any()
        ):
            raise ValueError(
                "Expected ordered scalar effort, common disturbance and homogeneous terminal cost"
            )
        self.K = task.steps
        self.A = task.A
        self.B = np.column_stack([task.B1, task.B2])
        self.r = task.dt * task.R[0, 0, 0]
        self.diff = task.dt * task.R[1, 0, 0] - self.r
        self.s = task.dt * task.S[0, 0, 0]
        P = task.Q[0]
        self.base = np.empty((self.K + 1, *P.shape))
        self.base[-1] = P
        self.feedback = np.empty((self.K, 2, len(P)))
        self.scale = np.empty((self.K, 3))
        for t in reversed(range(self.K)):
            P, self.feedback[t], self.scale[t] = _edge(
                self.A, self.B, P, self.r, self.s
            )
            self.base[t] = P

    def evaluate(self, X, prior, logits):
        X, prior, z = [np.asarray(q, dtype=float) for q in (X, prior, logits)]
        n = len(X)
        if (
            X.shape != (n, len(self.A))
            or prior.shape != (n, 2)
            or z.shape != (n, self.K)
            or not (prior > 0).all()
            or not np.allclose(prior.sum(1), 1, atol=1e-13, rtol=0)
            or not np.isfinite(X).all()
            or np.isnan(z).any()
        ):
            raise ValueError("Invalid states, interior priors or log odds")
        exit_prob = np.exp(-np.logaddexp(0, -z))
        stay = np.exp(-np.logaddexp(0, z))
        reach = np.column_stack([np.ones(n), stay.cumprod(1)])
        w = np.column_stack([reach[:, :-1] * exit_prob, reach[:, -1]])
        mass = prior[:, 1:] + prior[:, :1] * reach[:, 1:]
        effort = self.r + self.diff * prior[:, 1:] / mass
        gains = np.empty((n, *self.feedback.shape))
        # P is conditional on reaching the next node, before the next label.
        P = np.broadcast_to(self.base[-1], (n, *self.base[-1].shape))
        for t in reversed(range(self.K)):
            P, gains[:, t], _ = _edge(self.A, self.B, P, effort[:, t], self.s)
            q = mass[:, t] / mass[:, t - 1] if t else mass[:, 0]
            P = self.base[t] + q[:, None, None] * (P - self.base[t])
        value = np.einsum("bi,bij,bj->b", X, P, X) / 2
        a, b = np.empty((2, n, self.K))
        for t in range(self.K):
            action = np.einsum("bij,bj->bi", gains[:, t], X)
            du, dv = (action - X @ self.feedback[t].T).T
            C, D, h = self.scale[t]
            a[:, t] = C * du
            b[:, t] = D * (dv - h * du)
            X = X @ self.A.T + action @ self.B.T
        d = np.column_stack([np.zeros(n), (a * a - b * b).cumsum(1)])
        tail = d[:, -1]
        grad = np.empty_like(z)
        for t in reversed(range(self.K)):
            grad[:, t] = d[:, t] - tail
            tail = exit_prob[:, t] * d[:, t] + stay[:, t] * tail
        grad *= prior[:, :1] * w[:, :-1] * stay / 2
        return Evaluation(value, grad, gains, a, b, d, w)

    def witness(self, x, p, result, index=0, shrink=0.0):
        """Numerical primal lower bound via a current-action test response.

        This rule is inadmissible as a simultaneous strategy. Optional positive
        shrinkage makes both physical Hessians strict for independent checks.
        """
        if not 0 <= shrink < 1:
            raise ValueError("Invalid contraction shrinkage")
        a, b = result.a[index], result.b[index]
        j = int(np.argmin(result.prefix[index]))
        L = np.zeros((self.K, self.K))
        L[:j, :j] = _contraction(b[:j][::-1], a[:j][::-1])[::-1, ::-1].T
        L[j:, j:] = _contraction(a[j:], b[j:])
        L *= 1 - shrink
        c = b - L @ a
        if np.linalg.norm(L, 2) > 1 + 1e-12:
            raise ArithmeticError("Invalid contraction")
        # Express the actual u as an affine function of a.
        eye = np.eye(self.K, self.K + 1)
        X = np.zeros((len(x), self.K + 1))
        X[:, -1] = x
        U = np.empty_like(eye)
        for t, (C, D, h) in enumerate(self.scale):
            du = eye[t] / C
            dv = np.append(L[t], c[t]) / D + h * du
            actions = self.feedback[t] @ X + np.stack([du, dv])
            U[t] = actions[0]
            X = self.A @ X + self.B @ actions
        transformed = eye.T @ eye - np.column_stack([L, c]).T @ np.column_stack([L, c])
        V = x @ self.base[0] @ x / 2

        def minimum(M):
            H = M[:-1, :-1]
            g = M[:-1, -1]
            np.linalg.cholesky(H)
            return V + (M[-1, -1] - g @ np.linalg.solve(H, g)) / 2

        if shrink:
            low = minimum(transformed)
        else:
            stopped = np.where(np.arange(self.K) < j, a, 0)
            if (
                np.linalg.norm(L.T @ (c + L @ stopped) - stopped) > 1e-10
                or np.linalg.norm((c + L @ stopped)[j:]) > 1e-10
            ):
                raise ArithmeticError("Prefix identity failed")
            low = V + result.prefix[index, j] / 2
        high = minimum(transformed + self.diff * U.T @ U)
        lower = p @ np.array([low, high])
        if not np.isfinite(lower) or lower > result.value[index] + 1e-10:
            raise ArithmeticError("Inconsistent primal bounds")
        return lower, L, c


def _contraction(x, y):
    """Causal map with unit operator norm or less mapping x to y."""
    L = np.zeros((len(x), len(x)))
    store = np.zeros(len(x))
    energy = 0.0
    for t, (u, v) in enumerate(zip(x, y)):
        old = energy
        total = old + u * u
        energy = max(0.0, total - v * v)
        if total > 0:
            row = np.sqrt(old) * store
            row[t] = u
            row /= total
            L[t] = v * row
            store = np.sqrt(energy) * row
    if not np.allclose(L @ x, y, rtol=1e-9, atol=1e-12):
        raise ArithmeticError("Prefix energy mismatch")
    return L


def simultaneous_response(s, x, p, result, index=0, delta=1e-3):
    """Enclose the continuous P2 response to an encoded, frozen P1.

    The only free v's occur on the continuing history, one per time. On
    exit the informed feedback is exact, so all subsequent maximizations
    have already been eliminated. A shift at exit adds an affine function
    of the free v's. Localize all competing v's in the raw Hessian norm.
    Return equal endpoints if every relevant encoder decision is fixed.
    """
    from scipy.linalg import solve_triangular

    if not 0 < delta < np.inf:
        raise ValueError("Expected positive separation")
    k = s.K
    X = np.zeros((len(x), k + 1))
    X[:, -1] = x
    V = np.eye(k, k + 1)
    H = np.zeros((k + 1, k + 1))
    gap = np.empty_like(V)
    change = np.empty_like(V)
    w = p[0] * result.weights[index]
    mass = p[1] + w[::-1].cumsum()[::-1][1:]
    for t, (C, D, h) in enumerate(s.scale):
        u0, v0 = s.feedback[t] @ X
        u = result.gains[index, t, 0] @ X
        gap[t] = u - u0
        v = V[t]
        # Exit action is u0, shifted only if the siblings are too close.
        residual = v - v0
        H += w[t] * (X.T @ s.base[t] @ X - D * D * np.outer(residual, residual))
        change[t] = w[t] * D * D * h * 3 * delta * residual
        change[t, -1] += w[t] * (C * C - (D * h) ** 2) * (3 * delta) ** 2 / 2
        H += (mass[t] * s.r + p[1] * s.diff) * np.outer(u, u) - mass[
            t
        ] * s.s * np.outer(v, v)
        X = s.A @ X + s.B @ np.stack([u, v])
    H += mass[-1] * X.T @ s.base[-1] @ X
    H = (H + H.T) / 2
    chol = np.linalg.cholesky(-H[:-1, :-1])

    def maximize(g):
        return np.append(
            solve_triangular(chol.T, solve_triangular(chol, g, lower=True)), 1.0
        )

    def norms(rows):
        return np.linalg.norm(
            solve_triangular(chol, rows[:, :-1].T, lower=True), axis=0
        )

    raw = maximize(H[:-1, -1])
    fixed = np.abs(gap @ raw) <= delta
    center = maximize(H[:-1, -1] + fixed @ change[:, :-1])

    def payoff(v):
        return 0.5 * v @ H @ v + (np.abs(gap @ v) <= delta) @ (change @ v)

    feasible = max(payoff(raw), payoff(center))
    base = 0.5 * center @ H @ center + fixed @ (change @ center)
    signed = np.where(fixed, -1.0, 1.0) * (change @ center)
    sizes = norms(change)
    sensitivity = norms(gap)
    center_gap = np.abs(gap @ center)
    # The reference pattern was chosen at raw. A flip already present at
    # center is attainable at radius zero, even far from a switching surface.
    flipped = fixed != (center_gap <= delta)
    distance = np.where(flipped, 0.0, np.abs(center_gap - delta))
    active = w[:-1] > 0
    # For norm r, a competing payoff is bounded above by
    # base + sum(positive flips) + r sum(flip norms) - r^2/2.
    # A flip needs to be reachable from center inside that radius.
    for _ in range(k + 1):
        intercept = base + np.maximum(signed[active], 0).sum()
        slope = sizes[active].sum()
        upper = intercept + 0.5 * slope * slope
        if upper < feasible - 1e-11 or not np.isfinite(upper + feasible):
            raise ArithmeticError("Inconsistent response interval")
        radius = slope + np.sqrt(2 * max(0.0, upper - feasible + 1e-14))
        new = active & (distance <= sensitivity * radius + 1e-13)
        if np.array_equal(active, new):
            return float(feasible), float(max(feasible, upper))
        active = new
    raise ArithmeticError("Localization failed")
