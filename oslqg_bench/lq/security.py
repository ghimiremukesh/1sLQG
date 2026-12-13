"""Causal affine security policies for unconstrained simultaneous LQ games.

Fix the initial state and prior. P2 acts on the completed P1 history only.
Every returned policy has a typewise security calculation. An independently
evaluated P1 strategy supplies an upper bound, even if the fit stops early.
"""

from collections import deque
from dataclasses import dataclass

import numpy as np
from scipy.linalg import block_diag


@dataclass(frozen=True)
class HistoryPolicy:
    """gain[t, :, s, :] maps u_s to v_t and vanishes unless s < t."""

    offset: np.ndarray
    gain: np.ndarray

    def __post_init__(self):
        for name in ("offset", "gain"):
            data = np.array(getattr(self, name), dtype=float, copy=True)
            if not np.isfinite(data).all():
                raise ValueError("Nonfinite policy coefficient")
            data.flags.writeable = False
            object.__setattr__(self, name, data)
        k, dv = self.offset.shape
        if self.gain.ndim != 4 or self.gain.shape[:3] != (k, dv, k):
            raise ValueError("Expected gain shape (K, dv, K, du)")
        if np.any(self.gain.transpose(0, 2, 1, 3)[np.triu_indices(k)]):
            raise ValueError("A simultaneous policy may use only completed moves")

    def action(self, history):
        """Use an empty list for move zero, otherwise a (t, du) prefix."""
        u = np.asarray(history, dtype=float)
        if u.shape == (0,):
            return self.offset[0].copy()
        if u.ndim != 2 or not np.isfinite(u).all():
            raise ValueError("Expected a finite two-dimensional P1 prefix")
        t = len(u)
        if t >= len(self.offset) or u.shape != (t, self.gain.shape[-1]):
            raise ValueError("Expected a P1 prefix of length less than K")
        return self.offset[t] + np.einsum("vtu,tu->v", self.gain[t, :, :t], u)


@dataclass(frozen=True)
class SecurityPair:
    p2: HistoryPolicy
    p1: np.ndarray
    security: np.ndarray
    lower: float
    upper: float
    iterations: int
    status: str

    @property
    def gap(self):
        return self.upper - self.lower


def _array(x):
    if hasattr(x, "detach"):
        x = x.detach().cpu().numpy()
    return np.asarray(x, dtype=float)


@dataclass(frozen=True)
class SequenceGame:
    """J_i = [U,V,1]' H_i [U,V,1] / 2 with time-major controls."""

    matrix: np.ndarray
    steps: int
    du: int
    dv: int

    @classmethod
    def condense(cls, game, initial):
        A, B1, B2, R, S, Q, q, c = (
            _array(getattr(game, key))
            for key in ("A", "B1", "B2", "R", "S", "Q", "q", "c")
        )
        k, dt = game.cfg.K, game.cfg.tau
        if (
            k < 1
            or _array(initial).shape != (len(A),)
            or not np.isfinite(_array(initial)).all()
        ):
            raise ValueError(
                "Expected a positive horizon and a finite initial state vector"
            )
        reach = [np.linalg.matrix_power(A, j) for j in reversed(range(k))]
        X = np.column_stack(
            [a @ B1 for a in reach]
            + [a @ B2 for a in reach]
            + [reach[0] @ A @ _array(initial)]
        )
        H = X.T @ Q @ X
        for i in range(len(H)):
            H[i] += block_diag(
                dt * np.kron(np.eye(k), R[i]), -dt * np.kron(np.eye(k), S[i]), 0.0
            )
            H[i, -1] += q[i] @ X
            H[i, :, -1] += q[i] @ X
            H[i, -1, -1] += 2 * c[i]
        return cls((H + H.transpose(0, 2, 1)) / 2, k, B1.shape[1], B2.shape[1])

    def _responses(self, matrix):
        """Minimize over all P1 sequences against V = matrix @ [U,1]."""
        n = self.steps * self.du
        T = np.vstack((np.eye(n + 1)[:n], matrix, np.eye(n + 1)[-1]))
        H = T.T @ self.matrix @ T
        H = (H + H.transpose(0, 2, 1)) / 2
        np.linalg.cholesky(H[:, :n, :n])
        U = np.linalg.solve(H[:, :n, :n], -H[:, :n, -1:])
        Y = np.concatenate((U, np.ones((len(H), 1, 1))), axis=1)
        sigma = (Y.transpose(0, 2, 1) @ H @ Y).ravel() / 2
        dv = (self.matrix @ (T @ Y))[:, n:-1]
        return sigma, Y[:, :, 0], dv[:, :, 0], H[:, :n, :n]

    def best_response(self, policy):
        """Return each type's security level and P1 minimizing controls."""
        n, m = self.steps * self.du, self.steps * self.dv
        if policy.gain.shape != (self.steps, self.dv, self.steps, self.du):
            raise ValueError("Policy and game dimensions do not match")
        L = np.column_stack((policy.gain.reshape(m, n), policy.offset.ravel()))
        sigma, Y, _, _ = self._responses(L)
        return sigma, Y[:, :-1].reshape(-1, self.steps, self.du)

    def worst_cost(self, prior, paths, *, controls=False):
        """Maximize over every P2 strategy against fixed typewise P1 paths.

        One P2 decision per distinct completed prefix, shared across types
        with identical histories. For fixed P1, randomization just averages
        attainable costs. No tolerance is used to decide observability.
        """
        k, n = self.steps, self.steps * self.du
        prior = self._prior(prior)
        paths = _array(paths)
        if paths.shape != (len(prior), k, self.du) or not np.isfinite(paths).all():
            raise ValueError("Expected finite P1 paths of shape (types, K, du)")
        nodes = {}
        indices = []
        for path in paths:
            indices.append(
                [
                    nodes.setdefault(tuple(path[:t].ravel()), len(nodes))
                    for t in range(k)
                ]
            )
        size = len(nodes) * self.dv
        ids = np.arange(size).reshape(-1, self.dv)
        total = np.zeros((size + 1, size + 1))
        for p, H, path, row in zip(prior, self.matrix, paths, indices, strict=True):
            T = np.zeros((len(H), size + 1))
            T[:n, -1] = path.ravel()
            T[-1, -1] = 1
            T[n:-1, :-1] = np.eye(size)[ids[row].ravel()]
            total += p * (T.T @ H @ T)
        np.linalg.cholesky(-total[:-1, :-1])
        v = np.linalg.solve(-total[:-1, :-1], total[:-1, -1])
        value = float((total[-1, -1] + total[-1, :-1] @ v) / 2)
        return (value, v[ids[indices]]) if controls else value

    def _prior(self, prior):
        p = _array(prior)
        if (
            p.shape != (len(self.matrix),)
            or np.any(p <= 0)
            or not np.isclose(p.sum(), 1, rtol=1e-7)
        ):
            raise ValueError("Expected a full-support prior over the game types")
        return p / p.sum()

    def _recover(self, prior, responses, tol):
        """Refit the open-loop P1 paths with the learned common prefix.

        P2 must share one more move than P1 under simultaneous timing.
        If the refitted paths happen to coincide longer, worst_cost uses
        their actual histories, independently of the fit.
        """
        k = self.steps
        delta = np.max(np.abs(responses[0] - responses[1]), axis=1)
        first = next((t for t in range(k) if delta[t] > tol), k)

        return self.shared_prefix(prior, first)

    def shared_prefix(self, prior, first):
        """Solve the simultaneous saddle with a fixed number of common P1 moves."""
        k = self.steps
        if len(prior) != 2 or not 0 <= first <= k:
            raise ValueError("Expected two types and a valid prefix")

        def expand(width, prefix):
            full = k * width
            shared = min(prefix, k) * width
            eye = np.eye(2 * full - shared)
            return eye[:full], np.vstack([eye[:shared], eye[full:]])

        U = expand(self.du, first)
        V = expand(self.dv, first + 1)
        T = np.stack([block_diag(u, v, 1.0) for u, v in zip(U, V, strict=True)])
        joint = np.tensordot(prior, T.transpose(0, 2, 1) @ self.matrix @ T, axes=1)
        controls = np.linalg.solve(joint[:-1, :-1], -joint[:-1, -1])
        return (np.stack(U) @ controls[: U[0].shape[1]]).reshape(2, k, self.du)

    def fit(self, prior, *, maxiter=500, pool_tol=1e-5, callback=None):
        """Maximize prior-weighted typewise minima over strictly causal affine P2.

        The optional callback receives the initial P2 policy and every accepted iterate.
        The fit uses no revelation labels. To obtain a playable P1 candidate,
        merge almost coincident opening prefixes *before* evaluating deviations.
        This recovery rule is for two types. The upper bound uses the actual
        merged actions, while the lower bound uses unrestricted best responses.
        """
        p = self._prior(prior)
        if len(p) != 2 or pool_tol < 0 or maxiter < 0 or not np.isfinite(pool_tol):
            raise ValueError(
                "Use two types and nonnegative tolerance and iteration budget"
            )
        k, n, m = self.steps, self.steps * self.du, self.steps * self.dv
        H = self.matrix
        for player, block in [("P1", H[:, :n, :n]), ("P2", -H[:, n:-1, n:-1])]:
            try:
                np.linalg.cholesky(block)
            except np.linalg.LinAlgError as error:
                raise ValueError(
                    f"{player} lacks the required strict sequence curvature"
                ) from error
        mask = np.arange(m)[:, None] // self.dv > np.arange(n + 1) // self.du
        mask[:, -1] = True
        mean = np.tensordot(p, H, axes=1)
        # For common Hessians center both players at the mean-type saddle.
        # The offset then handles only the mean, independently of the gain.
        shared = np.array_equal(H[0, :-1, :-1], H[1, :-1, :-1])
        center = np.linalg.solve(mean[:-1, :-1], -mean[:-1, -1])
        if shared:
            mask[:, -1] = False

        # Reverse Cholesky gives H = F.T @ F with *lower* triangular F.
        # Scaling sequences by F preserves the strict temporal mask.
        def factor(block):
            return np.linalg.cholesky(block[::-1, ::-1])[::-1, ::-1].T

        right = np.eye(n + 1)
        right[:n, :n] = factor(mean[:n, :n])
        right[:n, -1] = -right[:n, :n] @ center[:n]
        left = np.linalg.inv(factor(-mean[n:-1, n:-1]))
        left = np.tril(left)

        def unpack(z):
            L = np.zeros((m, n + 1))
            L[mask] = z
            L = left @ L @ right
            L[:, -1] += center[n:]
            return L

        def objective(z, mu):
            L = unpack(z)
            try:
                sigma, Y, dv, D = self._responses(L)
            except np.linalg.LinAlgError:
                return np.inf, None
            # Envelope theorem. Each type contributes a rank-one gradient.
            grad = (p[:, None] * dv).T @ Y
            if mu:
                # d log(det D_i) = tr(D_i^{-1} dD_i). Keep the
                # best responses well conditioned during early iterations.
                cross = H[:, n:-1, :n] + H[:, n:-1, n:-1] @ L[:, :n]
                derivative = np.linalg.solve(D, cross.transpose(0, 2, 1))
                grad[:, :n] += 2 * mu * np.tensordot(p, derivative, axes=1).T
                sigma = sigma + mu * np.linalg.slogdet(D)[1]
            return -p @ sigma, -(left.T @ grad @ right.T)[mask]

        def observe(z):
            L = unpack(z)
            policy = HistoryPolicy(
                L[:, -1].reshape(k, self.dv), L[:, :-1].reshape(k, self.dv, k, self.du)
            )
            callback(policy)

        z = np.zeros(mask.sum())
        if callback is not None:
            observe(z)
        status = "no free gains"
        iterations = 0
        stages = (1e-3, 1e-5, 1e-7, 0.0) if shared else (1e-2, 1e-3, 1e-5, 1e-7)
        for mu in stages if z.size else ():
            z, count, status = _fit_stage(
                objective, z, mu, maxiter, observe if callback is not None else None
            )
            iterations += count
        L = unpack(z)
        policy = HistoryPolicy(
            L[:, -1].reshape(k, self.dv), L[:, :-1].reshape(k, self.dv, k, self.du)
        )
        sigma, paths = self.best_response(policy)
        paths = self._recover(p, paths, pool_tol)
        return SecurityPair(
            policy,
            paths,
            sigma,
            float(p @ sigma),
            self.worst_cost(p, paths),
            iterations,
            status,
        )


def _fit_stage(objective, z, mu, maxiter, callback=None):
    """Limited-memory BFGS with backtracking inside the strict domain."""
    history = deque(maxlen=12)
    f, g = objective(z, mu)
    scale = 1.0
    for i in range(maxiter):
        if np.max(np.abs(g)) < max(1e-10, mu * 1e-3):
            return z, i, "gradient tolerance"
        q = g.copy()
        alphas = []
        for s, y, rho in reversed(history):
            a = rho * (s @ q)
            q -= a * y
            alphas.append(a)
        q *= scale
        for (s, y, rho), a in zip(history, reversed(alphas), strict=True):
            q += s * (a - rho * (y @ q))
        step = 1.0
        slope = g @ q
        for _ in range(48):
            trial = z - step * q
            fn, gn = objective(trial, mu)
            if fn < f and fn <= f - 1e-4 * step * slope:
                break
            step *= 0.5
        else:
            return z, i, "line search stopped"
        s, y = trial - z, gn - g
        if s @ y > 1e-14 * np.linalg.norm(s) * np.linalg.norm(y):
            history.append((s, y, 1.0 / (s @ y)))
            scale = (s @ y) / (y @ y)
        z, f, g = trial, fn, gn
        if callback is not None:
            callback(z)
    return z, maxiter, "iteration limit"
