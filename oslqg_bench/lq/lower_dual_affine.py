"""Full-grid one-atom lower-dual objective with affine stage heads.

The unit-mass branch inherits z. For state-only heads and a fixed initial
state we can optimize the initial dual target exactly by minimizing the resulting quadratic for each type.
There is no control clipping, path sampling or terminal smoothing here.
"""

import numpy as np

from .security import HistoryPolicy, SequenceGame, _fit_stage


class DualHeads:
    def __init__(self, g, x, prior):
        self.p = np.asarray(prior, float)
        self.x = np.r_[x, 1.0]
        self.K = g.cfg.K
        A, B, C, R, S, Q, q, c = (
            np.asarray(getattr(g, k), float)
            for k in ("A", "B1", "B2", "R", "S", "Q", "q", "c")
        )
        if (
            self.p.shape != c.shape
            or min(self.p) <= 0
            or not np.isclose(self.p.sum(), 1)
        ):
            raise ValueError("Interior prior required")
        self.A = np.eye(len(self.x))
        self.A[:-1, :-1] = A
        self.B, self.C = [np.pad(b, ((0, 1), (0, 0))) for b in (B, C)]
        self.R, self.S = g.cfg.tau * R, g.cfg.tau * S
        self.P = np.pad(Q, ((0, 0), (0, 1), (0, 1)))
        self.P[:, :-1, -1] = self.P[:, -1, :-1] = q
        self.P[:, -1, -1] = 2 * c
        self.seq = SequenceGame.condense(g, x)
        self.shape = (self.K, C.shape[1], len(self.x))

    def evaluate(self, heads):
        """Riccati response and envelope gradient of min_z max_i(z_i-J_i)-p.z."""
        A, B, C = self.A, self.B, self.C
        P = self.P
        rows = []
        for F in heads[::-1]:
            T = A + C @ F
            H = self.R + B.T @ P @ B
            np.linalg.cholesky(H)
            U = -np.linalg.solve(H, B.T @ P @ T)
            D = T + B @ U
            rows.append((D, C.T @ P @ D - self.S @ F))
            P = (
                D.transpose(0, 2, 1) @ P @ D
                + U.transpose(0, 2, 1) @ self.R @ U
                - F.T @ self.S @ F
            )
            P = (P + P.transpose(0, 2, 1)) / 2
        z = self.x @ P @ self.x / 2
        x = np.broadcast_to(self.x[:, None], (len(z), len(self.x), 1))
        grad = np.empty_like(heads)
        for k, (D, G) in enumerate(reversed(rows)):
            grad[k] = -((G @ x)[:, :, 0].T * self.p) @ x[:, :, 0]
            x = D @ x
        return z, grad

    def history(self, heads):
        """Independent physical representation for dense response checks."""
        k, m, d = self.shape
        a = self.B.shape[1]
        X = np.zeros((d, k * a + 1))
        X[:, -1] = self.x
        V = []
        for t, F in enumerate(heads):
            V.append(F @ X)
            X = self.A @ X + self.C @ V[-1]
            X[:, t * a : (t + 1) * a] += self.B
        V = np.stack(V)
        return HistoryPolicy(V[:, :, -1], V[:, :, :-1].reshape(k, m, k, a))

    def train(self, steps):
        """Save the frozen final policy for later pairings if search stops early."""
        # Where the two vehicles are dynamically separate, use only the
        # informed vehicle as input. This avoids self-amplification in V.
        reach = np.hstack(
            [np.linalg.matrix_power(self.A, i) @ self.C for i in range(self.K)]
        )
        mask = np.ones(self.shape)
        if np.allclose(self.B.T @ reach, 0) and np.any(np.all(reach[:-1] == 0, axis=1)):
            mask[:, :, np.any(reach != 0, axis=1)] = 0
        N = self.K * self.B.shape[1]
        W = np.zeros((self.K, len(self.x), N))
        for i in range(1, self.K):
            W[i] = self.A @ W[i - 1]
            W[i, :, (i - 1) * self.B.shape[1] : i * self.B.shape[1]] += self.B

        def loss(w, mu):
            h = w.reshape(self.shape)
            try:
                if mask.min() == 0:
                    policy = self.history(h)
                    M = np.column_stack(
                        (
                            policy.gain.reshape(policy.offset.size, -1),
                            policy.offset.ravel(),
                        )
                    )
                    z, Y, dv, H = self.seq._responses(M)
                    # Stay away from singular response Hessians.
                    if np.min(np.linalg.eigvalsh(H)) < 1.0e-6:
                        return np.inf, None
                    U = Y[:, :-1].reshape(len(z), self.K, -1)
                    x = np.broadcast_to(self.x, (len(z), len(self.x)))
                    g = np.empty_like(h)
                    for t, d in enumerate(
                        dv.reshape(len(z), self.K, -1).transpose(1, 0, 2)
                    ):
                        g[t] = -(d.T * self.p) @ x
                        x = x @ self.A.T + U[:, t] @ self.B.T
                    if mu:
                        Q = self.seq.matrix
                        cross = Q[:, N:-1, :N] + Q[:, N:-1, N:-1] @ M[:, :N]
                        dh = np.linalg.solve(H, cross.transpose(0, 2, 1))
                        g[:, :, :] -= (
                            2
                            * mu
                            * (self.p @ dh.transpose(1, 0, 2)).T.reshape(self.K, -1, N)
                            @ W.transpose(0, 2, 1)
                        )
                        z += mu * np.linalg.slogdet(H)[1]
                else:
                    z, g = self.evaluate(h)
            except np.linalg.LinAlgError:
                return np.inf, None
            return -self.p @ z, (g * mask).ravel()

        trace = {}
        it = 0

        def record(w):
            nonlocal it
            if it in steps:
                trace[it] = w.reshape(self.shape).copy()
            it += 1

        init = np.zeros(np.prod(self.shape))
        if mask.min() == 0:
            # Prior-optimal constant command sequence before fitting feedback.
            Q = self.seq.matrix
            H = Q[:, N:, N:] - Q[:, N:, :N] @ np.linalg.solve(
                Q[:, :N, :N], Q[:, :N, N:]
            )
            avg = np.tensordot(self.p, H, axes=1)
            np.linalg.cholesky(-avg[:-1, :-1])
            init.reshape(self.shape)[:, :, -1] = np.linalg.solve(
                avg[:-1, :-1], -avg[:-1, -1]
            ).reshape(self.shape[:2])
        record(init)
        w = init
        if mask.min() == 0:
            for mu in (0.01, 0.001, 0.0001, 0.00001):
                w, _, _ = _fit_stage(loss, w, mu, min(100, max(steps) + 1 - it), record)
        w, _, status = _fit_stage(loss, w, 0, max(steps) + 1 - it, record)
        n = it - 1
        for j in steps:
            if j > n:
                trace[j] = w.reshape(self.shape).copy()
        return trace, n, status
