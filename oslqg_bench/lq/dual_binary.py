"""Exact binary lower-game backup for common quadratic curvatures.

Homogeneous coordinates (x,1,m) with m=p[1]-p[0]. Each stored matrix
represents half a quadratic form. There is no learned continuation.
"""

from dataclasses import dataclass

import torch


def state(x):
    return torch.cat((x, torch.ones_like(x[..., :1])), dim=-1)


def quad(x, H):
    return 0.5 * ((x @ H) * x).sum(dim=-1)


@dataclass(frozen=True)
class Stage:
    value: torch.Tensor
    gain: torch.Tensor
    response: torch.Tensor
    pooled_curvature: torch.Tensor

    def support(self, x, p):
        """A supporting vector including the common offset."""
        s = state(x)
        m = p[..., 1] - p[..., 0]
        b = s @ self.value[:-1, -1]
        h = self.value[-1, -1]
        d = b + h * m
        intercept = quad(s, self.value[:-1, :-1]) - 0.5 * h * m.square()
        return torch.stack((intercept - d, intercept + d), -1)

    def pure(self, x, y):
        """Exact N(x,y) and minimizing physical v. Ties use the central mean."""
        s = state(x)
        b = s @ self.value[:-1, -1]
        h = self.value[-1, -1]
        d = (y[..., 1] - y[..., 0]) * 0.5 - b
        safe = torch.where(h > 0, h, 1.0)
        m = torch.where(h > 0, (d / safe).clamp(-1, 1), d.sign())
        v = s @ self.gain[:, :-1].T + m.unsqueeze(-1) * self.gain[:, -1]
        val = y.mean(-1) - quad(s, self.value[:-1, :-1]) + m * (d - 0.5 * h * m)
        return val, v

    def informed(self, x, m, v):
        """Informed minimizing test at a fixed trial mean and announcement."""
        return torch.cat((state(x), m.unsqueeze(-1), v), -1) @ self.response.T


def _eliminate(H, n, sign):
    P = H[:-n, :-n]
    B = H[-n:, :-n]
    D = H[-n:, -n:]
    torch.linalg.cholesky(sign * D)
    K = -torch.linalg.solve(D, B)
    result = P + B.T @ K
    return (result + result.T) / 2, K


def backward(game, *, device=None):
    """Dispatch only on verified matrix hypotheses, never the benchmark name."""
    A, B1, B2, R, S, Q, q, c = (
        torch.as_tensor(getattr(game, key), dtype=torch.float64, device=device)
        for key in ("A", "B1", "B2", "R", "S", "Q", "q", "c")
    )
    nx, nu = B1.shape
    nv = B2.size(1)
    tau = game.cfg.tau
    if not (0 < tau < float("inf") and game.cfg.K > 0) or not all(
        torch.isfinite(t).all() for t in (A, B1, B2, R, S, Q, q, c)
    ):
        raise ValueError("Invalid game")
    if (
        q.shape != (2, nx)
        or c.shape != (2,)
        or any(
            t.size(0) != 2 or not torch.equal(t[0], t[1]) or not torch.equal(t, t.mT)
            for t in (R, S, Q)
        )
    ):
        raise ValueError("Requires two types with common symmetric Q, R, S")
    H = A.new_zeros(nx + 2, nx + 2)
    H[:nx, :nx] = Q[0]
    H[:nx, nx] = H[nx, :nx] = q.mean(0)
    H[:nx, -1] = H[-1, :nx] = (q[1] - q[0]) / 2
    H[nx, nx] = c.sum()
    H[nx, -1] = H[-1, nx] = (c[1] - c[0]) / 2
    # [x,1,m,v,u] -> [F,1,m]
    T = A.new_zeros(nx + 2, nx + 2 + nv + nu)
    T[:nx, :nx] = A
    T[nx, nx] = T[nx + 1, nx + 1] = 1.0
    T[:nx, nx + 2 : -nu] = B2
    T[:nx, -nu:] = B1
    running = torch.block_diag(A.new_zeros(nx + 2, nx + 2), -tau * S[0], tau * R[0])
    stages = []
    i = nx + 1
    for _ in range(game.cfg.K):
        reduced, response = _eliminate(T.T @ H @ T + running, nu, 1)
        # Convex envelope at fixed v, before maximizing over v.
        curvature = reduced[i, i].clone()
        correction = curvature.clamp_max(0)
        diag = A.new_zeros(reduced.size(0))
        diag[nx] = 1.0
        diag[i] = -1.0
        H, gain = _eliminate(reduced + torch.diag(diag) * correction, nv, -1)
        if H[-1, -1] < 0 or not torch.isfinite(H).all():
            raise ArithmeticError("Invalid lower-game curvature")
        stages.append(Stage(H, gain, response, curvature))
    return tuple(reversed(stages))
