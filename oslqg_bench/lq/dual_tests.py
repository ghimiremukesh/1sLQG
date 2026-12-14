"""P2 backup for unrestricted LQ games with a finite family of quadratic tests.

Exact at the final move. Earlier finite subfamilies of valid tests can
underestimate the shortfall, even when the finite optimization is exact.
"""

from dataclasses import dataclass

import numpy as np
import torch
from scipy.optimize import minimize

from .dual_binary import state


@dataclass(frozen=True)
class Family:
    prior: torch.Tensor
    matrix: torch.Tensor


def terminal(game):
    Q, q, c = (
        torch.as_tensor(getattr(game, k), dtype=torch.double) for k in ("Q", "q", "c")
    )
    I, n = q.shape
    if Q.shape != (I, n, n) or c.shape != (I,) or not torch.equal(Q, Q.mT) or not I:
        raise ValueError("Invalid terminal quadratics")
    return Family(
        torch.eye(I, dtype=q.dtype),
        torch.cat(
            (
                torch.cat((Q, q[..., None]), 2),
                torch.cat((q, 2 * c[:, None]), 1)[:, None, :],
            ),
            1,
        ),
    )


def _simplex(w, n):
    if (
        w.ndim != 2
        or w.size(1) != n
        or not w.size(0)
        or not torch.isfinite(w).all()
        or w.min() < 0
        or (w.sum(1) - 1).abs().max() > 1e-12
    ):
        raise ValueError("Invalid test weights")


def reduce_stage(game, child):
    """Substitute the dynamics, then eliminate informed responses separately."""
    A, B, D, R, S = (
        torch.as_tensor(getattr(game, k), dtype=torch.double)
        for k in ("A", "B1", "B2", "R", "S")
    )
    p, H = child.prior, child.matrix
    n, m = B.shape
    d = D.size(1)
    h = game.cfg.tau
    _simplex(p, R.size(0))
    if (
        H.shape != (len(p), n + 1, n + 1)
        or not 0 < h < float("inf")
        or not all(torch.isfinite(a).all() for a in (A, B, D, R, S, H))
        or not all(torch.allclose(a, a.mT, rtol=0, atol=1e-12) for a in (H, R, S))
    ):
        raise ValueError("Invalid game or continuation")
    F = A.new_zeros(n + 1, n + 1 + d + m)
    F[:n, :n] = A
    F[n, n] = 1.0
    F[:n, n + 1 : n + 1 + d] = D
    F[:n, -m:] = B
    T = F.T @ H @ F
    T[:, -m:, -m:] += h * torch.einsum("ji,iab->jab", p, R)
    T[:, n + 1 : -m, n + 1 : -m] -= h * torch.einsum("ji,iab->jab", p, S)
    torch.linalg.cholesky(T[:, -m:, -m:])
    response = -torch.linalg.solve(T[:, -m:, -m:], T[:, -m:, :-m])
    C = T[:, :-m, :-m] + T[:, :-m, -m:] @ response
    C = (C + C.mT) * 0.5
    G = -C[:, -d:, -d:]
    torch.linalg.cholesky(G)
    return Backup(p, C[:, :-d, :-d], C[:, -d:, :-d], G, response)


def _solve(a, b, G, tol):
    """Maximize a concave function of test weights. Verify the primal-dual gap."""
    n = len(a)

    def eval_at(w):
        v = np.linalg.solve(np.einsum("j,jab->ab", w, G), w @ b)
        f = a - b @ v + 0.5 * np.einsum("a,jab,b->j", v, G, v)
        return v, f

    def loss(w):
        _, f = eval_at(w)
        return -(w @ f), -f

    if n == 1:
        w = np.ones(1)
    elif n == 2:
        from scipy.optimize import brentq

        def slope(t):
            f = eval_at(np.array([1 - t, t]))[1]
            return f[1] - f[0]

        t = (
            0.0
            if slope(0) <= 0
            else (1.0 if slope(1) >= 0 else brentq(slope, 0, 1, xtol=1e-15))
        )
        w = np.array([1.0 - t, t])
    else:
        sol = minimize(
            loss,
            np.full(n, 1 / n),
            jac=True,
            method="SLSQP",
            bounds=[(0.0, 1.0)] * n,
            constraints=[
                {
                    "type": "eq",
                    "fun": lambda w: w.sum() - 1,
                    "jac": lambda w: np.ones(n),
                }
            ],
            options={"ftol": 1e-14, "maxiter": 200},
        )
        w = sol.x.clip(0.0, 1.0)
        w /= w.sum()
        # Refine the active face using the Hessian of the dual. A
        # degenerate face still requires a passing gap check below.
        for _ in range(8):
            v, f = eval_at(w)
            if f.max() - w @ f <= tol:
                break
            ids = np.flatnonzero(w > 1e-12)
            if len(ids) < 2:
                break
            L = G[ids] @ v - b[ids]
            J = L[1:] - L[0]
            M = J @ np.linalg.solve(np.einsum("i,iab->ab", w, G), J.T)
            d = np.linalg.lstsq(M, f[ids[1:]] - f[ids[0]], rcond=1e-12)[0]
            w[ids] += np.r_[-d.sum(), d]
            w = w.clip(0.0, 1.0)
            w /= w.sum()
    v, f = eval_at(w)
    gap = f.max() - w @ f
    if not np.isfinite(np.r_[v, f, w, gap]).all() or abs(gap) > tol:
        raise ArithmeticError(f"Unresolved finite family gap {gap}")
    return v, w


@dataclass(frozen=True)
class Backup:
    prior: torch.Tensor
    D: torch.Tensor
    B: torch.Tensor
    G: torch.Tensor
    response: torch.Tensor

    def combine(self, w):
        """Build any number of parent tests. The weights remain differentiable."""
        _simplex(w, len(self.prior))
        D, B, G = (torch.einsum("ij,jab->iab", w, a) for a in (self.D, self.B, self.G))
        H = D + B.mT @ torch.linalg.solve(G, B)
        return Family(w @ self.prior, (H + H.mT) / 2)

    def pure(self, x, y, *, tol=1.0e-9):
        """Optimal finite loss with envelope gradient. Command for execution only."""
        if (
            not 0 < tol < float("inf")
            or x.size(-1) + 1 != self.D.size(-1)
            or y.size(-1) != self.prior.size(1)
            or not all(
                a.dtype == torch.double and torch.isfinite(a).all() for a in (x, y)
            )
        ):
            raise ValueError("Invalid branch data")
        s = state(x)
        a = y @ self.prior.T - 0.5 * torch.einsum("...i,jik,...k->...j", s, self.D, s)
        b = torch.einsum("jik,...k->...ji", self.B, s).expand(*a.shape, -1)
        with torch.no_grad():
            G = self.G.numpy(force=True)
            rows = [
                _solve(u, h, G, tol)
                for u, h in zip(
                    a.reshape(-1, len(G)).numpy(force=True),
                    b.reshape(-1, *b.shape[-2:]).numpy(force=True),
                    strict=True,
                )
            ]
            v, w = (
                s.new_tensor(np.stack(data)).reshape(*a.shape[:-1], -1)
                for data in zip(*rows, strict=True)
            )
        f = (
            a
            - (b * v.unsqueeze(-2)).sum(-1)
            + 0.5 * torch.einsum("...i,jik,...k->...j", v, self.G, v)
        )
        value = (w * f).sum(-1)
        return value + (f.amax(-1) - value).detach(), v
