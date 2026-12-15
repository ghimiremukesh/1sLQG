"""Causal coordinates and Newton refinement of deterministic P2 security."""

import numpy as np
from scipy.linalg import block_diag

from .security import HistoryPolicy, SequenceGame


def _scaling(H, n):
    """Preserve completed histories under lower-triangular whitening."""
    m = len(H) - n - 1

    def factor(block):
        return np.linalg.cholesky(block[::-1, ::-1])[::-1, ::-1].T

    right = np.eye(n + 1)
    try:
        U = factor(H[:n, :n])
        V = np.tril(np.linalg.inv(factor(-H[n:-1, n:-1])))
        center = np.linalg.solve(H[:-1, :-1], -H[:-1, -1])
    except np.linalg.LinAlgError:
        return np.eye(m), right, np.zeros(m)
    right[1:, 1:] = U
    right[1:, 0] = -U @ center[:n]
    return V, right, center[n:]


def causal_game(game, seq, kind=-1):
    """Use U=Z+D V, with D induced by a complete-information P1 gain.

    Both players can reconstruct past Z from the completed physical moves.
    The curvature test in the new coordinates must pass for *every* type.
    """
    k, du, dv = seq.steps, seq.du, seq.dv
    n, m = k * du, k * dv
    A, U, V, R, S, Q = (
        np.asarray(getattr(game, name)) for name in ("A", "B1", "B2", "R", "S", "Q")
    )
    P = Q[kind]
    B = np.c_[U, V]
    cost = game.cfg.tau * block_diag(R[kind], -S[kind])
    gains = []
    for _ in range(k):
        H = cost + B.T @ P @ B
        np.linalg.cholesky(H[:du, :du])
        np.linalg.cholesky(-H[du:, du:])
        F = B.T @ P @ A
        gain = -np.linalg.solve(H, F)
        gains.append(gain[:du])
        P = A.T @ P @ A + F.T @ gain
        P = (P + P.T) / 2
    # State perturbation due to V alone. The physical initial state is fixed.
    X = np.zeros((len(A), m))
    rows = []
    for t, G in enumerate(reversed(gains)):
        rows.append(G @ X)
        X = A @ X + U @ rows[-1]
        X[:, t * dv : (t + 1) * dv] += V
    D = np.vstack(rows)
    T = np.eye(n + m + 1)
    T[:n, n:-1] = D
    J = T.T @ seq.matrix @ T
    J = (J + J.transpose(0, 2, 1)) / 2
    np.linalg.cholesky(-J[:, n:-1, n:-1])
    return SequenceGame(J, k, du, dv), D


def physical_policy(policy, D):
    """Solve V=b+L(U-DV). The inverse is unit lower triangular."""
    k, dv, _, du = policy.gain.shape
    n, m = k * du, k * dv
    if D.shape != (n, m) or np.any(
        D[np.arange(n)[:, None] // du <= np.arange(m) // dv]
    ):
        raise ValueError("The change of variables must use only past P2 moves")
    L = policy.gain.reshape(m, n)
    J = np.linalg.solve(np.eye(m) + L @ D, np.c_[L, policy.offset.ravel()])
    J[:, :n] *= np.arange(m)[:, None] // dv > np.arange(n) // du
    return HistoryPolicy(J[:, -1].reshape(k, dv), J[:, :n].reshape(k, dv, k, du))


def _derivatives(z, mu, A, B, C, p, row, col, *, value_only=False):
    """Security plus a log determinant barrier, gradient and negative Hessian.

    For F=B-C L the minimized matrix is A+L'F+B'L. P below is the
    padded inverse control block. The response derivative for a change X
    of L is -P (X' F y + F' X y), where y is the augmented minimizer.
    """
    n = A.shape[1] - 1
    L = np.zeros(B.shape[1:])
    L[row, col] = z
    F = B - C @ L
    D = A + L.T @ F + B.transpose(0, 2, 1) @ L
    D = (D + D.transpose(0, 2, 1)) / 2
    d = D[:, :n, :n]
    chol = np.linalg.cholesky(d)
    u = np.linalg.solve(d, -D[:, :n, n:])
    sec = (D[:, n, n] + (D[:, n:, :n] @ u).ravel()) * 0.5
    val = p @ (sec + mu * 2 * np.log(np.diagonal(chol, axis1=1, axis2=2)).sum(1))
    if value_only:
        return val

    G = np.zeros_like(z)
    h = np.zeros((len(z), len(z)))
    for pi, fi, ci, di, ui in zip(p, F, C, d, u, strict=True):
        P = np.zeros((n + 1, n + 1))
        P[:n, :n] = np.linalg.inv(di)
        y = np.r_[ui.ravel(), 1.0]
        a = fi @ y
        fp = fi @ P
        G += pi * (np.outer(a, y) + 2 * mu * fp)[row, col]
        Y = np.eye(n + 1)[col] * a[row, None] + fi[row] * y[col, None]
        # Select only strictly causal gains and intercepts from the full
        # Kronecker products. Avoid materializing the unrestricted Hessian.
        cross = fp[np.ix_(row, col)]
        h += pi * (
            ci[np.ix_(row, row)] * (np.outer(y, y) + 2 * mu * P)[np.ix_(col, col)]
            + (Y @ P) @ Y.T
            + 2
            * mu
            * ((fp @ fi.T)[np.ix_(row, row)] * P[np.ix_(col, col)] + cross * cross.T)
        )
    return val, G, (h + h.T) / 2


def newton_policy(seq, prior, *, active=None, callback=None):
    """Damped Newton on the one-action tree. Report security without the barrier.

    Optionally restrict feedback to selected input/output axes while keeping
    all intercepts. Dense Hessian storage is quadratic in the free coefficients.
    """
    p = seq._prior(prior)
    k = seq.steps
    n, m = k * seq.du, k * seq.dv
    np.linalg.cholesky(seq.matrix[:, :n, :n])
    np.linalg.cholesky(-seq.matrix[:, n:-1, n:-1])
    left, right, shift = _scaling(np.tensordot(p, seq.matrix, axes=1), n)
    inv = np.linalg.inv(right)
    T = block_diag(inv[1:, 1:], left, 1.0)
    T[:n, -1] = inv[1:, 0]
    T[n:-1, -1] = shift
    W = T.T @ seq.matrix @ T
    inds = np.r_[0:n, -1]
    A = W[:, inds][:, :, inds]
    B = W[:, n:-1][:, :, inds]
    C = -W[:, n:-1, n:-1]
    mask = np.arange(m)[:, None] // seq.dv > np.arange(n + 1) // seq.du
    if active is not None:
        mask &= np.isin(np.arange(m)[:, None] % seq.dv, active) & np.isin(
            np.arange(n + 1) % seq.du, active
        )
    mask[:, -1] = True
    row, col = np.where(mask)
    args = (A, B, C, p, row, col)

    def unpack(z):
        L = np.zeros((m, n + 1))
        L[row, col] = z
        L = left @ L[:, np.r_[-1, 0:n]] @ right
        L[:, 0] += shift
        return HistoryPolicy(
            L[:, 0].reshape(k, seq.dv), L[:, 1:].reshape(k, seq.dv, k, seq.du)
        )

    z = np.zeros(len(row))
    if callback is not None:
        callback(unpack(z))
    for mu in 10.0 ** np.arange(-2, -10, -1):
        for _ in range(50):
            v, g, h = _derivatives(z, mu, *args)
            delta = np.linalg.solve(h, g)
            if delta @ g < max(1e-15, mu * 1e-7):
                break
            step = 1.0
            while step > 1e-10:
                try:
                    if _derivatives(
                        z + step * delta, mu, *args, value_only=True
                    ) >= v + step * 0.01 * (g @ delta):
                        break
                except np.linalg.LinAlgError:
                    pass
                step *= 0.5
            else:
                raise ArithmeticError(
                    "Newton line search did not find an interior step"
                )
            z += step * delta
            if callback is not None:
                callback(unpack(z))
        else:
            raise ArithmeticError("Newton iteration limit")
    return unpack(z)
