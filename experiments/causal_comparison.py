"""Independent full-sequence check of the common causal P2 condition.

Only the stage certificates use exact arithmetic. The dense identities
and eigenvalues are numerical cross-checks. No P2 policy is fitted.
"""

import json
from dataclasses import dataclass

import numpy as np
from scipy.linalg import block_diag

from .saddle_certificate import GAMES, bracket, enclose, problem


def _np(x):
    return np.asarray(x, dtype=float)


def endpoint(a, b, k):
    return np.hstack([np.linalg.matrix_power(a, k - j - 1) @ b for j in range(k)])


@dataclass
class Comparison:
    D: np.ndarray
    residual: np.ndarray
    form: np.ndarray
    upper: np.ndarray
    typewise: list
    moves: int
    nu: int
    nv: int


def construct(game):
    A, U, V = map(_np, (game.A, game.B1, game.B2))
    n, m, d = len(A), U.shape[1], V.shape[1]
    k, dt = game.cfg.K, float(game.cfg.tau)
    B = np.c_[U, V]
    Q = _np(bracket(game.Q)[1])
    R = _np(bracket(game.R)[1])
    S = _np(bracket(game.S)[0])
    eye = np.eye(k)
    T = np.c_[endpoint(A, U, k), endpoint(A, V, k)]

    def full(q, r, s):
        return dt * block_diag(np.kron(eye, r), -np.kron(eye, s)) + T.T @ q @ T

    upper = full(Q, R, S)
    typewise = [
        full(_np(q), _np(r), _np(s))
        for q, r, s in zip(game.Q, game.R, game.S, strict=True)
    ]
    P = Q
    gains = []
    vv = []
    for _ in range(k):
        H = dt * block_diag(R, -S) + B.T @ P @ B
        np.linalg.cholesky(H[:m, :m])
        np.linalg.cholesky(-H[m:, m:])
        F = B.T @ P @ A
        K = -np.linalg.solve(H, F)
        P = A.T @ P @ A + F.T @ K
        P = (P + P.T) * 0.5
        gains.append(K)
        vv.append(H[m:, m:])
    X = np.zeros((n, k * d))
    D = np.empty((k * m, k * d))
    L = np.eye(k * d)
    for j, K in enumerate(reversed(gains)):
        u = slice(j * m, (j + 1) * m)
        v = slice(j * d, (j + 1) * d)
        D[u] = K[:m] @ X
        L[v] -= K[m:] @ X
        X = A @ X + U @ D[u]
        X[:, v] += V
    form = L.T @ block_diag(*reversed(vv)) @ L
    return Comparison(D, L, form, upper, typewise, k, m, d)


def check(name):
    game, _, _ = problem(name)
    steps = enclose(game)
    c = construct(game)
    eye = np.eye(c.nv * c.moves)
    F = np.vstack((c.D, eye))
    for j in range(c.moves):
        if (
            c.D[j * c.nu : (j + 1) * c.nu, j * c.nv :].any()
            or (c.residual - eye)[j * c.nv : (j + 1) * c.nv, j * c.nv :].any()
        ):
            raise ArithmeticError("Violation of strict causality")
    dense = F.T @ c.upper @ F
    error = float(np.max(abs(dense - c.form)))
    np.testing.assert_allclose(dense, c.form, atol=1e-8, rtol=1e-9)

    def largest(M):
        return float(np.linalg.eigvalsh((M + M.T) / 2)[-1])

    curvatures = [largest(F.T @ M @ F) for M in c.typewise]
    if max(curvatures + [largest(dense)]) >= 0:
        raise ArithmeticError("Insufficient numerical separation")
    return {
        "moves": c.moves,
        "margin_v_exact_floor_1e6": int(min(z.v for z in steps) * 10**6),
        "D_zero_max_eigenvalues": [
            largest(M[c.nu * c.moves :, c.nu * c.moves :]) for M in c.typewise
        ],
        "D_common_max_eigenvalues": curvatures,
        "upper_max_eigenvalue": largest(dense),
        "identity_error": error,
    }


if __name__ == "__main__":
    print(json.dumps({name: check(name) for name in GAMES}, indent=2, allow_nan=False))
