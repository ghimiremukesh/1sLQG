"""Uniform strict saddle checks for every belief tree on a fixed LQ grid.

Treat the stored doubles as exact dyadic rationals. Round the two state
curvatures outward in Loewner order after each exact Schur complement.
"""

import json
from dataclasses import dataclass

import numpy as np
import sympy as sp

from .fit_security import problem

GAMES = (
    "hexner",
    "landing",
    "navigation",
    "cartpole",
    "manipulation",
    "flight-bullet",
    "flight-landing",
)
SCALE = 10**15


def matrix(data):
    raw = np.asarray(data, dtype=float)
    if raw.ndim != 2 or not np.isfinite(raw).all():
        raise ValueError("Expected a finite matrix")
    return sp.Matrix(
        raw.shape[0], raw.shape[1], [sp.Rational(float(x)) for x in raw.flat]
    )


def bracket(matrices):
    """Take diagonal extrema only when all off-diagonal entries agree."""
    family = [matrix(a) for a in matrices]
    base = family[0]
    if not base.is_symmetric() or any(not (a - base).is_diagonal() for a in family):
        raise ValueError("Expected a symmetric family with common off-diagonals")

    def endpoint(op):
        M = base.copy()
        for j in range(M.rows):
            M[j, j] = op(a[j, j] for a in family)
        return M

    return endpoint(min), endpoint(max)


def outward(P, sign):
    """Keep fifteen decimal places plus an exact row-sum cushion."""
    if sign not in (-1, 1) or not P.is_symmetric():
        raise ValueError("Invalid symmetric rounding problem")

    def nearest(x):
        return sp.Rational((2 * SCALE * x.p + x.q) // (2 * x.q), SCALE)

    M = P.applyfunc(nearest)
    return M + sign * sp.Rational(P.rows, 2 * SCALE) * sp.eye(P.rows)


def margin(M):
    """Exact lower bound on the smallest eigenvalue of a symmetric matrix."""
    return min(2 * M[j, j] - sum(abs(v) for v in M.row(j)) for j in range(M.rows))


@dataclass
class Step:
    lower: sp.Matrix
    upper: sp.Matrix
    u: sp.Rational
    v: sp.Rational
    norm_bound: sp.Rational


def enclose(game):
    A, U, V = map(matrix, (game.A, game.B1, game.B2))
    B = U.row_join(V)
    dt = sp.Rational(float(game.cfg.tau))
    m = U.cols
    lo, hi = bracket(game.Q)
    R0, R1 = bracket(game.R)
    S0, S1 = bracket(game.S)
    low = dt * sp.diag(R0, -S1)
    high = dt * sp.diag(R1, -S0)
    steps = []
    for remaining in range(1, game.cfg.K + 1):
        Hlo = low + B.T * lo * B
        Hhi = high + B.T * hi * B
        u, v = margin(Hlo[:m, :m]), margin(-Hhi[m:, m:])
        if min(u, v) <= 0:
            raise ArithmeticError(
                f"Uniform saddle test inconclusive at {remaining} moves remaining"
            )
        norm = max(-margin(Hlo), -margin(-Hhi))

        def update(P, H, sign):
            F = B.T * P * A
            return outward(A.T * P * A - F.T * H.inv(method="DM") * F, sign)

        lo, hi = update(lo, Hlo, -1), update(hi, Hhi, 1)
        steps.append(Step(lo, hi, u, v, norm))
    return steps


def summary(name):
    g, _, _ = problem(name)
    steps = enclose(g)

    def floor(x):
        return int(x * 10**6) / 10**6

    return {
        "moves": len(steps),
        "u_margin_lower": floor(min(step.u for step in steps)),
        "v_margin_lower": floor(min(step.v for step in steps)),
        "condition_upper": int(
            sp.ceiling(max(step.norm_bound / min(step.u, step.v) for step in steps))
        ),
    }


if __name__ == "__main__":
    print(json.dumps({name: summary(name) for name in GAMES}, indent=2))
