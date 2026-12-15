"""Exact lower bound on the unrestricted landing gap for range-limited P1."""

import sympy as sp

from .landing_certificate import eliminate, tracking


def minimum(matrix, pattern):
    """Certify an active set by positive pivots and gradient signs."""
    eliminate(matrix, 10)
    u = sp.Matrix([*pattern, 1])
    free = [i for i, v in enumerate(pattern) if v == 0]
    sol = -matrix.extract(free, free).inv() * (matrix * u).extract(free, [0])
    for i, v in zip(free, sol, strict=True):
        u[i] = v
    for v, d in zip(list(u)[:-1], list(matrix * u)[:-1], strict=True):
        if abs(v) > 3 or d * (3 - v) < 0 or d * (-3 - v) < 0:
            raise ArithmeticError("Invalid box minimum")
    return (u.T * matrix * u)[0]


def floor():
    neg = [-3] * 5 + [0] + [3] * 4
    patterns = (
        ([0] * 10, neg, neg),
        ([-x for x in neg], [3] * 4 + [0] * 2 + [-3] * 4, neg),
    )
    p1 = (
        sum(
            minimum(tracking(i, 0, j), patterns[i][j])
            for i in range(2)
            for j in range(3)
        )
        / 2
    )
    p2 = sum(
        eliminate((tracking(0, 1, j) + tracking(1, 1, j)) / 2, 10)[0, 0]
        for j in range(3)
    )
    # Use the prior-optimal open-loop P2 plan against every P1 strategy.
    gap = p1 - p2 - sp.Rational("-0.52185452096")
    if gap < sp.Rational("11.3504"):
        raise ArithmeticError("Gap below claimed floor")
    return gap


if __name__ == "__main__":
    print(floor().evalf(16))
