"""Exact separation between globally affine and switching P2 in nominal landing."""

import argparse
import json
from pathlib import Path

import numpy as np
import sympy as sp

from oslqg_bench.lq.security import HistoryPolicy

DEFAULT = (
    Path(__file__).resolve().parents[1]
    / "results/simultaneous/security/landing-switch.json"
)
SCALE = 10**9
THRESHOLD = 9


def read(path=DEFAULT):
    def matrix(a, shape):
        M = sp.Matrix(a)
        if M.shape != shape or not all(x.is_Integer for x in M):
            raise ValueError("Expected integer coefficient numerators")
        return M / SCALE

    raw = json.loads(Path(path).read_text())
    if len(raw["rows"]) != 2:
        raise ValueError("Expected two pieces")
    rows = [matrix(a, (30, 31)) for a in raw["rows"]]
    if rows[0][:3, :] != rows[1][:3, :]:
        raise ValueError("The first control must agree before observing P1")
    for L in rows:
        for t in range(10):
            if any(L[3 * t : 3 * t + 3, 1 + 3 * t :]):
                raise ValueError("Noncausal P2 coefficient")
    coords = matrix(raw["coords"], (4, 2))
    basis = sp.ones(4, 1).row_join(coords)
    early = basis[:, :2] * matrix(raw["early"], (2, 21))
    late = basis * matrix(raw["late"], (3, 3))
    paths = early.row_join(late).row_join(matrix(raw["tails"], (4, 6)))
    return rows, paths, basis


class SwitchingPolicy:
    """Use the common first action and then the actual first horizontal input."""

    def __init__(self, path=DEFAULT):
        rows, _, _ = read(path)
        self.pieces = []
        for row in rows:
            a = np.array(row, dtype=float)
            self.pieces.append(
                HistoryPolicy(a[:, 0].reshape(10, 3), a[:, 1:].reshape(10, 3, 10, 3))
            )

    def action(self, history):
        side = int(bool(len(history)) and history[0][0] > THRESHOLD)
        return self.pieces[side].action(history)


def eliminate(M, k):
    """Positive exact pivots certify convexity in the variables eliminated."""
    for _ in range(k):
        if M[0, 0] <= 0:
            raise ArithmeticError("Nonpositive pivot in response problem")
        M = M[1:, 1:] - M[1:, :1] * M[:1, 1:] / M[0, 0]
    return M


def tracking(kind, player, axis):
    """One drone and axis, ten held accelerations followed by a constant."""
    # The effective running coefficient is tau times the effort weight / 2.
    effort = sp.Rational(((50, 25, 50), (20, 40, 20))[player][axis], 40000)
    weight = ((1, 20, 20), (20, 1, 20))[kind][axis]
    start = (2 * player - 1, 0, 1)[axis]
    target = (2 * kind - 1, 2 * kind - 1, 0)[axis]
    pos = sp.Matrix(
        [sp.Rational(19 - 2 * t, 200) for t in range(10)] + [start - target]
    )
    vel = sp.Matrix([sp.Rational(1, 10)] * 10 + [0])
    return sp.diag(*([effort] * 10), 0) + weight * pos * pos.T + 20 * vel * vel.T


def affine_upper(paths, basis):
    """Enlarge the affine decisions on four equal-mass paths, then maximize."""
    upper = 0
    for axis in range(3):
        M = sp.zeros(23)
        for j in range(4):
            kind = j // 2
            u = sp.Matrix([paths[j, 3 * t + axis] for t in range(10)] + [1])
            # With moves numbered from zero, v_0 is constant. v_1,...,v_7
            # are affine in the first scalar. v_8 can use both scalars.
            # Allow an arbitrary last decision for each of the four paths.
            X = sp.zeros(11, 23)
            X[0, 0] = 1
            for t in range(1, 8):
                X[t, t] = 1
                X[t, t + 7] = basis[j, 1]
            X[8, 15:18] = basis[j, :]
            X[9, 18 + j] = 1
            X[10, 22] = 1
            M += X.T * tracking(kind, 1, axis) * X / 4
            upper += (u.T * tracking(kind, 0, axis) * u)[0] / 4
        upper -= eliminate(M, 22)[0, 0]
    return upper


def reduced_cost(kind, L):
    """Minimize over all controls except the first horizontal input."""
    M = sp.zeros(31)
    for axis in range(3):
        indices = [3 * t + axis for t in range(10)]
        U = sp.eye(31).extract([*indices, 30], range(31))
        V = L.extract(indices, [*range(1, 31), 0]).col_join(sp.eye(31)[30, :])
        M += U.T * tracking(kind, 0, axis) * U - V.T * tracking(kind, 1, axis) * V
    order = [*range(1, 30), 0, 30]
    return eliminate(M.extract(order, order), 29)


def piece_response(kind, L, side):
    """Compute the infimum on a half-space, including its boundary limit."""
    S = reduced_cost(kind, L)
    if S[0, 0] <= 0:
        raise ArithmeticError("Expected strictly convex scalar response")
    t = -S[0, 1] / S[0, 0]
    a = min(t, THRESHOLD) if side == 0 else max(t, THRESHOLD)
    return S[0, 0] * a * a + 2 * S[0, 1] * a + S[1, 1]


def verify(path=DEFAULT):
    rows, paths, basis = read(path)
    upper = affine_upper(paths, basis)
    costs = [[piece_response(i, L, h) for h, L in enumerate(rows)] for i in range(2)]
    security = sum(map(min, costs)) / 2
    if not (
        upper < sp.Rational(-5234969, 10**7)
        and security > sp.Rational(-5225762, 10**7)
        and security - upper > sp.Rational(92, 100000)
    ):
        raise ArithmeticError("The exact separation failed")
    return {
        "affine_upper": float(upper),
        "switch_security": float(security),
        "improvement_lower": float(security - upper),
        "piece_infima": [list(map(float, row)) for row in costs],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--certificate", type=Path, default=DEFAULT)
    print(json.dumps(verify(parser.parse_args().certificate), indent=2))
