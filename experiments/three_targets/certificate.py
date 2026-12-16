"""Exact, solver-independent saddle checks from the two candidate P2 matrices."""

import json
import sys
from pathlib import Path

import sympy as sp

here = Path(__file__).resolve().parents[2] / "results/simultaneous/three-targets"
Q = sp.Rational
k = 10
dt = Q(1, k)
b = sp.Matrix([dt**2 * (k - i - Q(1, 2)) for i in range(k)])
C1 = b * b.T + dt * sp.eye(k) / 40
C2 = b * b.T + dt * sp.eye(k) / 10


def plan(start, weight):
    tail = b.copy()
    for j in range(start):
        tail[j] = 0
    return tail / (weight * dt + tail.dot(tail))


def certify(item):
    lag = item["lag"]
    s = item["first_move_zero_based"]
    u, v = plan(s, Q(1, 40)), plan(s + lag, Q(1, 10))
    # Keep free entries near their numerical values. Solve all linear identities
    # in rational arithmetic, then verify strict definiteness independently.
    ids = [(i, j) for i in range(k) for j in range(i + 1 - lag)]
    x = sp.symbols(f"x:{len(ids)}")
    F = sp.zeros(k)
    for ix, t in zip(ids, x):
        F[ix] = t
    eq = list(F * u - v) + list(C1 * u - b - F.T * (C2 * v - b))
    sol = next(iter(sp.linsolve(eq, x)))
    sub = {t: Q(str(round(item["F"][i][j], 9))) for t, (i, j) in zip(x, ids)}
    F = F.subs({t: y.subs(sub) for t, y in zip(x, sol)})
    assert F * u == v and C1 * u - b == F.T * (C2 * v - b)
    assert all(F[i, j] == 0 for i in range(k) for j in range(k) if j > i - lag)
    M = C1 - F.T * C2 * F
    minors = [M[:j, :j].det() for j in range(1, k + 1)]
    assert all(t > 0 for t in minors)
    value = u.dot(C1 * u) - 2 * b.dot(u) - v.dot(C2 * v) + 2 * b.dot(v)
    assert abs(float(value) - item["upper"]) < 1e-14
    print(
        "lag",
        lag,
        "disclose",
        s,
        "value",
        value,
        float(value),
        "all leading minors positive",
    )
    return {
        "lag": lag,
        "value": str(value),
        "leading_minors": list(map(str, minors)),
        "F": [[str(q) for q in row] for row in F.tolist()],
    }


if __name__ == "__main__":
    source = Path(sys.argv[1]) if len(sys.argv) > 1 else here
    checked = [certify(z) for z in json.loads((source / "references.json").read_text())]
    if source.resolve() == here:
        assert checked == json.loads((here / "exact.json").read_text())
    else:
        (source / "exact.json").write_text(json.dumps(checked, indent=2) + "\n")
