"""A simultaneous LQ game in which every deterministic P2 is exploitable."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import sympy as sp

from oslqg_bench.lq.atomic import mix
from oslqg_bench.lq.security import SequenceGame


def game():
    # x4=(u3,v3,u2,v2,u1,v1,u0,v0); no time-varying coefficients.
    Q = np.zeros((2, 8, 8))
    q = np.zeros((2, 8))
    for i, t in enumerate((-1, 1)):
        Q[i, 2, 5] = Q[i, 5, 2] = -2 * t
        Q[i, 5, 5] = 3
        q[i, [6, 5, 1]] = [t, t, 2 * t]
    return SimpleNamespace(
        cfg=SimpleNamespace(K=4, tau=1.0),
        A=np.eye(8, k=-2),
        B1=np.eye(8)[:, 0:1],
        B2=np.eye(8)[:, 1:2],
        R=np.ones((2, 1, 1)) * 2,
        S=np.ones((2, 1, 1)) * 2,
        Q=Q,
        q=q,
        c=-np.ones(2),
    )


def continuation(actions):
    """Optimal common tracking coefficient and type guarantees after a=v1."""
    a = np.asarray(actions, dtype=float)
    slope = a.copy()
    mask = np.abs(a) > 1
    slope[mask] = 1 / a[mask]
    base = np.minimum(0.5 * a * a - 1, -0.5 * a * a)
    return slope, base[:, None] + a[:, None] * np.array([-1.0, 1.0])


def response(u, v, random):
    """P2 acts before the current u. Lists contain completed scalar moves."""
    if len(u) != len(v) or len(u) >= 4:
        raise ValueError("Expected equal completed prefixes")
    if len(u) in (0, 2):
        return 0.0
    if len(u) == 1:
        actions = np.array([-1.0, 1.0])
        _, b = continuation(actions)
        # The public opening's type-dependent contribution is carried in z.
        split = mix(b, [u[0], -u[0]])
        return float(actions[random.choice(split.indices, p=split.probabilities)])
    return float(continuation([v[1]])[0][0] * u[2])


def informed(kind, u, v):
    """The informed player pools for |v1|<=1 and separates otherwise."""
    if len(u) != len(v) or len(u) >= 4:
        raise ValueError("Expected equal completed prefixes")
    if len(u) == 2 and abs(v[1]) > 1:
        return (2 * kind - 1) * v[1]
    return 0.0


def proof():
    """Verify identities against the actual condensed LQ matrices, exactly."""
    g = game()
    seq = SequenceGame.condense(g, np.zeros(8))
    u, b, y, d, c, a, e, w = sp.symbols("u b y d c a e w", real=True)
    controls = sp.Matrix([u, b, y, d, c, a, e, w, 1])
    for i, t in enumerate((-1, 1)):
        H = sp.Matrix(seq.matrix[i].astype(int))
        if not np.array_equal(np.asarray(H, dtype=float), seq.matrix[i]):
            raise ArithmeticError("Nonintegral coefficients")
        cost = (controls.T * H * controls)[0] / 2
        expr = (
            u**2
            + t * u
            + b**2
            + (y - t * a) ** 2
            + d**2
            - c**2
            - a**2 / 2
            - e**2
            - (w - t) ** 2
            + t * a
        )
        if sp.expand(cost - expr) != 0:
            raise ArithmeticError("Game mismatch")
        # At both atoms v3=a*u2 cancels all possible deviations in u2.
        for action in (-1, 1):
            value = cost.subs({a: action, w: action * y, c: 0, e: 0})
            if (
                sp.expand(value - (u**2 + t * (u + action) + b**2 + d**2 - sp.S.Half))
                != 0
            ):
                raise ArithmeticError("Security mismatch")
        # Strict complete-information saddles by backward elimination.
        for j in reversed(range(4)):
            indices = [j, 4 + j]
            C = H.extract(indices, indices)
            if C[0, 0] <= 0 or C[1, 1] >= 0:
                raise ArithmeticError("Stage saddle failed")
            H -= H[:, indices] * C.inv() * H[indices, :]
    # Deterministic P2: at zero opening pool if |a|<=9/10.
    # Otherwise type sign(a) opens at -sign(a)/2, the other stays at zero.
    threshold = sp.Rational(9, 10)
    pool = -1 + threshold**2 / 2
    separate = (sp.Rational(1, 4) - threshold - threshold**2 / 2) / 2
    pure = max(pool, separate)
    if pure >= -sp.S.Half:
        raise ArithmeticError("No separation")
    return {
        "pure_upper": str(pure),
        "mixed_value": "-1/2",
        "separation_at_least": str(-sp.S.Half - pure),
    }


def verify():
    rows = []
    for first in (-2.0, -1.0, -0.7, 0.0, 0.35, 1.0, 2.0):
        # The menu deliberately contains dominated and redundant actions.
        actions = np.array([-3.0, -1.0, -0.45, 0.0, 0.1, 1.0, 2.0])
        _, b = continuation(actions)
        z = np.array([first, -first])
        split = mix(b, z)
        w = split.probabilities
        support = actions[split.indices]
        np.testing.assert_allclose(w @ support, -np.clip(first, -1.0, 1.0), atol=1e-12)
        np.testing.assert_allclose(w @ split.duals, z, atol=1e-12)
        np.testing.assert_allclose(
            split.value, 0.5 + max(0, abs(first) - 1), atol=1e-12
        )
        rows.append(
            {
                "opening": first,
                "support": support.tolist(),
                "probabilities": w.tolist(),
                "dual_value": split.value,
            }
        )
    return {**proof(), "examples": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = verify()
    if args.output:
        with args.output.open("x") as stream:
            json.dump(report, stream, indent=2, allow_nan=False)
    print(report)
