from itertools import product

import numpy as np
import pytest

from experiments.two_atom import continuation, game, informed, response, verify
from oslqg_bench.lq.atomic import mix


def payoff(kind, U, V):
    g = game()
    x = np.zeros(8)
    for u, v in zip(U, V, strict=True):
        x = g.A @ x + g.B1[:, 0] * u + g.B2[:, 0] * v
    return U @ U - V @ V + x @ g.Q[kind] @ x / 2 + x @ g.q[kind] + g.c[kind]


def test_general_dual_mixture():
    rng = np.random.default_rng(4)
    for m in [2, 3, 5]:
        b = rng.normal(size=(17, m))
        z = rng.normal(size=m)
        r = mix(b, z)
        assert len(r.indices) <= m
        np.testing.assert_allclose(r.probabilities @ r.duals, z, atol=1e-12)
        np.testing.assert_allclose((r.duals - b[r.indices]).max(1), r.value, atol=1e-12)
    assert verify()["pure_upper"] == "-211/400"


def test_mixed_policy_against_contingent_controls():
    rng = np.random.default_rng(32)

    class Draw:
        def __init__(self, j):
            self.j = j

        def choice(self, indices, p):
            self.weight = p[list(indices).index(self.j)] if self.j in indices else 0.0
            return self.j

    for t, x in product([0, 1], [-3.0, -1.0, -0.8, 0.0, 0.1, 0.999, 1.0, 2.0]):
        costs = 0.0
        for j in [0, 1]:
            draw = Draw(j)
            U = np.r_[x, rng.normal(size=3)]
            V = []
            for k in range(4):
                V.append(response(U[:k], V, draw))
            costs += draw.weight * payoff(t, U, np.array(V))
        assert costs >= -0.5 - 1e-12


def test_informed_strategy_against_arbitrary_draws_and_responses():
    rng = np.random.default_rng(34)
    for a in np.r_[np.linspace(-4, 4, 65), np.nextafter(1.0, 2.0)]:
        outcomes = []
        # v3 can depend on u2, but is shared whenever u2 is identical.
        z0, z1 = rng.normal(size=2)
        for kind in range(2):
            V = np.array([0.0, a, 0.0, 0.0])
            U = []
            for k in range(4):
                U.append(informed(kind, U, V[:k]))
            V[3] = z0 + z1 * U[2]
            outcomes.append(payoff(kind, np.array(U), V))
        assert np.mean(outcomes) <= -0.5 + 1e-12


def test_off_support_continuations():
    for a in np.linspace(-3, 3, 49):
        slope, values = continuation([a])
        for kind in range(2):
            y = 0 if abs(a) <= 1 else (2 * kind - 1) * a

            def evaluate(t, a=a, kind=kind, s=slope[0]):
                return payoff(
                    kind, np.array([0.0, 0.0, t, 0.0]), np.array([0.0, a, 0.0, s * t])
                )

            assert evaluate(y) == pytest.approx(values[0, kind])
            assert evaluate(y + 1.4) >= evaluate(y) - 1e-12
