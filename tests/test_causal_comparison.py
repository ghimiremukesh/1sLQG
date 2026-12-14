"""Game primitives, independent payoff expansion and causal Jensen checks."""

import numpy as np
import pytest

from experiments.causal_comparison import construct
from experiments.saddle_certificate import GAMES, problem


@pytest.mark.parametrize("name", GAMES)
def test_shared_change_of_controls(name):
    game, *_ = problem(name)
    c = construct(game)
    rng = np.random.default_rng(173)
    a, b = c.nu * c.moves, c.nv * c.moves
    F = np.vstack([c.D, np.eye(b)])
    np.testing.assert_allclose(F.T @ c.upper @ F, c.form, atol=1e-8, rtol=1e-9)
    u_idx = np.arange(a) // c.nu
    v_idx = np.arange(b) // c.nv
    assert not np.any(c.D[u_idx[:, None] <= v_idx])
    assert not np.any((c.residual - np.eye(b))[v_idx[:, None] <= v_idx])
    A, B, C = (np.asarray(x, float) for x in (game.A, game.B1, game.B2))
    for i, M in enumerate(c.typewise):
        assert np.linalg.eigvalsh(F.T @ M @ F)[-1] < -1.0e-4
        assert (np.linalg.eigvalsh(M[a:, a:])[-1] > 0) == (
            name in ("cartpole", "manipulation")
        )
        # Check the actual variation, with no condensed dynamics in this loop.
        v = rng.normal(size=b)
        u = c.D @ v
        x = np.zeros(len(A))
        z = 0.0
        for r, s in zip(u.reshape(-1, c.nu), v.reshape(-1, c.nv), strict=True):
            x = A @ x + B @ r + C @ s
            z += float(game.cfg.tau) * (
                r @ np.asarray(game.R[i]) @ r - s @ np.asarray(game.S[i]) @ s
            )
        z += x @ np.asarray(game.Q[i]) @ x
        np.testing.assert_allclose(z, v @ F.T @ M @ F @ v, rtol=1.0e-8, atol=1.0e-9)
        w = rng.normal(size=a)

        def cost(y, w=w, M=M):
            t = np.r_[w + c.D @ y, y]
            return t @ M @ t / 2

        r, s = rng.normal(size=(2, b))
        diff = cost((r + s) / 2) - (cost(r) + cost(s)) / 2
        assert diff > 0
        np.testing.assert_allclose(
            diff, -(r - s) @ F.T @ M @ F @ (r - s) / 8, atol=1e-7, rtol=1e-8
        )


def test_four_moves_individually_feasible_jointly_impossible():
    matrices = []
    for theta in (-1, 1):
        # Half Hessian of the displayed four-move payoff in (U,V).
        M = np.diag([1.0] * 4 + [-1.0, 0.5, -1.0, -1.0])
        M[2, 5] = M[5, 2] = -theta
        matrices.append(M)
        D = np.zeros((4, 4))
        D[2, 1] = theta
        F = np.vstack([D, np.eye(4)])
        np.testing.assert_array_equal(F.T @ M @ F, np.diag([-1.0, -0.5, -1.0, -1.0]))
    # Along delta v_1 alone the mean quadratic is ||delta U||^2+1/2.
    # Hence no single D can even give nonpositive curvature for both types.
    avg = sum(matrices) / 2
    indices = [0, 1, 2, 3, 5]
    np.testing.assert_array_equal(
        avg[np.ix_(indices, indices)], np.diag([1.0] * 4 + [0.5])
    )
