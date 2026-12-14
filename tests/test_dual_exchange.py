import numpy as np
import pytest

from experiments.dual_reference import four_move, hexner
from oslqg_bench.lq.dual_exchange import Column, initialize, last_stage, solve
from oslqg_bench.lq.dual_quadratic import BinaryPricing

TH = np.array([-1.0, 1.0])


def test_four_move_announcement():
    root, first, second, last = four_move()
    init = initialize(root, [0.5, 0.5])
    assert init.lower == pytest.approx(-0.5)
    assert init.actions[0, 0] == pytest.approx(0.0)
    for u0 in (-2.0, -0.75, 0.0, 0.25, 1.5):
        z = init.advance(0, u0 * u0 + TH * u0)
        r = solve(first, z)
        np.testing.assert_allclose(r.probabilities @ r.targets, z, atol=1e-10)
        assert r.upper <= 1e-9
        if u0 == 0:
            assert len(r.actions) == 2
            np.testing.assert_allclose(r.probabilities, 0.5)
            np.testing.assert_allclose(np.sort(r.actions.ravel()), [-1.0, 1.0])
        for i, (a,) in enumerate(r.actions):
            t = r.advance(i, TH * a - 0.5 * a * a)
            nxt = solve(second(a), t)
            assert nxt.upper <= r.upper + 1e-8
            for j, (v2,) in enumerate(nxt.actions):
                for u2 in (-4.0, -0.3, 0.0, 0.75, 5.0):
                    w = nxt.advance(j, (u2 - TH * a) ** 2 - v2**2)
                    end = solve(last, w)
                    assert end.upper <= nxt.upper + 2e-8
                    for l, (v3,) in enumerate(end.actions):
                        assert (
                            max(end.advance(l, -((v3 - TH) ** 2))) <= end.upper + 1e-9
                        )


def test_hexner_dual_recovery():
    stages, (A, B), D = hexner()
    gamma = np.zeros(11)
    for k in reversed(range(10)):
        gamma[k] = B[k] + max(0.0, gamma[k + 1] - A[k])
    for m in (-0.74, 0.0, 0.54):
        initial = initialize(stages[0], [(1 - m) / 2, (1 + m) / 2])
        assert initial.lower == pytest.approx(-gamma[0] * (1 - m * m), abs=1e-11)
        assert initial.targets[0] @ TH / 2 == pytest.approx(2 * gamma[0] * m, abs=1e-11)
        if m == 0:
            assert D[0, 0] - D[1, 0] + initial.lower == pytest.approx(
                -2880 / 6413, abs=1e-12
            )
        z = initial.targets[0]
        for k, oracle in enumerate(stages):
            r = solve(oracle, z, tol=2e-9)
            d = z @ TH / 2
            analytic = np.clip(d / (2 * gamma[k]), -1, 1)
            exact = z.mean() + d * analytic + gamma[k] * (1 - analytic**2)
            assert r.lower - 2e-10 <= exact <= r.upper + 2e-10
            assert r.upper - r.lower <= 2e-9
            err = r.probabilities @ ((r.actions[:, 0] - analytic) ** 2)
            assert B[k] * err <= 2.1e-9
            s = (-1) ** k * (k + 0.5) / 3
            for i, (t,) in enumerate(r.actions):
                y = r.advance(i, A[k] * (s - TH) ** 2 - B[k] * (t - TH) ** 2)
                value = solve(stages[k + 1], y).upper if k < 9 else y.max()
                assert value <= r.upper + 1.1e-8
            z = r.advance(0, A[k] * (s - TH) ** 2 - B[k] * (r.actions[0, 0] - TH) ** 2)


def test_general_last_stage_and_invalid_pricing():
    rng = np.random.default_rng(71)
    H = np.tile(np.diag([3.0, 2.0, -1.0, -2.0]), (4, 1, 1))
    H[:, :2, 2:] = rng.normal(size=(4, 2, 2))
    H[:, 2:, :2] = H[:, :2, 2:].transpose(0, 2, 1)
    h = rng.normal(size=(4, 4))
    c = rng.normal(size=4)
    oracle = last_stage(H, h, c, 2)
    p = np.array([0.1, 0.2, 0.4, 0.3])
    r = initialize(oracle, p)
    v = r.actions[0]
    u = -(H[:, :2, 2:] @ v + h[:, :2]) / [3.0, 2.0]
    a = np.c_[u, np.tile(v, (4, 1))]
    np.testing.assert_allclose(
        r.guarantees[0], 0.5 * np.einsum("ni,nij,nj->n", a, H, a) + (a * h).sum(1) + c
    )
    np.testing.assert_allclose(
        p @ (np.einsum("nij,nj->ni", H, a) + h)[:, 2:], 0.0, atol=1e-12
    )
    bad = lambda p: Column(v, np.ones(4), 0.0)
    with pytest.raises(ArithmeticError):
        solve(bad, c)
    with pytest.raises(ArithmeticError):
        solve(oracle, c, budget=2, tol=1e-15)


def test_three_required_announcements():
    def price(p):
        i = np.argmax(p)
        return Column(np.array([i]), np.eye(3)[i], p[i])

    r = solve(price, np.ones(3))
    assert len(r.actions) == 3
    np.testing.assert_allclose(r.probabilities, 1 / 3)
    assert r.upper == pytest.approx(2 / 3)


def test_reject_unbounded():
    C = np.zeros((1, 1, 3, 3))
    C[0, 0, 2, 0] = 1
    with pytest.raises(ArithmeticError, match="Unbounded"):
        initialize(BinaryPricing(C), [0.5, 0.5])


def test_original_hexner_physical_path():
    from experiments.dual_reference import homing_controls
    from experiments.fit_security import problem
    from tools.hexner_reference import simultaneous_path

    g, x, _ = problem("hexner", 10)
    effort = np.stack([g.R[0].diag().numpy(), g.S[0].diag().numpy()]) / 2
    for theta in (-1, 1):
        ref = simultaneous_path(np.linspace(0.0, 1.0, 11), x, theta, effort)
        u = ref["u_traj"]
        v = homing_controls(x, u, effort)
        np.testing.assert_allclose(v, ref["v_traj"], rtol=0.0, atol=1.0e-10)
        y = x.copy()
        for k in range(10):
            y = g.A.numpy() @ y + g.B1.numpy() @ u[k] + g.B2.numpy() @ v[k]
            np.testing.assert_allclose(y, ref["x_traj"][k + 1], atol=1.0e-10)
        cost = 0.1 * ((u * u * effort[0]).sum() - (v * v * effort[1]).sum())
        target = [0.0, theta]
        cost += np.sum((y[:2] - target) ** 2) - np.sum((y[4:6] - target) ** 2)
        assert cost == pytest.approx(-2880 / 6413, abs=1e-11)


def test_vertex_proposal_preserves_mixing_and_deviation_security():
    from experiments.dual_reference import homing_controls
    from experiments.fit_security import problem

    _, first, _, _ = four_move()
    r = solve(first, np.zeros(2), vertices=True)
    assert len(r.actions) == 2
    np.testing.assert_allclose(r.probabilities, 0.5)
    g, x, _ = problem("hexner", 10)
    effort = np.stack([g.R[0].diag().numpy(), g.S[0].diag().numpy()]) / 2
    rng = np.random.default_rng(42)
    for scale in (0.1, 1.0, 10.0):
        u = scale * rng.normal(size=(10, 2))
        v = homing_controls(x, u, effort)
        alt = u.copy()
        alt[4:] += rng.normal(size=(6, 2))
        np.testing.assert_array_equal(homing_controls(x, alt, effort)[:5], v[:5])
        y = x.copy()
        for a, b in zip(u, v, strict=True):
            y = g.A.numpy() @ y + g.B1.numpy() @ a + g.B2.numpy() @ b
        cost = 0.1 * ((u * u * effort[0]).sum() - (v * v * effort[1]).sum())
        for theta in (-1, 1):
            target = [0.0, theta]
            payoff = (
                cost + np.sum((y[:2] - target) ** 2) - np.sum((y[4:6] - target) ** 2)
            )
            assert payoff >= -2880 / 6413 - 1.0e-9


@pytest.mark.parametrize(
    "name",
    [
        "hexner",
        "landing",
        "navigation",
        "cartpole",
        "manipulation",
        "flight-bullet",
        "flight-landing",
    ],
)
def test_last_move_contingent_saddle(name):
    from experiments.fit_security import problem
    from oslqg_bench.lq.dual_exchange import terminal_oracle

    g, x, p = problem(name)
    x = x + np.random.default_rng(1).normal(size=len(x)) * 0.2
    A, B1, B2, R, S, Q, q, c = (
        np.asarray(getattr(g, k), float)
        for k in ("A", "B1", "B2", "R", "S", "Q", "q", "c")
    )
    # Independent simultaneous system of best-response equations for
    # all informed types and the single lower-game opening command.
    n = len(p)
    du = B1.shape[1]
    dv = B2.shape[1]
    D = n * du + dv
    M = np.zeros((D, D))
    h = np.zeros(D)
    for i, w in enumerate(p):
        a = slice(i * du, i * du + du)
        b = slice(n * du, D)
        M[a, a] = B1.T @ Q[i] @ B1 + g.cfg.tau * R[i]
        M[a, b] = B1.T @ Q[i] @ B2
        M[b, a] = w * M[a, b].T
        M[b, b] += w * (B2.T @ Q[i] @ B2 - g.cfg.tau * S[i])
        h[a] = B1.T @ (Q[i] @ A @ x + q[i])
        h[b] += w * B2.T @ (Q[i] @ A @ x + q[i])
    sol = np.linalg.solve(M, -h)
    v = sol[-dv:]
    result = initialize(terminal_oracle(g, x), p)
    np.testing.assert_allclose(result.actions[0], v, atol=1e-11)
    for i, u in enumerate(sol[:-dv].reshape(n, du)):
        y = A @ x + B1 @ u + B2 @ v
        value = (
            0.5 * (y @ Q[i] @ y + g.cfg.tau * (u @ R[i] @ u - v @ S[i] @ v))
            + q[i] @ y
            + c[i]
        )
        assert result.guarantees[0, i] == pytest.approx(value, abs=1e-10)
