"""Full scheduled horizon, general nonlinear callbacks and independent controls."""

import numpy as np
import pytest

from oslqg_bench.lq.navigation_box import NavigationBox
from oslqg_bench.lq.primal_control import (
    FrozenSignals,
    PrimalControl,
    SmoothGame,
    bullet_step,
)
from oslqg_bench.tasks import make_task

ca = pytest.importorskip("casadi")


def adapt(t, transition):
    return SmoothGame(
        t.steps,
        t.nx,
        t.nu,
        t.nu,
        2,
        transition,
        lambda k, i, x, u, v: (
            t.dt * (ca.bilin(t.R[i], u, u) - ca.bilin(t.S[i], v, v)) / 2
        ),
        lambda i, x: ca.bilin(t.Q[i], x, x) / 2 + ca.dot(t.q[i], x) + t.c[i],
    )


def test_bounded_navigation():
    x = np.array([-0.41, 0.04, -0.1, 0.12, 0.72, -0.65, 0.1, -0.11])
    paths = [(0,) * 25, (0,) * 22 + (1,) * 3, (1,) * 25]
    mass = np.array([[0.49, 0.01], [0.01, 0.48], [0.002, 0.008]])
    ref = NavigationBox(paths)
    t = ref.task
    game = adapt(t, lambda k, x, u, v: t.A @ x + t.B1 @ u + t.B2 @ v)
    model = PrimalControl(game, paths)
    y = model.solve(x, mass)
    assert y.active.any()
    a, b = [ref.tracking(x, mass, i) for i in (1, 2)]
    np.testing.assert_allclose(y.value, a.value - b.value, rtol=0, atol=1e-10)
    for sl, sol in [(model.u, a), (model.v, b)]:
        controls = np.array(
            [[y.variables[sl[path[:j]]] for j in range(1, 26)] for path in paths]
        )
        np.testing.assert_allclose(controls, sol.controls, rtol=0, atol=1e-9)


def test_cartpole_adapter():
    t = make_task("cartpole")
    paths = [(0,) * 50, (1,) * 50]
    mass = np.array([[0.35, 0.1], [0.15, 0.4]])
    x = np.array([-0.03, 0.01, -0.02, 0.012])
    game = adapt(t, lambda k, x, u, v: bullet_step(x, u, v))
    a = PrimalControl(game, paths).solve(x, mass)
    b = PrimalControl(t, paths, nonlinear=True).solve(x, mass)
    for key in (
        "value",
        "variables",
        "derivative",
        "state_derivative",
        "value_derivative",
    ):
        np.testing.assert_allclose(
            getattr(a, key), getattr(b, key), atol=1.0e-10, rtol=0
        )


def test_mixed_dimensions_time_and_deviations():
    g = SmoothGame(
        4,
        1,
        1,
        2,
        3,
        lambda k, x, u, v: (
            0.7 * x + 0.1 * ca.sin(x) + 0.15 * u + 0.06 * v[0] + 0.03 * k * v[1]
        ),
        lambda k, i, x, u, v: (
            (1 + i * 0.5) * u**2 + 0.1 * x**2 + 0.01 * u**4 - ca.dot(v, v)
        ),
        lambda i, x: (x - i * 0.3) ** 2,
        lambda k, x: abs(x[0]) < 2,
    )
    paths = [(0, 0, 0, 0), (0, 1, 0, 0), (1, 0, 0, 0)]
    mass = np.array([[0.2, 0.1, 0.05], [0.05, 0.15, 0.1], [0.1, 0.05, 0.2]])
    x = np.array([0.2])
    model = PrimalControl(g, paths)
    y = model.solve(x, mass)
    dm = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [-1.0, 0.0, 0.0]])
    e = 1.0e-5
    a, b = [model.solve(x + z, mass + z * dm) for z in (e, -e)]
    np.testing.assert_allclose(
        (a.variables - b.variables) / (2 * e),
        y.derivative @ dm.ravel() + y.state_derivative[:, 0],
        atol=1.0e-8,
    )
    np.testing.assert_allclose(
        (a.value - b.value) / (2 * e),
        (y.value_derivative * dm).sum() + y.value_state_derivative[0],
        atol=1.0e-8,
    )
    law = FrozenSignals(model, mass)
    dec = law.decide(np.array([0.55]), (0,))
    assert dec.probabilities(2)[1] == pytest.approx(2 / 3)
    assert law.layers[(0,)].elapsed == 1
    with pytest.raises(ValueError, match="smooth domain"):
        law.decide(np.array([3.0]), (0,))
