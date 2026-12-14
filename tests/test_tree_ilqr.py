"""Independent references for iLQR, its implicit adjoint and its off-path use."""

import numpy as np
import pytest
import torch

from oslqg_bench.lq.primal_control import (
    FrozenSignals,
    PrimalControl,
    SmoothGame,
    differentiable_solve,
)
from oslqg_bench.lq.tree_ilqr import DifferentiableILQR, saddle
from oslqg_bench.tasks import make_task

ca = pytest.importorskip("casadi")


@pytest.mark.parametrize(
    "name,bound",
    [
        ("navigation", 0.12),
        ("manipulation", 100.0),
        ("flight-bullet", 100.0),
        ("flight-landing", 100.0),
        ("cartpole", 100.0),
    ],
)
def test_linear(name, bound):
    game = make_task(name)
    k = game.steps
    paths = [(0,) * k, (0,) * (k // 2) + (1,) * (k - k // 2), (1,) * k]
    x = np.linspace(-0.03, 0.05, game.nx)
    m = np.array([[0.25, 0.05], [0.1, 0.1], [0.15, 0.35]])
    model = DifferentiableILQR(game, paths, bound=bound)
    y = model.solve(x, m)
    ref = PrimalControl(game, paths, bound=bound).solve(x, m)
    for key in (
        "value",
        "variables",
        "state_derivative",
        "derivative",
        "value_derivative",
    ):
        np.testing.assert_allclose(
            getattr(y, key), getattr(ref, key), atol=1e-8, rtol=1e-8
        )
    if bound == 0.12:
        assert y.active.any()
    else:
        assert len(model.history) <= 1


def test_custom():
    game = SmoothGame(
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
    )
    paths = [(0, 0, 0, 0), (0, 1, 0, 0), (1, 0, 0, 0)]
    m = np.array([[0.2, 0.1, 0.05], [0.05, 0.15, 0.1], [0.1, 0.05, 0.2]])
    x = np.array([0.2])
    model = DifferentiableILQR(game, paths)
    X = torch.tensor(x, requires_grad=True)
    M = torch.tensor(m, requires_grad=True)
    value, variables = differentiable_solve(model, X, M)
    (value + variables[0]).backward()
    ref = PrimalControl(game, paths).solve(x, m)
    np.testing.assert_allclose(variables.detach().numpy(), ref.variables, atol=1e-8)
    dm = np.zeros_like(m)
    dm[0, 0], dm[-1, 0] = 1.0, -1.0

    def f(e):
        y = model.solve(x + e, m + dm * e, tol=1e-11)
        return y.value + y.variables[0]

    np.testing.assert_allclose(
        X.grad.item() + (M.grad.numpy() * dm).sum(),
        (f(1.0e-5) - f(-1.0e-5)) / 2e-5,
        atol=1.0e-7,
    )
    a, b = [
        FrozenSignals(layer, m).decide(np.array([0.55]), (0,))
        for layer in (model, model.layer)
    ]
    for j in a.actions:
        np.testing.assert_allclose(a.actions[j], b.actions[j], atol=1e-8)
        np.testing.assert_allclose(a.jacobians[j], b.jacobians[j], atol=1e-8)

    from oslqg_bench.lq.primal_deviation import DeviationProblem

    check = DeviationProblem(FrozenSignals(model, m))
    direction = np.random.default_rng(3).uniform(-0.3, 0.3, check.shape)
    assert direction.shape[1] == 2
    center, plus, minus = [
        check.evaluate(x, z * direction) for z in (0.0, 1.0e-5, -1.0e-5)
    ]
    np.testing.assert_allclose(
        (plus.cost - minus.cost) / 2e-5, (center.gradient * direction).sum(), atol=1e-7
    )
    for edge in ((0,), (1,)):
        np.testing.assert_array_equal(plus.actions[edge], minus.actions[edge])


def test_bad_curvature():
    with pytest.raises(ArithmeticError):
        saddle(np.eye(2), np.zeros(2), np.eye(2), np.zeros(2), 1, 1.0)


def test_bullet():
    game = make_task("cartpole")
    paths = [(0,) * 50, (1,) * 50]
    mass = np.array([[0.35, 0.1], [0.15, 0.4]])
    x = np.array([-0.03, 0.01, -0.02, 0.012])
    model = DifferentiableILQR(game, paths, nonlinear=True)
    y = model.solve(x, mass)
    ref = model.layer.solve(x, mass)
    np.testing.assert_allclose(y.variables, ref.variables, atol=1.0e-8)


def test_learn_signals():
    """A full 50-decision equilibrium differentiated through a signaling net."""
    torch.manual_seed(5)
    t = make_task("cartpole")
    paths = [(0,) * 50, (0,) * 25 + (1,) * 25, (1,) * 50]
    model = DifferentiableILQR(t, paths, nonlinear=True)
    x = torch.tensor([-0.03, 0.01, -0.02, 0.012], dtype=torch.float64)
    net = torch.nn.Sequential(
        torch.nn.Linear(4, 8), torch.nn.Tanh(), torch.nn.Linear(8, 6)
    ).double()
    opt = torch.optim.Adam(net.parameters(), lr=0.01)
    losses = []
    for _ in range(3):
        opt.zero_grad()
        m = 0.5 * net(x).view(3, 2).softmax(dim=0)
        val, _ = differentiable_solve(model, x, m)
        val.backward()
        assert all(torch.isfinite(p.grad).all() for p in net.parameters())
        losses.append(val.item())
        opt.step()
    assert losses[-1] < losses[0]


def test_both_players_bounded():
    H = np.array([[2.0, 0.6], [0.6, -2.0]])
    g = np.array([-5.0, -6.0])
    a = np.array([0.1, 0.3])
    b, K, margin = saddle(H, g, np.eye(2), a, 1, 1.0)
    np.testing.assert_allclose(b + a, [1.0, -1.0])
    assert not K.any() and margin > 0
