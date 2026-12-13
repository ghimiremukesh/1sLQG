"""Fixed-law local checks. These do not estimate an equilibrium or simulator gap."""

import numpy as np
import pytest
import torch

from experiments.lq_private import INITIAL
from oslqg_bench.lq.path_tree import evaluate
from oslqg_bench.lq.primal_control import PrimalControl
from oslqg_bench.tasks import PlanningGame, make_task

pytest.importorskip("casadi")


def example(name="cartpole", bound=100.0, nonlinear=False):
    task = make_task(name)
    k = task.steps
    paths = [(0,) * k, (0,) * (k // 3) + (1,) * (k - k // 3), (1,) * k]
    x = (
        np.array(INITIAL[name])
        if name in INITIAL
        else np.linspace(-0.05, 0.16, task.nx)
    )
    M = np.array([[0.26, 0.04], [0.12, 0.32], [0.12, 0.14]])
    return PrimalControl(task, paths, nonlinear=nonlinear, bound=bound), x, M


@pytest.mark.parametrize(
    "name",
    ["navigation", "cartpole", "flight-landing", "flight-bullet", "manipulation"],
)
def test_primal_limit(name):
    solver, x, M = example(name)
    game = PlanningGame(solver.task, solver.depth, "cpu").double()
    game.dtype = torch.float64
    for key in ("A", "B1", "B2", "Q", "q", "c", "R", "S"):
        getattr(game, key).copy_(torch.tensor(getattr(solver.task, key)))
    y = solver.solve(x, M)
    assert not y.active.any()
    z = torch.tensor(np.log(M), requires_grad=True)
    m = z.softmax(0) / 2
    prior = m.sum(0)
    tr = evaluate(game, torch.tensor(x), prior, torch.tensor(solver.paths), m)
    assert tr.value.item() == pytest.approx(y.value, abs=1e-12, rel=0)
    grad = torch.autograd.grad(tr.value, z, retain_graph=True)[0]
    adjoint = torch.autograd.grad(m, z, torch.tensor(y.value_derivative))[0]
    torch.testing.assert_close(grad, adjoint, atol=1e-11, rtol=0)
    for t, (U, b, V, c) in enumerate(tr.feedback):
        for j, path in enumerate(tr.prefixes[t + 1].tolist()):
            h = tuple(path)
            state = y.variables[solver.x[h[:-1]]] if t else x
            for idx, G, v in [(solver.u[h], U, b), (solver.v[h], V, c)]:
                np.testing.assert_allclose(
                    y.variables[idx],
                    G[j].detach().numpy() @ state + v[j].detach().numpy(),
                    atol=1e-10,
                    rtol=0,
                )
                if not t:
                    np.testing.assert_allclose(
                        y.state_derivative[idx],
                        G[j].detach().numpy(),
                        atol=1e-9,
                        rtol=0,
                    )


@pytest.mark.parametrize("limit", [1.0, 0.1])
def test_implicit_native_cartpole(limit):
    solver, x, M = example(bound=limit, nonlinear=True)
    y = solver.solve(x, M, tol=1e-12)
    assert y.residual < 1e-11 and y.margin > 0
    assert y.active.any() == (limit < 1)
    assert np.max(np.abs(y.variables[: solver.nc])) <= limit + 1e-11
    if limit < 1:
        assert y.separation == 0
    d = np.array([[0.25, -0.1], [0.13, -0.22], [-0.38, 0.32]])
    b = np.array([0.11, -0.31, 0.07, 0.22])
    eps = 1e-5
    for dx, dm in [(np.zeros_like(b), d), (b, np.zeros_like(d))]:
        a, c = [solver.solve(x + e * dx, M + e * dm, tol=1e-12) for e in (eps, -eps)]
        for trial in (a, c):
            np.testing.assert_array_equal(trial.active, y.active)
        numeric = (a.variables - c.variables) / (2 * eps)
        analytic = y.derivative @ dm.ravel() + y.state_derivative @ dx
        np.testing.assert_allclose(numeric, analytic, atol=1e-7, rtol=1e-6)
        if np.any(dm):
            assert (a.value - c.value) / (2 * eps) == pytest.approx(
                np.sum(y.value_derivative * dm), abs=1e-10, rel=0
            )


def test_reject_invalid_paths_and_ambiguous_bounds():
    task = make_task("cartpole")
    with pytest.raises(ValueError, match="depth"):
        PrimalControl(task, [(0,) * 4])
    solver, x, M = example()
    y = solver.solve(x, M)
    box = max(abs(y.variables[: solver.nc]))
    boundary = PrimalControl(task, solver.paths, bound=box)
    with pytest.raises(ArithmeticError, match="ambiguous"):
        boundary.solve(x, M, warm=y.variables)
    with pytest.raises(ValueError):
        solver.solve(x, M * 1.02)


def test_headless_full_trajectory():
    pytest.importorskip("safe_control_gym")
    from oslqg_bench.engines import make_engine

    solver, x, M = example(bound=1.0, nonlinear=True)
    env = make_engine(solver.task)
    try:
        x = env.reset(17, 0)
        result = solver.solve(x, M, tol=1e-12)
        y = result.variables
        for path in solver.paths:
            np.testing.assert_allclose(env.reset(17, 0), x)
            for t in range(1, solver.depth + 1):
                h = path[:t]
                state, done, _ = env.advance(y[solver.u[h]], y[solver.v[h]])
                assert not done
                np.testing.assert_allclose(state, y[solver.x[h]], atol=1e-8, rtol=0)
    finally:
        env.close()


def test_implicit_torch_layer_with_signaling_logits():
    from oslqg_bench.lq.primal_control import differentiable_solve

    solver, x, M = example(bound=1.0, nonlinear=True)
    x = torch.tensor(x, requires_grad=True)
    z = torch.tensor(np.log(M), requires_grad=True)
    u = solver.u[(0,)]

    def fn(state, logits):
        value, variables = differentiable_solve(solver, state, logits.softmax(0) / 2)
        return value, variables[u]

    assert torch.autograd.gradcheck(fn, (x, z), eps=1e-5, atol=1e-7, rtol=1e-6)


def test_separate_even_at_saturation():
    solver, x, M = example(bound=0.1, nonlinear=True)
    sol = solver.solve(x, M, tol=1e-12)
    assert sol.separation == 0
    for sign in (1.0, -1.0):
        for i in (0, 1):
            sol.variables[solver.u[(i,)]] = sign * solver.bound
        actions = solver.opening_actions(sol)
        assert abs(actions[0][0]) == solver.bound
        assert abs(actions[1][0]) < solver.bound
        assert abs(actions[1][0] - actions[0][0]) == pytest.approx(0.003)
    with pytest.raises(ValueError, match="room"):
        solver.opening_actions(sol, delta=0.1)


def test_feedback_after_deviations_matches_riccati_at_every_branch():
    from oslqg_bench.lq.primal_control import FrozenSignals

    solver, x, M = example("flight-bullet")
    law = FrozenSignals(solver, M, delta=1e-8)
    M[:] = 0
    g = PlanningGame(solver.task, solver.depth, "cpu").double()
    g.dtype = torch.float64
    for key in ("A", "B1", "B2", "Q", "q", "c", "R", "S"):
        getattr(g, key).copy_(torch.tensor(getattr(solver.task, key)))
    m = torch.tensor(law.mass)
    tr = evaluate(g, torch.tensor(x), m.sum(0), torch.tensor(solver.paths), m)
    # Perturb the state independently of the nominal trajectory at each visit.
    rng = np.random.default_rng(12)
    for t in (0, 1, solver.depth // 3, solver.depth - 1):
        for parent in tr.prefixes[t].tolist():
            y = rng.normal(scale=0.2, size=len(x))
            h = tuple(parent)
            decision = law.decide(y, h)
            layer = law.layers[h]
            assert layer.depth + layer.elapsed == solver.depth and layer.elapsed == t
            U, b, *_ = tr.feedback[t]
            for a, u in decision.actions.items():
                j = tr.prefixes[t + 1].tolist().index([*parent, a])
                np.testing.assert_allclose(
                    U[j].numpy() @ y + b[j].numpy(), u, atol=1e-10, rtol=0
                )
                np.testing.assert_allclose(
                    decision.jacobians[a], U[j].numpy(), atol=1e-10, rtol=0
                )
                for i in (0, 1):
                    expected = (
                        law.mass[solver.groups[(*h, a)], i].sum()
                        / law.mass[solver.groups[h], i].sum()
                    )
                    assert decision.probabilities(i)[a] == pytest.approx(expected)
    with pytest.raises(ValueError):
        law.decide(x, solver.paths[0])


def test_nonlinear_action_after_simultaneous_deviation():
    from oslqg_bench.cartpole import advance
    from oslqg_bench.lq.primal_control import FrozenSignals

    solver, x, M = example(bound=1.0, nonlinear=True)
    law = FrozenSignals(solver, M)
    opening = law.decide(x, ())
    assert opening.shifted == (1,)
    u = opening.actions[1][0]

    def at(v):
        y = np.array(advance(x, u, v))
        return law.decide(y, (1,)), y

    before, _ = at(0.1)
    after, _ = at(-0.1)
    assert abs(before.actions[1][0] - after.actions[1][0]) > 1e-5
    np.testing.assert_allclose(before.joint[1], after.joint[1])
    np.testing.assert_allclose(
        at(0.1)[0].actions[1], before.actions[1], atol=1e-12, rtol=0
    )
    eps = 1e-5
    plus, Yp = at(-0.1 + eps)
    minus, Ym = at(-0.1 - eps)
    np.testing.assert_allclose(
        (plus.actions[1] - minus.actions[1]) / (2 * eps),
        after.jacobians[1] @ ((Yp - Ym) / (2 * eps)),
        rtol=1e-6,
        atol=1e-8,
    )
