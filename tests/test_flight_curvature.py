"""Local derivative tests on a thirty-move game, separate from fitted results."""

import numpy as np
import pytest

from oslqg_bench.engines import flight_starts
from oslqg_bench.lq.binary_signals import BinarySignals
from oslqg_bench.lq.flight_compiled import batch
from oslqg_bench.lq.flight_curvature import check_feedback
from oslqg_bench.lq.flight_history import FlightHistory, lifted
from oslqg_bench.lq.flight_pattern import Pattern, _batch
from oslqg_bench.rollout import scenario
from oslqg_bench.tasks import make_task

pytest.importorskip("casadi")


def test_tick_composition_and_curvature():
    rng = np.random.default_rng(8)
    n = 12
    x = rng.normal(scale=0.05, size=(12, n))
    a = rng.uniform(-0.4, 0.4, size=(3, n))
    w = rng.normal(size=x.shape)
    d = rng.normal(size=(15, n))
    g = batch(n)
    y, J = map(np.asarray, g(x, a))
    ref, ref_J = map(np.asarray, _batch(n)(x, a))
    np.testing.assert_allclose(y, ref, atol=1e-13, rtol=0)
    np.testing.assert_allclose(J, ref_J, atol=1e-11, rtol=0)
    H = np.asarray(batch(n, second=True)(x, a, w)).T.reshape(n, 15, 15)

    def derivative(h):
        jac = np.asarray(_batch(n)(x + h * d[:12], a + h * d[12:])[1]).T.reshape(
            n, 15, 12
        )
        return np.einsum("ijk,ik->ij", jac, w.T)

    e = 2.0e-6
    fd = (derivative(e) - derivative(-e)) / (2 * e)
    np.testing.assert_allclose(
        np.einsum("ijk,ik->ij", H, d.T), fd, atol=1.0e-7, rtol=1.0e-6
    )


def test_active_feedback_vs_resolve():
    law = BinarySignals(30, 3, 0.03)
    tree = FlightHistory(make_task("flight-bullet"), law.paths)
    x = lifted(np.c_[flight_starts(scenario(900001)[0]), np.zeros((2, 3))].ravel())
    m = law.masses(law.initial(), [0.5, 0.5]).numpy()

    def solve(start, u, v):
        r = tree.play(start, m, u, v)
        return Pattern(tree, r, compiled=True).solve(m, tol=1.0e-10).rollout

    r = solve(x, np.zeros(tree.ushape), np.zeros(tree.vshape))
    c = check_feedback(tree, r)
    active = abs(np.c_[r.u, r.v]) == 1
    assert active.any() and np.all(c.gain[active] == 0)
    assert c.margin > 0.01 and c.residual < 1.0e-9
    d = np.zeros(24)
    d[[0, 1, 2, 12, 13, 14]] = [0.1, -0.3, 0.2, 0.45, 0.2, -0.4]
    eps = 1.0e-4
    a, b = [solve(x + sign * eps * d, r.u, r.v) for sign in [1, -1]]
    idx = tree.levels[0]
    fd = np.c_[a.u[idx] - b.u[idx], a.v[idx] - b.v[idx]] / (2 * eps)
    np.testing.assert_allclose(fd, c.gain[idx] @ d, rtol=0, atol=1.0e-6)
    assert (a.cost - b.cost) / (2 * eps) == pytest.approx(c.slope @ d, abs=1.0e-8)
    curvature = (a.cost + b.cost - 2 * r.cost) / (eps**2)
    assert curvature == pytest.approx(d @ c.hessian @ d, abs=1.0e-6)
    # Failure to satisfy stationarity cannot be mistaken for a feedback saddle.
    changed = r.u.copy()
    changed[0, 0] += 0.01
    with pytest.raises(ArithmeticError):
        check_feedback(tree, tree.play(x, m, changed, r.v))


def test_internal_switch_feedback_and_signal_envelope():
    """Exercise an interior tick equality and reproduce its active set on both sides."""
    tree = FlightHistory(make_task("flight-bullet"), [(0,) * 30, (0,) * 25 + (1,) * 5])
    x = lifted(np.c_[flight_starts(scenario(900001)[0]), np.zeros((2, 3))].ravel())
    mass = np.array([[0.35, 0.15], [0.15, 0.35]])
    guards = ((25, 0, 1, 0, -1),)

    def solve(x0, m, u, v):
        r = tree.play(x0, m, u, v)
        q = Pattern(tree, r, compiled=True, guards=guards).solve(
            m, tol=1.0e-11, initialize=True, budget=150
        )
        assert q.switch_slope[0] < q.switch_mu[0] < 0
        return q.rollout

    r = solve(x, mass, np.zeros(tree.ushape), np.zeros(tree.vshape))
    with pytest.raises(ArithmeticError, match="switch"):
        check_feedback(tree, r)
    c = check_feedback(tree, r, guards=guards)
    assert c.residual < 1.0e-9 and c.margin > 0
    direction = np.zeros(24)
    direction[[0, 1, 2, 12, 13, 14]] = [0.1, -0.3, 0.2, 0.45, 0.2, -0.4]
    eps = 1.0e-4
    a, b = [solve(x + sign * eps * direction, mass, r.u, r.v) for sign in [1, -1]]
    dx = np.zeros_like(r.states)
    dx[-1] = direction
    dx[:-1] = (a.states[:-1] - b.states[:-1]) / (2 * eps)
    fd = np.c_[a.u - b.u, a.v - b.v] / (2 * eps)
    np.testing.assert_allclose(
        fd, np.einsum("nij,nj->ni", c.gain, dx[tree.parent]), rtol=0, atol=2.0e-6
    )
    assert (a.cost - b.cost) / (2 * eps) == pytest.approx(
        c.slope @ direction, abs=1.0e-8
    )
    assert (a.cost + b.cost - 2 * r.cost) / (eps**2) == pytest.approx(
        direction @ c.hessian @ direction, abs=1.0e-6
    )
    dm = np.array([[0.2, -0.2], [-0.2, 0.2]])
    a, b = [solve(x, mass + sign * eps * dm, r.u, r.v) for sign in [1, -1]]
    assert (a.cost - b.cost) / (2 * eps) == pytest.approx(
        (dm * r.path_cost).sum(), abs=1.0e-7
    )


def test_shared_first_tick_implies_box_row():
    from oslqg_bench.lq.flight_curvature import _redundant_bounds

    parents = np.array([7, 7])
    command = np.zeros((2, 6))
    command[:, 0] = [-1, 1]
    mu = np.zeros_like(command)
    mu[:, 0] = [-5e-12, 0.002]
    guards = [(0, 0, 0, 0, -1), (1, 0, 0, 0, 1)]

    def redundant(ps=parents, cmd=command, lam=mu, g=guards):
        return _redundant_bounds(ps, cmd, lam, g, 1e-7)

    assert redundant() == [(0, 0)]
    near = command.copy()
    near[0, 0] = np.nextafter(-1.0, 0.0)
    assert redundant(cmd=near) == [(0, 0)]
    near[0, 0] = -1.0 + 7.61e-14
    assert redundant(cmd=near) == [(0, 0)]
    with pytest.raises(ArithmeticError, match="command multiplier"):
        redundant(cmd=near, g=guards[:1])
    near[0, 0] = -1.0 + 2.0e-11
    assert redundant(cmd=near) == []
    # The two switch rows and the strict box row already fix both commands
    # and the shared incoming velocity. Dropping the weak box preserves rank.
    rows = np.array([[1, 0, -1], [0, 1, -1], [0, 1, 0], [1, 0, 0]])
    assert np.linalg.matrix_rank(rows[:3]) == np.linalg.matrix_rank(rows) == 3
    for kw in [
        {"ps": [7, 8]},
        {"g": guards[:1]},
        {"g": [guards[0], (1, 0, 1, 0, 1)]},
        {"g": [guards[0], (1, 1, 0, 0, 1)]},
        {"g": [guards[0], (1, 0, 0, 0, -1)]},
        {"lam": mu * 0},
        {"lam": mu * 1e4},
    ]:
        with pytest.raises(ArithmeticError, match="command multiplier"):
            redundant(**kw)


@pytest.mark.parametrize("mode", [{}, {"monitor": True}, {"second": True}])
def test_dense_batches_preserve_exact_inputs_and_outputs(mode):
    from oslqg_bench.lq.flight_compiled import compiled

    rng = np.random.default_rng(67)
    old = compiled(**mode).map(7)
    new = batch(7, **mode)
    args = [rng.normal(scale=0.1, size=(12, 14))[:, 1::2], rng.normal(size=(7, 3)).T]
    if mode.get("second"):
        args.append(rng.normal(size=(12, 7)))
    expected = old(*args)
    observed = new(*args)
    args[1][:] = 0
    new(*args)
    for ref, result in zip(
        (expected if isinstance(expected, tuple) else (expected,)),
        observed if isinstance(observed, tuple) else (observed,),
        strict=True,
    ):
        np.testing.assert_array_equal(result, np.asarray(ref))
    with pytest.raises(ValueError):
        new(*args[:-1])


def test_root_endpoint_uses_inward_derivative_only_at_fixed_state():
    import numpy as np
    import pytest

    from oslqg_bench.lq.flight_curvature import _pinned
    from oslqg_bench.lq.flight_transition import tracker

    x = np.zeros(12)
    a = np.array([0.0, 0.0, -1.0])
    row = np.zeros(12)
    row[5] = 1.0

    def check(fixed):
        return _pinned(
            ((0, 2),),
            False,
            x,
            a,
            np.array([-1]),
            row,
            np.zeros(3),
            1.0,
            1.0e-7,
            np.zeros(1),
            fixed_root=fixed,
        )

    with pytest.raises(ArithmeticError, match="ambiguous"):
        check(False)
    J, _, C, lam = check(True)
    gradient = J[12:] @ row + C[:, 12:].T @ lam

    def value(cmd):
        return float(np.array(tracker()(x, cmd)).ravel() @ row)

    np.testing.assert_allclose(
        gradient[2], (value(a + [0, 0, 1.0e-6]) - value(a)) / 1.0e-6, atol=1.0e-6
    )
    x[5] = 1.0e-11
    with pytest.raises(ArithmeticError, match="ambiguous"):
        check(True)
