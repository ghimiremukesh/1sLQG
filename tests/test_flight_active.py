"""Fixed-horizon controller tests on synthetic conditional laws."""

import numpy as np
import pytest

from oslqg_bench.engines import flight_starts
from oslqg_bench.lq.flight_active import _cross, _errors, solve_active
from oslqg_bench.lq.flight_curvature import check_feedback
from oslqg_bench.lq.flight_history import FlightHistory, lifted
from oslqg_bench.lq.flight_pattern import Pattern
from oslqg_bench.lq.flight_transition import tracker
from oslqg_bench.rollout import scenario
from oslqg_bench.tasks import make_task

pytest.importorskip("casadi")


@pytest.fixture
def example():
    tree = FlightHistory(make_task("flight-bullet"), [(0,) * 30, (0,) * 25 + (1,) * 5])
    x = lifted(np.c_[flight_starts(scenario(900001)[0]), np.zeros((2, 3))].ravel())
    return tree, x


def test_trace_and_cross_derivatives(example):
    t, x = example
    rng = np.random.default_rng(1)
    a = rng.uniform(-0.35, 0.35, (len(t.edges), 6))
    r = t.play(x, np.full((2, 2), 0.25), a[:, :3], a[:, 3:])
    raw = tracker(monitor=True).map(2 * len(a))(
        r.states[t.parent].reshape(-1, 12).T, a.reshape(-1, 3).T
    )[1]
    np.testing.assert_allclose(
        _errors(t, x, a), np.asarray(raw).T.reshape(-1, 2, 10, 3), rtol=0, atol=2.0e-12
    )
    guards = ((18, 0, 1, 0, 1), (18, 0, 5, 0, -1), (25, 0, 2, 1, -1), (26, 1, 3, 1, 1))
    p = Pattern(t, r, compiled=True, guards=guards)

    def calc(c):
        p.switches.pinned = p.switches.sign * (1 + c)
        return p.project(a)[0]

    c = np.array([-0.8, -0.7, -0.9, -0.6])
    calc(c)
    B = _cross(p)
    h = 1.0e-6
    fd = np.column_stack(
        [(calc(c + h * e) - calc(c - h * e)) / (2 * h) for e in np.eye(len(c))]
    )
    np.testing.assert_allclose(B, fd, rtol=1.0e-6, atol=1.0e-8)


def test_acquire_and_release_switch(example):
    t, x = example
    initial = np.array([[0.30, 0.20], [0.20, 0.30]])
    target = np.array([[0.35, 0.15], [0.15, 0.35]])
    start = t.play(x, initial, np.zeros(t.ushape), np.zeros(t.vshape))
    ref = Pattern(t, start, compiled=True).solve(initial, tol=1.0e-9).rollout
    obs = t.play(x, target, ref.u, ref.v)
    q, guards = solve_active(t, obs, target)
    second, active = solve_active(t, obs, target, repeated=True)
    assert guards == active
    np.testing.assert_allclose(q.rollout.u, second.rollout.u, rtol=0, atol=1.0e-7)
    np.testing.assert_allclose(q.rollout.v, second.rollout.v, rtol=0, atol=1.0e-7)
    assert guards == ((25, 0, 1, 0, -1),)
    assert q.stationarity < 1.0e-7
    assert check_feedback(t, q.rollout, guards=guards).margin > 0
    obs = t.play(x, initial, q.rollout.u, q.rollout.v)
    returned, empty = solve_active(t, obs, initial, guards=guards, proximal=1.0)
    assert not empty
    np.testing.assert_allclose(returned.rollout.u, ref.u, rtol=0, atol=1.0e-7)
    np.testing.assert_allclose(returned.rollout.v, ref.v, rtol=0, atol=1.0e-7)
    with pytest.raises(ArithmeticError, match="budget"):
        solve_active(t, obs, initial, guards=guards, budget=1)


def test_full_trajectory_tangent_at_coincident_limits():
    from oslqg_bench.lq.flight_curvature import check_trajectory

    t = FlightHistory(make_task("flight-bullet"), [(0,) * 30, (0,) * 22 + (1,) * 8])
    x = lifted(np.c_[flight_starts(scenario(900001)[0]), np.zeros((2, 3))].ravel())
    u, v = np.zeros(t.ushape), np.zeros(t.vshape)
    guards = ()
    for i in range(23):
        m = np.array(
            [[0.25 + 0.01 * i, 0.25 - 0.01 * i], [0.25 - 0.01 * i, 0.25 + 0.01 * i]]
        )
        r = t.play(x, m, u, v)
        if i == 0:
            q = Pattern(t, r, compiled=True).solve(m, tol=1.0e-9)
        else:
            q, guards = solve_active(t, r, m, guards=guards)
        u, v = q.rollout.u, q.rollout.v
    assert (24, 0, 0, 0, -1) in guards and u[24, 0] == -1.0
    with pytest.raises(ArithmeticError, match="Dependent controller"):
        check_feedback(t, q.rollout, guards=guards)
    c = check_trajectory(t, q, guards=guards)
    assert c.margin > 1.0e-3 and c.residual < 1.0e-8
    assert set(c.state_constraints) == {t.parent[24]}
    direction = np.zeros(24)
    direction[[0, 1, 2, 12, 13, 14]] = [0.1, -0.3, 0.2, 0.45, 0.2, -0.4]
    eps = 2.0e-5

    def resolve(sign):
        obs = t.play(x + sign * eps * direction, m, u, v)
        sol, new = solve_active(t, obs, m, guards=guards, refine=True)
        assert guards == new
        return sol.rollout

    a, b = resolve(1), resolve(-1)
    dx = (a.states - b.states) / (2 * eps)
    da = np.c_[a.u - b.u, a.v - b.v] / (2 * eps)
    np.testing.assert_allclose(
        c.state_constraints[t.parent[24]] @ dx[t.parent[24]], 0.0, atol=1.0e-7
    )
    np.testing.assert_allclose(
        da, np.einsum("nij,nj->ni", c.tangent_gain, dx[t.parent]), atol=5.0e-6, rtol=0
    )
    assert (a.cost - b.cost) / (2 * eps) == pytest.approx(
        c.slope @ direction, abs=1.0e-8
    )
    assert (a.cost + b.cost - 2 * q.rollout.cost) / eps**2 == pytest.approx(
        direction @ c.hessian @ direction, abs=1.0e-5
    )


def test_two_nearby_controller_limits():
    """At move 24 different ticks bind on the two horizontal axes."""
    from oslqg_bench.lq.flight_curvature import check_trajectory

    tree = FlightHistory(make_task("flight-bullet"), [(0,) * 30])
    t = tree.continuation((0,) * 23)[0]
    m = np.array([[1.0 - 3.17e-5, 3.17e-5]])
    x = np.array(
        [
            -0.685925,
            0.347276,
            0.843827,
            -0.254123,
            0.507869,
            0.048215,
            -0.04404,
            -0.03327,
            0.00073,
            -0.14727,
            -0.10641,
            0.004566,
            0.352946,
            -0.555055,
            0.756757,
            2.5e-7,
            -2.01e-6,
            0.002482,
            6.68e-7,
            -4.8e-7,
            0.0,
            -6.83e-7,
            -2.93e-5,
            0.0,
        ]
    )

    def calc(z):
        r = t.play(z, m, np.zeros(t.ushape), np.zeros(t.vshape))
        q, guards = solve_active(t, r, m, resolve=True, budget=180)
        assert guards == ((0, 1, 0, 0, -1), (0, 1, 1, 1, 1))
        c = check_trajectory(t, q, guards=guards, separation=1.0e-9)
        assert c.margin > 0 and c.residual < 1e-9 and q.stationarity < 1e-9
        assert np.all(abs(q.rollout.v[0, :2]) < 1)
        return np.r_[q.rollout.u[0], q.rollout.v[0]], c.tangent_gain[0]

    _, K = calc(x)
    h = 1e-6
    d = np.eye(24)[12]
    a, _ = calc(x + h * d)
    b, _ = calc(x - h * d)
    np.testing.assert_allclose((a - b) / (2 * h), K @ d, atol=1e-6)
