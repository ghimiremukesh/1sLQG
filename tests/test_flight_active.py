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
    assert guards == ((25, 0, 1, 0, -1),)
    assert q.stationarity < 1.0e-7
    assert check_feedback(t, q.rollout, guards=guards).margin > 0
    obs = t.play(x, initial, q.rollout.u, q.rollout.v)
    returned, empty = solve_active(t, obs, initial, guards=guards)
    assert not empty
    np.testing.assert_allclose(returned.rollout.u, ref.u, rtol=0, atol=1.0e-7)
    np.testing.assert_allclose(returned.rollout.v, ref.v, rtol=0, atol=1.0e-7)
    with pytest.raises(ArithmeticError, match="budget"):
        solve_active(t, obs, initial, guards=guards, budget=1)
