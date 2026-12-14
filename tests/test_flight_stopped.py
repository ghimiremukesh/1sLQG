import contextlib

import numpy as np
import pytest

from oslqg_bench.engines import make_engine
from oslqg_bench.lq.flight_stopped import PUBLIC, FlightHistory, lifted, stopped
from oslqg_bench.tasks import make_task

PATHS = [(0,) * 30, (1,) + (0,) * 29, (1,) + (0,) * 22 + (1,) * 7]
MASS = np.array([[0.32, 0.08], [0.07, 0.15], [0.03, 0.35]])
SEED = 421


def native(engine, t, u, v, guard):
    costs = np.zeros_like(MASS)
    lengths = []
    z = 0.0
    visited = set()
    replay = []
    for j, path in enumerate(t.trace):
        engine.reset(SEED, 0)
        for k, e in enumerate(path):
            a, b = u[e], v[t.vid[e]]
            x, done, _ = engine.advance(a, b)
            if e not in visited:
                z += guard[e] @ x[[2, 8]]
                visited.add(e)
            replay.append((e, x))
            for i in range(2):
                costs[j, i] += t.task.cost(x, a, b, i, done or k == 29)
            if done:
                break
        lengths.append(k + 1)
    return costs, lengths, z, replay


def test_termination_at_equality():
    x = np.zeros((3, 24))
    x[:, [2, 14]] = 0.12
    x[1, 14] = np.nextafter(0.12, 0)
    x[2, 2] = np.nextafter(0.12, 0)
    np.testing.assert_array_equal(stopped(x), [False, True, True])


@pytest.mark.parametrize("simultaneous", [True, False])
@pytest.mark.parametrize("game", ["flight-bullet", "flight-landing"])
def test_stopped_gradient_on_native_paths(simultaneous, game):
    pytest.importorskip("casadi")
    pytest.importorskip("gym_pybullet_drones")
    rng = np.random.default_rng(831)
    t = FlightHistory(make_task(game), PATHS, simultaneous=simultaneous)
    u = rng.uniform(-0.09, 0.09, t.ushape)
    v = rng.uniform(-0.09, 0.09, t.vshape)
    for j, h in enumerate(t.response):
        if h and h[0] == 1:
            v[j, 2] = -0.83
    # Distinct opening P1 actions allow the simultaneous response to
    # depend on the first completed label beginning with move two.
    assert np.linalg.norm(u[0] - u[1]) > 0.001
    assert bool(t.vid[0] == t.vid[1]) == simultaneous
    with contextlib.closing(make_engine(t.task)) as engine:
        x = lifted(engine.reset(SEED, 0))
        r = t.play(x, MASS, u, v)
        guard = np.zeros((len(t.edges), 2))
        guard[r.end[0], 0] = 0.2
        guard[r.end[1], 1] = 0.55
        costs, lengths, _, replay = native(engine, t, u, v, guard)
        assert lengths[0] == 30 and lengths[1] == lengths[2] < 23
        np.testing.assert_array_equal(t.depth[r.end], lengths)
        np.testing.assert_allclose(r.path_cost, costs, atol=2e-12, rtol=0)
        assert r.cost == pytest.approx((MASS * costs).sum(), abs=2e-12, rel=0)
        for e, a in replay:
            np.testing.assert_allclose(r.states[e, PUBLIC], a, atol=1e-12, rtol=0)
        np.testing.assert_array_equal(r.path_cost[1], r.path_cost[2])
        assert r.terminal.sum() == 2
        assert not r.reach[~r.live].any()
        dm = rng.normal(size=MASS.shape)
        dm -= dm.mean(0)
        du = rng.normal(size=u.shape)
        dv = rng.normal(size=v.shape)
        g = t.pullback(r, altitude=guard)
        assert not g.u[~r.live].any()
        assert not g.v[np.setdiff1d(np.arange(len(v)), t.vid[r.live])].any()

        def evaluate(h):
            c, n, z, _ = native(engine, t, u + h * du, v + h * dv, guard)
            assert n == lengths
            return ((MASS + h * dm) * c).sum() + z

        eps = 1e-6
        expected = (evaluate(eps) - evaluate(-eps)) / (2 * eps)
        actual = (du * g.u).sum() + (dv * g.v).sum() + (dm * r.path_cost).sum()
        assert actual == pytest.approx(expected, abs=2e-7, rel=1e-7)
        invalid = guard.copy()
        invalid[~r.live] = 1
        with pytest.raises(ValueError):
            t.pullback(r, altitude=invalid)


def test_free_flight_diverges_at_contact():
    pytest.importorskip("casadi")
    pytest.importorskip("gym_pybullet_drones")
    t = FlightHistory(make_task("flight-bullet"), [(0,) * 30])
    u = np.tile([0.65, 0.0, 0.0], (30, 1))
    with contextlib.closing(make_engine(t.task)) as engine:
        x = lifted(engine.reset(20, 0))
        r = t.play(x, np.array([[0.5, 0.5]]), u, -u)
        errors = []
        for k in range(30):
            obs, done, _ = engine.advance(u[k], -u[k])
            errors.append(np.max(np.abs(obs - r.states[k, PUBLIC])))
            if done:
                break
        assert errors[0] < 1.0e-12 and max(errors) > 0.1
