import contextlib

import numpy as np
import pytest

from oslqg_bench.engines import make_engine
from oslqg_bench.lq.flight_history import PUBLIC, FlightHistory, lifted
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


@pytest.mark.parametrize("simultaneous", [True, False])
@pytest.mark.parametrize("game", ["flight-bullet", "flight-landing"])
def test_full_gradient_on_native_paths(simultaneous, game):
    pytest.importorskip("casadi")
    pytest.importorskip("gym_pybullet_drones")
    rng = np.random.default_rng(831)
    t = FlightHistory(make_task(game), PATHS, simultaneous=simultaneous)
    u = rng.uniform(-0.09, 0.09, t.ushape)
    v = rng.uniform(-0.09, 0.09, t.vshape)
    for j, h in enumerate(t.response):
        if h and h[0] == 1:
            v[j, 2] = -0.12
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
        assert lengths == [30] * 3
        np.testing.assert_array_equal(t.depth[r.end], lengths)
        np.testing.assert_allclose(r.path_cost, costs, atol=2e-12, rtol=0)
        assert r.cost == pytest.approx((MASS * costs).sum(), abs=2e-12, rel=0)
        for e, a in replay:
            np.testing.assert_allclose(r.states[e, PUBLIC], a, atol=1e-12, rtol=0)
        assert r.live.all()
        assert r.terminal.sum() == 3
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
        invalid = guard[:-1]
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


def test_conditional_flight_keeps_terminal_time_and_only_future_costs():
    pytest.importorskip("casadi")
    from oslqg_bench.engines import flight_starts
    from oslqg_bench.lq.flight_history import replay
    from oslqg_bench.lq.flight_switch import detect

    t = FlightHistory(make_task("flight-bullet"), PATHS)
    x = lifted(np.c_[flight_starts(SEED), np.zeros((2, 3))].ravel())
    rng = np.random.default_rng(316)
    u = rng.uniform(-0.3, 0.3, t.ushape)
    v = rng.uniform(-0.3, 0.3, t.vshape)
    r = t.play(x, MASS, u, v)
    for length in range(30):
        h = PATHS[2][:length]
        sub, leaves, edges = t.continuation(h)
        m = MASS[leaves]
        j = t.index.get(h, -1)
        y = sub.play(r.states[j], m / m.sum(), u[edges], v[edges])
        assert sub.remaining == 30 - length
        assert np.all(sub.depth[y.end] == 30)
        np.testing.assert_array_equal(edges[sub.trace], t.trace[leaves, length:])
        np.testing.assert_allclose(y.states[:-1], r.states[edges], atol=1e-12, rtol=0)
        prefix = np.array(
            [
                sum(
                    t.task.cost(r.states[e, PUBLIC], r.u[e], r.v[e], i, False)
                    for e in t.trace[2, :length]
                )
                for i in range(2)
            ]
        )
        np.testing.assert_allclose(
            y.path_cost + prefix, r.path_cost[leaves], atol=1.0e-12, rtol=0
        )
    with pytest.raises(ValueError, match="full game"):
        replay(sub, y, None, SEED, m / m.sum())
    with pytest.raises(ValueError, match="nonterminal"):
        t.continuation(PATHS[2])
    with pytest.raises(ValueError, match="nonterminal"):
        t.continuation((1, 1))
    # Velocity is generally nonzero at a continuation root. A first-tick
    # equality there is a real controller switch, unlike the reset identity.
    start = r.states[j]
    action = np.zeros(sub.ushape)
    action[:, 0] = start[3] - np.sign(start[3])
    q = sub.play(start, m / m.sum(), action, np.zeros(sub.vshape))
    assert any(key[:4] == (0, 0, 0, 0) for key in detect(sub, q))


def test_interior_acceleration_at_conditional_command_endpoint():
    pytest.importorskip("casadi")
    from oslqg_bench.lq.flight_switch import detect

    t = FlightHistory(make_task("flight-bullet"), [(0,) * 30])
    sub, _, _ = t.continuation((0,) * 23)
    x = np.zeros(24)
    x[2] = x[14] = 0.8
    x[16] = np.finfo(float).eps
    m = np.array([[0.5, 0.5]])
    u = np.zeros(sub.ushape)
    v = np.zeros(sub.vshape)
    v[0, 1] = 1.0
    inward = sub.play(x, m, u, v)
    assert not detect(sub, inward)
    # Exact equality remains visible. Never discard a real equality
    # just because a neighboring acceleration was inside the clip.
    x[16] = 0.0
    exact = sub.play(x, m, u, v)
    assert (0, 1, 0, 1, 1) in detect(sub, exact)
    assert (0, 1, 1, 1, 1) in detect(sub, exact)


def test_replay_partitions_use_full_resets_and_original_weights():
    pytest.importorskip("casadi")
    pytest.importorskip("gym_pybullet_drones")
    from oslqg_bench.lq.flight_history import replay

    t = FlightHistory(make_task("flight-bullet"), PATHS)
    with contextlib.closing(make_engine(t.task)) as engine:
        x = lifted(engine.reset(SEED, 0))
        a = np.random.default_rng(7).uniform(-0.08, 0.08, t.ushape)
        r = t.play(x, MASS, a, -a)
        complete = replay(t, r, engine, SEED, MASS)
        complete.check()
        parts = [replay(t, r, engine, SEED, MASS, leaves=ids) for ids in [[2, 0], [1]]]
        for part in parts:
            part.check()
        assert sum(p.cost for p in parts) == pytest.approx(
            complete.cost, abs=1e-13, rel=0
        )
        assert max(p.state_error for p in parts) == complete.state_error
        assert sum(len(p.lengths) for p in parts) == len(PATHS)
        for bad in [[], [1, 1], [-1], [3], [0.0]]:
            with pytest.raises(ValueError):
                replay(t, r, engine, SEED, MASS, leaves=bad)
