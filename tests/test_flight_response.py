import contextlib

import numpy as np
import pytest

from oslqg_bench.engines import make_engine
from oslqg_bench.lq.flight_response import NativeLaw, response_search
from oslqg_bench.lq.flight_stopped import FlightHistory
from oslqg_bench.lq.primal_control import PrimalControl
from oslqg_bench.rollout import scenario
from oslqg_bench.tasks import make_task

PATHS = [(1,) * 30, (0,) * 16 + (1,) * 14, (0,) * 30]
MASS = np.array([[0.02, 0.46], [0.1, 0.03], [0.38, 0.01]])
SEED = scenario(900001)[0]


def example(name="flight-landing"):
    return NativeLaw(FlightHistory(make_task(name), PATHS, simultaneous=True), MASS)


@pytest.mark.parametrize("game", ["flight-landing", "flight-bullet"])
def test_riccati_against_sparse_kkt(game):
    pytest.importorskip("casadi")
    law = example(game)
    t = law.tree
    policy = law.linear_feedback()
    root = PrimalControl(t.task, PATHS, bound=100.0)
    rng = np.random.default_rng(908)
    for h in [(), (0,) * 16, (1,) * 23, (0,) * 16 + (1,) * 13]:
        x = rng.normal(size=12)
        sub = root.continuation(h) if h else root
        m = MASS[root.groups[h]]
        result = sub.solve(x, m / m.sum())
        assert not result.active.any()
        ref = np.stack([result.variables[sub.u[g]] for g in sorted(sub.children[()])])
        np.testing.assert_allclose(policy(x, h, ()), ref, atol=1e-10, rtol=1e-10)


@pytest.fixture
def engine():
    pytest.importorskip("gym_pybullet_drones")
    with contextlib.closing(make_engine(make_task("flight-landing"))) as e:
        yield e


def test_observation_and_stopped_cost(engine):
    law = example()
    t = law.tree
    v = np.zeros(t.vshape)
    v[[bool(h) and h[0] == 0 for h in t.response], 2] = -1.0
    visits = {}

    def policy(x, h, past):
        assert len(h) == len(past)
        assert h not in visits
        visits[h] = x.copy()
        for k, (u, a) in enumerate(past):
            np.testing.assert_array_equal(a, v[t.response.index(h[:k])])
        return np.full((len(law.children[h]), 3), [1.2, 0, 0])

    z = law.evaluate(engine, SEED, policy, v)
    assert z.lengths[0] == 30 and z.lengths[1] == z.lengths[2] < 16
    assert len(visits) == sum(z.lengths[:2]) - 1
    assert np.nanmax(abs(z.u)) <= 1
    assert np.linalg.norm(z.u[0] - z.u[1]) > 0.001
    np.testing.assert_array_equal(z.path_cost[1], z.path_cost[2])
    # Decode the actual actions, reconstructing P2 from past commands only.
    for l, path in enumerate(PATHS):
        for i in range(2):
            engine.reset(SEED, i)
            h = ()
            total = 0.0
            for k, label in enumerate(path):
                a = v[t.response.index(h)]
                u = z.u[t.index[path[: k + 1]]]
                matches = [b for b in law.children[h] if np.array_equal(z.u[b], u)]
                assert len(matches) == 1
                h = t.edges[matches[0]]
                x, done, _ = engine.advance(u, a)
                total += t.task.cost(x, u, a, i, done or k == 29)
                if done:
                    break
            assert k + 1 == z.lengths[l]
            assert total == pytest.approx(z.path_cost[l, i], abs=1e-13, rel=0)


def test_response_recomputes_feedback(engine):
    law = example()
    t = law.tree
    v = np.zeros(t.vshape)
    w = v.copy()
    w[0, 0] = 0.8

    def feedback(x, h, past):
        return np.tile([x[9], 0.0, 0.0], (len(law.children[h]), 1))

    a, b = [law.evaluate(engine, SEED, feedback, r) for r in (v, w)]
    np.testing.assert_array_equal(a.u[:2], b.u[:2])
    assert np.linalg.norm(a.u[2] - b.u[2]) > 0.01
    search = response_search(
        law, engine, SEED, feedback, [v, w], pairs=3, rng=np.random.default_rng(6)
    )
    assert search.best.cost == max(search.costs)
    assert len(search.costs) == 8
    assert search.best.cost >= max(a.cost, b.cost)
    with pytest.raises(ValueError):
        law.evaluate(engine, SEED, feedback, np.zeros(t.ushape))
    with pytest.raises(ValueError):
        law.evaluate(engine, SEED, feedback, 2 * w)
    with pytest.raises(ValueError):
        law.evaluate(engine, SEED, lambda *a: np.array([np.nan] * 3), v)
    with pytest.raises(ValueError):
        NativeLaw(FlightHistory(t.task, t.paths), MASS)
