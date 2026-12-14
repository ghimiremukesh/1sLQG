import contextlib

import numpy as np
import pytest

from oslqg_bench.engines import make_engine
from oslqg_bench.lq.flight_history import FlightHistory
from oslqg_bench.lq.flight_response import NativeLaw, response_search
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


def test_observation_and_full_cost(engine):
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
    assert np.all(z.lengths == 30)
    assert len(visits) == len(t.response)
    assert np.nanmax(abs(z.u)) <= 1
    assert np.linalg.norm(z.u[0] - z.u[1]) > 0.001
    assert np.min(z.states[:, 8]) < 0.12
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


def test_ordered_flight_controller_uses_only_completed_pairs(engine, monkeypatch):
    pytest.importorskip("casadi")
    from oslqg_bench.lq.flight_feedback import FlightFeedback
    from oslqg_bench.lq.flight_history import PUBLIC, lifted
    from oslqg_bench.lq.flight_pattern import Pattern

    task = make_task("flight-bullet")
    t = FlightHistory(task, PATHS)
    x = lifted(engine.reset(SEED, 0))
    m = MASS.copy()
    r = t.play(x, m, np.zeros(t.ushape), np.zeros(t.vshape))
    q = Pattern(t, r, compiled=True).solve(m, tol=1.0e-10)
    policy = FlightFeedback(t, m, q, ())
    a = policy(x[PUBLIC], (), ())
    m[:] = 0.0
    np.testing.assert_array_equal(a, q.rollout.u[t.levels[0]])
    with pytest.raises(ValueError, match="completed"):
        policy(x[PUBLIC], (), [(a[0], np.zeros(3))])
    e = t.index[(0,)]
    v = q.rollout.v[e]
    u = a[0].copy()
    observed, _, _ = engine.advance(u, v)
    baseline = policy(observed, (0,), [(u, v)])
    next_edges = [t.index[(0, 0)]]
    np.testing.assert_allclose(baseline, q.rollout.u[next_edges], atol=1.0e-7, rtol=0)
    engine.reset(SEED, 0)
    changed = v.copy()
    changed[0] += 0.02
    observed, _, _ = engine.advance(u, changed)
    updated = policy(observed, (0,), [(u, changed)])
    assert np.linalg.norm(updated - baseline) > 1.0e-8

    import torch

    from experiments.flight_tangents import reference

    counts = []

    def derivatives(inputs):
        counts.append(len(inputs))
        return reference(torch.from_numpy(inputs))

    batched = FlightFeedback(t, MASS, q, (), tangents=derivatives)
    actual = batched(observed, (0,), [(u, changed)])
    assert counts and min(counts) > 0
    counts.clear()
    small = FlightFeedback(
        t, MASS, q, (), tangents=derivatives, min_batch=2 * len(t.edges) + 1
    )
    np.testing.assert_allclose(
        small(observed, (0,), [(u, changed)]), updated, rtol=0, atol=1e-9
    )
    assert not counts
    np.testing.assert_allclose(actual, updated, rtol=0, atol=1e-9)
    with pytest.raises(ArithmeticError, match="reconstruction"):
        policy(observed, (0,), [(u, v)])
    np.testing.assert_array_equal(a, policy(x[PUBLIC], (), ()))

    # Search stabilization must not substitute a cached command for a failed
    # conditional solve. Exercise both recovery and complete failure.
    from oslqg_bench.lq import flight_feedback

    original = flight_feedback.solve_active
    trials = []

    def stabilized(*args, **options):
        trials.append((options["proximal"], options["repeated"]))
        if not options["repeated"]:
            raise ArithmeticError("stalled")
        return original(*args, **options)

    monkeypatch.setattr(flight_feedback, "solve_active", stabilized)
    retried = policy(observed, (0,), [(u, changed)])
    assert trials == [(0.0, False), (1.0, False), (2.0, True)]
    np.testing.assert_allclose(retried, updated, rtol=0, atol=1.0e-7)

    def stall(*args, **options):
        raise ArithmeticError("cannot verify conditional control")

    monkeypatch.setattr(flight_feedback, "solve_active", stall)
    with pytest.raises(ArithmeticError, match="cannot verify"):
        policy(observed, (0,), [(u, changed)])


def test_controller_transport_only_supplies_an_initialization(monkeypatch):
    from types import SimpleNamespace

    from oslqg_bench.lq import flight_feedback as ff

    history = []
    m = np.array([[0.3, 0.7]])
    x = np.array([1.0, -1.0])
    y = np.array([4.0, 2.0])
    u = np.zeros((1, 3))
    v = np.ones_like(u)

    def play(z, law, a, b):
        assert law is m
        history.append(z.copy())
        return SimpleNamespace(x=z, u=a, v=b)

    def solve(tree, trial, law, **opts):
        assert law is m
        if np.allclose(trial.x, 0.5 * (x + y)):
            raise ArithmeticError("unresolved")
        return SimpleNamespace(
            rollout=SimpleNamespace(u=trial.u + 0.1, v=trial.v - 0.1)
        ), ("warm",)

    monkeypatch.setattr(ff, "solve_active", solve)
    r, pins = ff._transport(SimpleNamespace(play=play), m, x, y, u, v, (), None)
    assert len(history) == 5 and pins == ("warm",)
    np.testing.assert_array_equal(r.x, y)
    np.testing.assert_allclose(r.u, 0.3)
    np.testing.assert_allclose(r.v, 0.7)
