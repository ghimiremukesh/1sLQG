import numpy as np
import pytest

from oslqg_bench.lq.flight_box import POS, BoxFeedback, FlightBox
from oslqg_bench.lq.flight_history import FlightHistory
from oslqg_bench.lq.flight_response import NativeLaw
from oslqg_bench.lq.primal_control import PrimalControl
from oslqg_bench.tasks import make_task

PATHS = [(1,) * 30, (0,) * 30, (1,) * 10 + (0,) * 20]
M = np.array([[0.03, 0.31], [0.27, 0.08], [0.21, 0.10]])
X = np.array([-0.3, -0.47, 0.77, 0.14, -0.2, 0.01, 0.34, -0.5, 0.8, 0.15, 0.03, -0.01])


@pytest.mark.parametrize("name", ["flight-bullet", "flight-landing"])
def test_box_against_sparse_stationarity(name):
    pytest.importorskip("casadi")
    task = make_task(name)
    t = FlightHistory(task, PATHS)
    model = FlightBox(t)
    for k in range(30):
        B = np.linalg.matrix_power(task.A, 29 - k) @ np.c_[task.B1, task.B2]
        np.testing.assert_allclose(B[POS], model.h[k] * np.eye(6), rtol=0, atol=1e-15)
    actual = model.solve(X, M, limit=0.30)
    sparse = PrimalControl(task, PATHS, bound=0.30)
    ref = sparse.solve(X, M)
    assert ref.active.any()
    assert actual.value == pytest.approx(ref.value, abs=1e-10, rel=0)
    np.testing.assert_allclose(
        actual.path_cost, ref.value_derivative, atol=1e-10, rtol=0
    )
    for a, ind in [(actual.u, sparse.u), (actual.v, sparse.v)]:
        np.testing.assert_allclose(
            a, [ref.variables[ind[h]] for h in t.edges], rtol=0, atol=1e-9
        )
    d = np.array([[0.2, 0.1], [-0.3, 0.2], [0.1, -0.3]])
    eps = 1e-5
    fd = (
        model.solve(X, M + eps * d, limit=0.30).value
        - model.solve(X, M - eps * d, limit=0.30).value
    ) / (2 * eps)
    assert fd == pytest.approx((actual.path_cost * d).sum(), abs=1e-8, rel=0)


@pytest.mark.parametrize("name", ["flight-bullet", "flight-landing"])
def test_unbounded_riccati_and_conditioning(name):
    task = make_task(name)
    t = FlightHistory(task, PATHS)
    simultaneous = FlightHistory(task, PATHS, simultaneous=True)
    linear = NativeLaw(simultaneous, M).linear_feedback()
    feedback = BoxFeedback(t, M)
    model = FlightBox(t)
    for limit in [np.inf, 1.0]:
        r = model.solve(X, M, limit=limit)
        x = np.empty((len(t.edges) + 1, 12))
        x[-1] = X
        for j, h in enumerate(t.edges):
            x[j] = task.A @ x[t.parent[j]] + task.B1 @ r.u[j] + task.B2 @ r.v[j]
        for h in [(), (1,) * 10, (0,) * 29]:
            sub, leaves, ids = t.continuation(h)
            state = x[t.index.get(h, -1)]
            m = M[leaves] / M[leaves].sum()
            conditional = FlightBox(sub).solve(state, m, limit=limit)
            np.testing.assert_allclose(conditional.u, r.u[ids], atol=1e-10, rtol=0)
            np.testing.assert_allclose(conditional.v, r.v[ids], atol=1e-10, rtol=0)
            policy = linear if np.isinf(limit) else feedback
            past = tuple(
                (r.u[t.index[h[:k]]], r.v[t.index[h[:k]]]) for k in range(1, len(h) + 1)
            )
            np.testing.assert_allclose(
                policy(state, h, past), conditional.u[sub.levels[0]], atol=1e-10, rtol=0
            )
    with pytest.raises(ValueError):
        FlightBox(simultaneous)
    with pytest.raises(ValueError):
        model.solve(X, M * 2)


@pytest.mark.parametrize("name", ["flight-bullet", "flight-landing"])
@pytest.mark.parametrize("limit", [0.30, 1.0, np.inf])
def test_opening_gain(name, limit):
    t = FlightHistory(make_task(name), PATHS)
    d = np.random.default_rng(93).normal(size=12)
    eps = 1e-6
    for h in [(), (1,) * 10, (0,) * 29]:
        sub, leaves, _ = t.continuation(h)
        model = FlightBox(sub)
        m = M[leaves] / M[leaves].sum()
        z = model.solve(X, m, limit=limit, sensitivity=True)
        a, b = [
            model.solve(X + l * eps * d, m, limit=limit).u[sub.levels[0]]
            for l in (1, -1)
        ]
        np.testing.assert_allclose(
            z.opening_gain @ d, (a - b) / (2 * eps), atol=1e-8, rtol=1e-7
        )
