import numpy as np
import pytest
import torch
from scipy.optimize import lsq_linear

from oslqg_bench.lq.binary_signals import BinarySignals
from oslqg_bench.lq.navigation_box import NavigationBox, evaluate

X = np.array([-0.41, 0.04, -0.1, 0.12, 0.72, -0.65, 0.1, -0.11])
PATHS = [(0,) * 25, (0,) * 22 + (1,) * 3, (1,) * 25]
M = np.array([[0.49, 0.01], [0.01, 0.48], [0.002, 0.008]])


def dense(t, x, m, shared):
    # Form the design directly in the eight-dimensional physical state.
    paths = t.paths
    groups = {}
    idx = np.zeros(paths.shape, dtype=int)
    for i, path in enumerate(paths):
        for k in range(25):
            key = tuple(path[: k + int(not shared)])
            idx[i, k] = groups.setdefault(key, len(groups))
    G = np.zeros((len(paths), len(groups)))
    for i, row in enumerate(idx):
        for k, col in enumerate(row):
            G[i, col] = (np.linalg.matrix_power(t.task.A, 24 - k) @ t.task.B2)[4, 0]
    w = m.sum(1)
    effort = np.bincount(idx.ravel(), weights=w.repeat(25))
    A = np.vstack((np.sqrt(w)[:, None] * G, np.diag(np.sqrt(t.rho[1] * effort))))
    target = m @ t.task.targets / w[:, None]
    y = (np.linalg.matrix_power(t.task.A, 25) @ x)[4:6]
    b = np.vstack((np.sqrt(w)[:, None] * (target - y), np.zeros((len(groups), 2))))
    a = np.stack(
        [
            lsq_linear(A, v, bounds=(-1.0, 1.0), method="bvls", tol=1.0e-13).x
            for v in b.T
        ],
        1,
    )
    return a[idx]


@pytest.mark.parametrize("shared", [False, True])
def test_disturbance(shared):
    t = NavigationBox(PATHS)
    y = t.tracking(X, M, 2, simultaneous=shared)
    np.testing.assert_allclose(dense(t, X, M, shared), y.controls, rtol=0, atol=1e-10)
    assert y.gap < 1e-20 and y.residual < 1e-11
    assert y.value == pytest.approx(y.lower, abs=1e-13, rel=0)
    assert abs(y.controls).max() == 1
    if shared:
        assert np.array_equal(y.controls[0, :23], y.controls[1, :23])


@pytest.mark.parametrize("limit", [1.0, np.inf])
def test_sparse_and_gradient(limit):
    pytest.importorskip("casadi")
    from oslqg_bench.lq.primal_control import PrimalControl

    t = NavigationBox(PATHS)
    a, b = [t.tracking(X, M, i, limit=limit) for i in (1, 2)]
    s = PrimalControl(t.task, PATHS, bound=min(limit, 100.0))
    r = s.solve(X, M, tol=1.0e-12)
    assert r.value == pytest.approx(a.value - b.value, abs=1e-11, rel=0)
    np.testing.assert_allclose(
        r.value_derivative, a.prices - b.prices, rtol=0, atol=1.0e-10
    )
    for j, path in enumerate(PATHS):
        for k in range(25):
            h = path[: k + 1]
            np.testing.assert_allclose(
                a.controls[j, k], r.variables[s.u[h]], atol=1e-9, rtol=0
            )


def test_logit_derivative():
    s = BinarySignals(25, 0, 0.03)
    t = NavigationBox(s.paths)
    z = s.initial().requires_grad_()

    def objective(z):
        m = s.masses(z, [0.25, 0.75])
        a, b = [t.tracking(X, m.detach().numpy(), i) for i in (1, 2)]
        return (m * torch.tensor(a.prices - b.prices)).sum()

    objective(z).backward()
    d = torch.randn(z.shape, dtype=z.dtype, generator=torch.Generator().manual_seed(12))
    eps = 1.0e-5
    v = (objective(z + eps * d) - objective(z - eps * d)) / (2 * eps)
    assert (z.grad * d).sum().item() == pytest.approx(v.item(), abs=1.0e-9, rel=0)


@pytest.mark.parametrize("bounded", [False, True])
def test_mpe(bounded):
    pytest.importorskip("mpe2")
    from oslqg_bench.engines import make_engine

    t = NavigationBox(PATHS)
    env = make_engine(t.task)
    try:
        x = env.reset(679, 0)
        r = evaluate(t, x, M, bounded=bounded)
        assert abs(r.u).max() <= 1 and abs(r.v).max() <= 1
        assert r.response_gap < 1.0e-20
        total = 0.0
        for j, row in enumerate(M):
            for i, weight in enumerate(row):
                np.testing.assert_array_equal(env.reset(679, i), x)
                for k, (u, v) in enumerate(zip(r.u[j], r.v[j], strict=True)):
                    state, done, _ = env.advance(u, v)
                    assert not done
                    total += weight * t.task.cost(state, u, v, i, k == 24)
        assert total == pytest.approx(r.cost, abs=1.0e-12, rel=0)
    finally:
        env.close()


def test_shifted_feedback_on_realized_state():
    pytest.importorskip("mpe2")
    pytest.importorskip("casadi")
    from oslqg_bench.engines import make_engine
    from oslqg_bench.lq.primal_control import FrozenSignals, PrimalControl

    paths = [(a,) + (0,) * 18 + (b,) * 6 for a in range(2) for b in range(2)]
    m = np.array([[0.25, 0.0], [0.0, 0.25]] * 2)
    t = NavigationBox(paths)
    env = make_engine(t.task)
    try:
        x = env.reset(71, 0)
        r = evaluate(t, x, m, bounded=True)
        assert r.shifts == pytest.approx(0.5)
        law = FrozenSignals(PrimalControl(t.task, paths), m)
        h = ()
        for k, a in enumerate(paths[-1]):
            d = law.decide(x, h)
            if k == 0:
                assert d.shifted == (1,)
            np.testing.assert_allclose(d.actions[a], r.u[-1, k], atol=1e-9, rtol=0)
            # An unrelated legal disturbance cannot change the P1 action here.
            x, done, _ = env.advance(d.actions[a], np.array([0.3, -0.6]))
            assert not done
            h += (a,)
    finally:
        env.close()


def test_unconstrained_optimum():
    from oslqg_bench.full_horizon import FullHorizonPlanner

    t = NavigationBox([(0,) * 25, (0,) * 22 + (1,) * 3])
    p = np.array([0.25, 0.75])
    ref = FullHorizonPlanner(t.task, 25, 64, "cpu")
    c = 0.0
    for d in ref.delta:
        c = min(0.0, c + d.item())
    y = torch.tensor(X)
    value = (
        0.5 * y @ ref.P[-1] @ y
        + torch.tensor(p) @ (ref.r[-1] @ y + ref.c[-1])
        + p.prod() * c
    )
    a, b = (t.tracking(X, np.diag(p), i, limit=np.inf) for i in (1, 2))
    assert a.value - b.value == pytest.approx(value.item(), abs=1e-12, rel=0)
