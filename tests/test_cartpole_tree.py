"""Reference and derivative tests for full-grid CartPole elimination."""

import numpy as np
import pytest

from experiments.lq_private import INITIAL
from oslqg_bench.lq.cartpole_tree import CartPoleTree
from oslqg_bench.lq.primal_control import PrimalControl

pytest.importorskip("casadi")
X = np.array(INITIAL["cartpole"])
M = np.array([[0.26, 0.04], [0.12, 0.32], [0.12, 0.14]])
PATHS = [(0,) * 50, (0,) * 16 + (1,) * 34, (1,) * 50]


@pytest.mark.parametrize(
    "model,bound",
    [("original", np.inf), ("original", 0.1), ("native", 1.0), ("native", 0.1)],
)
def test_elimination(model, bound):
    t = CartPoleTree(PATHS, model, bound)
    a = t.solve(X, M, tol=1e-12)
    s = PrimalControl(t.task, PATHS, nonlinear=model == "native", bound=min(100, bound))
    r = s.solve(X, M, tol=1e-12)
    assert a.active == np.count_nonzero(r.active)
    assert a.value == pytest.approx(r.value, abs=1e-12, rel=0)
    np.testing.assert_allclose(a.prices, r.value_derivative, atol=1e-11, rtol=0)
    for h in s.edges:
        j = t.index[h]
        np.testing.assert_allclose(
            a.variables[j],
            np.r_[
                r.variables[s.x[h]],
                r.variables[s.u[h]],
                r.variables[s.v[h]],
                r.variables[s.lam[h]] / M[s.groups[h]].sum(),
            ],
            rtol=0,
            atol=1e-10,
        )
        if len(h) == 1:
            np.testing.assert_allclose(
                a.feedback[j],
                np.vstack((r.state_derivative[s.u[h]], r.state_derivative[s.v[h]])),
                atol=1e-9,
                rtol=0,
            )
    assert t.solve(X, M, warm=a.variables).iterations == 0


@pytest.mark.parametrize("model", ["original", "tangent", "native"])
def test_derivatives(model):
    rng = np.random.default_rng(62)
    paths = rng.integers(2, size=(6, 50))
    paths[:3, :19] = 0
    m = rng.dirichlet(np.ones(6), size=2).T / 2
    d = rng.normal(size=m.shape)
    d -= d.mean(0)
    t = CartPoleTree(paths, model)
    a = t.solve(X, m, tol=1e-12)
    eps = 1.0e-6
    up, down = [t.solve(X, m + e * d, tol=1e-12) for e in (eps, -eps)]
    assert (up.value - down.value) / (2 * eps) == pytest.approx(
        (a.prices * d).sum(), abs=1e-10, rel=0
    )
    h = tuple(paths[0, :19])
    layer = t.continuation(h)
    conditional = m[t.groups[h]]
    conditional /= conditional.sum()
    x = a.variables[t.index[h], :4]
    v = rng.normal(size=4)
    up, down = [layer.solve(x + e * v, conditional, tol=1e-12) for e in (eps, -eps)]
    for edge in layer.children[()]:
        j = layer.index[edge]
        grad = (up.variables[j, 4:6] - down.variables[j, 4:6]) / (2 * eps)
        np.testing.assert_allclose(
            grad, a.feedback[t.index[h + edge]] @ v, atol=1e-8, rtol=1e-7
        )


def test_invalid_or_nonsmooth():
    with pytest.raises(ValueError):
        CartPoleTree([(0,) * 49], "native")
    t = CartPoleTree(PATHS, "original")
    a = t.solve(X, M)
    with pytest.raises(ValueError):
        t.solve(X, M * 2)
    box = abs(a.variables[:, 4:6]).max()
    with pytest.raises(ArithmeticError, match="ambiguous"):
        CartPoleTree(PATHS, "original", box).solve(X, M, warm=a.variables)
    with pytest.raises(ArithmeticError, match="iteration limit"):
        t.solve(X, M, maxiter=0)
    with pytest.raises(ValueError):
        CartPoleTree(PATHS, "native").solve(np.ones(4) * 3, M)
