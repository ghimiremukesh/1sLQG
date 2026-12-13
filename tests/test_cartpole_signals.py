import numpy as np
import pytest
import torch

from experiments.lq_private import INITIAL
from oslqg_bench.lq.cartpole_signals import CartPoleFeedback, Signals, envelope
from oslqg_bench.lq.cartpole_tree import CartPoleTree
from oslqg_bench.lq.primal_control import FrozenSignals, PrimalControl
from oslqg_bench.lq.primal_deviation import DeviationProblem

pytest.importorskip("casadi")
X = np.array(INITIAL["cartpole"])


@pytest.mark.parametrize("arm", ["lq", "original", "native", "tangent"])
def test_training(arm):
    s = Signals(0, 0.03)
    assert set(map(len, s.histories)) == set(range(50))
    assert len(s.paths) == len(s.histories) + 1
    t = s.physical(arm)
    z = s.initial().requires_grad_()
    p = np.array([0.6, 0.4])
    m = s.masses(z, p)
    np.testing.assert_allclose(m.sum(0).detach(), p, atol=1e-14, rtol=0)
    for h in s.histories:
        idx = t.groups[h]
        for a in (0, 1):
            mass = m[t.groups[h + (a,)]].sum(0)
            torch.testing.assert_close(
                mass / m[idx].sum(0), z[s.histories.index(h)].softmax(-1)[:, a]
            )
    y, _ = envelope(t, X, m, tol=1.0e-12)
    y.backward()
    d = torch.randn(z.shape, dtype=z.dtype, generator=torch.Generator().manual_seed(26))
    eps = 1.0e-4
    plus, minus = [
        envelope(t, X, s.masses(z + e * d, p), tol=1.0e-12)[0].item()
        for e in (eps, -eps)
    ]
    assert (z.grad * d).sum().item() == pytest.approx(
        (plus - minus) / (2 * eps), abs=1.0e-12, rel=1.0e-6
    )


@pytest.mark.parametrize("model", ["original", "native"])
def test_identical_subtrees(model):
    # Duplicate the entire second continuation at a neutral split.
    paths = [(a,) + (0,) * 49 for a in (0, 1)]
    expanded = paths + [(1, 1) + (0,) * 48]
    m = torch.tensor(
        [[0.41, 0.09], [0.09, 0.41]], dtype=torch.float64, requires_grad=True
    )
    z = torch.zeros((2, 2), dtype=torch.float64, requires_grad=True)
    mass = torch.cat([m[:1], m[1:] * z.softmax(-1).T])
    y, a = envelope(CartPoleTree(paths, model), X, m)
    w, b = envelope(CartPoleTree(expanded, model), X, mass)
    assert y.item() == pytest.approx(w.item(), abs=1.0e-13)
    ga = torch.autograd.grad(y, m)[0]
    gb, gz = torch.autograd.grad(w, [m, z])
    torch.testing.assert_close(ga, gb, rtol=0, atol=1.0e-13)
    torch.testing.assert_close(gz, torch.zeros_like(gz), rtol=0, atol=1.0e-13)
    np.testing.assert_allclose(a.variables[1:3], b.variables[1:3], atol=1.0e-11)


@pytest.mark.parametrize("native", [False, True])
def test_conditioned_feedback(native):
    paths = [(0,) * 50, (0,) * 16 + (1,) * 34, (1,) * 50]
    m = np.array([[0.26, 0.04], [0.12, 0.32], [0.12, 0.14]])
    t = CartPoleTree(paths, "native" if native else "original")
    fast = CartPoleFeedback(t, m)
    ref = FrozenSignals(PrimalControl(t.task, paths, nonlinear=native), m)
    for h in [(), (0,) * 16, (1,) * 49]:
        a = fast.decide(X, h)
        b = ref.decide(X, h)
        assert a.shifted == b.shifted
        for i in a.actions:
            for attr in ("actions", "joint", "jacobians"):
                np.testing.assert_allclose(
                    getattr(a, attr)[i], getattr(b, attr)[i], atol=1e-9
                )
    problem = DeviationProblem(fast, native=True)
    z = np.zeros(problem.shape)
    d = np.random.default_rng(253).normal(size=z.shape)
    y = problem.evaluate(X, z)
    eps = 1e-5
    up, down = [problem.evaluate(X, z + e * d) for e in (eps, -eps)]
    np.testing.assert_array_equal(up.actions[(1,)], down.actions[(1,)])
    assert (y.gradient * d).sum() == pytest.approx(
        (up.cost - down.cost) / (2 * eps), abs=1e-9, rel=0
    )


def test_clip_before_encoding():
    paths = [(0,) * 50, (1,) * 50]
    t = CartPoleTree(paths, "original", np.inf)
    m = np.full((2, 2), 0.25)
    d = CartPoleFeedback(t, m).decide(X * 100, ())
    assert d.shifted == (1,)
    assert abs(d.actions[0][0]) == 1.0
    assert abs(d.actions[1][0]) == pytest.approx(0.997)
    assert not any(D.any() for D in d.jacobians.values())
