import numpy as np
import pytest
import torch

from experiments.lq_private import INITIAL
from oslqg_bench.lq.cartpole_response import Response
from oslqg_bench.lq.cartpole_signals import CartPoleFeedback, Signals
from oslqg_bench.lq.cartpole_tree import CartPoleTree
from oslqg_bench.lq.primal_deviation import DeviationProblem

pytest.importorskip("casadi")

X = np.array(INITIAL["cartpole"])


def compare(t, x, m, v):
    law = CartPoleFeedback(t, m)
    a = Response(law).evaluate(x, v)
    b = DeviationProblem(law, native=True).evaluate(x, v)
    assert a.cost == pytest.approx(b.cost, abs=1e-11, rel=0)
    np.testing.assert_allclose(a.gradient, b.gradient, rtol=0, atol=1e-10)
    for h, u in b.actions.items():
        np.testing.assert_allclose(a.states[t.index[h]], b.states[h], atol=1e-9, rtol=0)
        assert a.actions[t.index[h]] == pytest.approx(u[0], abs=1e-9, rel=0)
    assert np.isfinite(a.actions).sum() == len(b.actions)
    return a


@pytest.mark.parametrize("arm", ["native", "lq", "tangent", "original"])
def test_unequal_posterior_and_history(arm):
    torch.set_num_threads(1)
    s = Signals(2, 0.03)
    t = s.physical(arm)
    m = s.masses(s.initial(), [0.08, 0.92]).numpy()
    d = np.random.default_rng(4).uniform(-0.12, 0.12, (len(t.parents), 1))
    compare(t, X, m, d)


@pytest.mark.parametrize(
    "model,bound", [("native", 0.1), ("tangent", 0.1), ("original", np.inf)]
)
def test_active_and_shifts(model, bound):
    t = CartPoleTree([(1,) * 50, (0,) * 50], model, bound)
    x = X if np.isfinite(bound) else 5 * X
    y = compare(t, x, np.full((2, 2), 0.25), np.zeros((99, 1)))
    assert y.shifts == pytest.approx(0.5)
    assert np.nanmax(abs(y.actions)) == pytest.approx(min(bound, 1.0))


def test_full_horizon_after_crossing_track_threshold():
    t = CartPoleTree([(0,) * 50], "original", np.inf)
    y = compare(
        t, np.array([2.39, 3.0, 0.4, 0.0]), np.array([[0.5, 0.5]]), np.ones((50, 1))
    )
    assert np.isfinite(y.actions).sum() == 50
    assert y.early == 0.0
