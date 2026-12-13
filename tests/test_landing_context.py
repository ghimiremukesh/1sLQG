import numpy as np
import pytest

from experiments.landing_context import (
    LandingPolicy,
    SequenceGame,
    problem,
    upper_bound,
)
from experiments.simulator_curves import ROOT
from oslqg_bench.lq.landing_context import augmented


@pytest.mark.parametrize("name", ["landing", "flight-landing"])
def test_landing_inputs_and_physical_cost(name):
    g, x, _ = problem(name)
    model = LandingPolicy.load(ROOT.parent / "amortized" / (name + ".npz"))
    H = augmented(g)
    seq = SequenceGame.condense(g, x)
    m = len(seq.matrix[0]) - 1
    T = np.eye(len(H[0]), m + 1)
    T[m:, -1] = np.r_[x, 1.0]
    np.testing.assert_allclose(T.T @ H @ T, seq.matrix, atol=1e-12)
    for a in [0.055, 0.5, 0.945]:
        p = np.array([a, 1 - a])
        i, w, u, policy, pred = model(x, p)
        np.testing.assert_allclose(np.bincount(i, weights=w), p, rtol=0, atol=1e-12)
        L = seq.best_response(policy)[0] @ p
        np.testing.assert_allclose(pred, L, rtol=0, atol=1e-7)
        assert upper_bound(seq, p, i, w, u) >= L - 1e-10
        assert len(u) in (2, 3, 4)
    with pytest.raises(ValueError):
        model(x, [1, 0])
