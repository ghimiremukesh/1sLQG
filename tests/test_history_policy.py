"""Causal response checks independent of the affine policy optimizer."""

import numpy as np
import pytest

from experiments.fit_security import problem, replay
from experiments.p2_security import coupled
from oslqg_bench.lq.security import HistoryPolicy, SequenceGame
from tools.hexner_reference import simultaneous_path


def test_coupled_from_game_data():
    g, x, p = problem("coupled")
    seq = SequenceGame.condense(g, x)
    r = seq.fit(p)
    ref = coupled()
    assert abs(r.gap) < 1e-10
    np.testing.assert_allclose(
        r.security, np.array(ref["security"], dtype=float).ravel(), atol=1e-7
    )
    assert abs(r.lower - float(ref["value"])) < 1e-10
    for i, path in enumerate(r.p1):
        np.testing.assert_allclose(path, np.array(ref["P1"][i], dtype=float), atol=1e-9)
        assert abs(replay(g, x, r.p2, path, i) - r.security[i]) < 1e-9
    # P2 can react to arbitrary past controls without knowing a type.
    for u in (-10.0, 0.0, 3.0):
        for i in range(2):
            assert (
                replay(g, x, r.p2, np.array([[u], [1.0], [-u]]), i)
                >= r.security[i] - 1e-10
            )


@pytest.mark.parametrize("k", [10, 12, 14])
def test_hexner_both_players(k):
    g, x, p = problem("hexner", k)
    seq = SequenceGame.condense(g, x)
    r = seq.fit(p)
    assert abs(r.gap) < 1e-9
    for i, path in enumerate(r.p1):
        ref = simultaneous_path(
            np.linspace(0.0, 1.0, k + 1), x, 2 * i - 1, [[0.05, 0.025], [0.05, 0.1]]
        )
        vs = np.stack([r.p2.action(path[:t]) for t in range(k)])
        np.testing.assert_allclose(path, ref["u_traj"], atol=1e-9)
        np.testing.assert_allclose(vs, ref["v_traj"], atol=2e-6)
        assert abs(replay(g, x, r.p2, path, i) - r.security[i]) < 1e-8
    if k == 10:
        assert abs(r.lower + 2880 / 6413) < 1e-10
        # A tiny, but observable, first-move deviation destroys pooling.
        shifted = r.p1.copy()
        shifted[0, 0, 1] += 1e-12
        assert seq.worst_cost(p, shifted) > r.upper + 0.1


def test_prior_and_off_path_costs():
    g, x, _ = problem("hexner", 10)
    x = x + np.linspace(-0.2, 0.15, len(x))
    seq = SequenceGame.condense(g, x)
    p = np.array([0.7, 0.3])
    r = seq.fit(p)
    assert abs(r.gap) < 1e-9
    assert abs(r.security[0] - r.security[1]) > 0.01
    sigma, br = seq.best_response(r.p2)
    rng = np.random.default_rng(143)
    for i in range(2):
        assert abs(replay(g, x, r.p2, br[i], i) - sigma[i]) < 1e-9
        for _ in range(10):
            path = br[i] + rng.normal(size=br[i].shape)
            assert replay(g, x, r.p2, path, i) > sigma[i]
    # The same policy is feasible at a different prior.
    assert np.array([0.5, 0.5]) @ sigma <= seq.fit([0.5, 0.5]).upper + 1e-9


@pytest.mark.parametrize("name,first", [("navigation", 23), ("flight-bullet", 19)])
def test_full_duration_models(name, first):
    g, x, p = problem(name)
    r = SequenceGame.condense(g, x).fit(p)
    assert abs(r.gap) < 1e-8
    assert np.flatnonzero(np.any(r.p1[0] != r.p1[1], axis=1))[0] + 1 == first
    assert (
        abs(p @ [replay(g, x, r.p2, u, i) for i, u in enumerate(r.p1)] - r.lower) < 1e-8
    )


def test_causality_and_domain():
    with pytest.raises(ValueError, match="completed"):
        HistoryPolicy(np.zeros((2, 1)), np.ones((2, 1, 2, 1)))
    g, x, p = problem("hexner", 1)
    seq = SequenceGame.condense(g, x)
    with pytest.raises(ValueError, match="prior"):
        seq.fit([1.0, 0.0])
    r = seq.fit(p)
    assert abs(r.gap) < 1e-10
    # P2 starts at x=1 and minimizes (1+v/2)^2 + 0.05 v^2 horizontally.
    np.testing.assert_allclose(r.p2.action([]), [-5 / 3, 0], atol=1e-12)
    with pytest.raises(ValueError, match="prefix"):
        r.p2.action([[1.0, 1.0]])
    for name in ("manipulation", "cartpole"):
        g, x, p = problem(name)
        with pytest.raises(ValueError, match="P2 lacks"):
            SequenceGame.condense(g, x).fit(p)


def test_incomplete_fit_does_not_imply_equilibrium():
    g, x, p = problem("hexner", 10)
    r = SequenceGame.condense(g, x).fit(p, maxiter=0)
    assert r.gap > 0.01
    assert r.lower <= -2880 / 6413 <= r.upper
