"""Local correspondence to the actual simulator, independent of training."""

import numpy as np
import pytest

from experiments.cartpole_plant import check
from oslqg_bench.cartpole import advance, upright


def test_symbolic_physics_at_upright_and_away():
    ca = pytest.importorskip("casadi")
    y = ca.SX.sym("w", 6)
    next_state = ca.vertcat(*advance(ca.vertsplit(y[:4]), y[4], y[5], ops=ca))
    f = ca.Function("step", [y], [next_state, ca.jacobian(next_state, y)])
    np.testing.assert_allclose(
        np.array(f(np.zeros(6))[1]), upright(), atol=1e-15, rtol=0
    )
    w = np.array([0.3, -0.1, 0.14, 0.6, -0.25, 0.7])
    value, D = f(w)

    def step(w):
        return np.array(advance(w[:4], *w[4:]))

    numeric = np.stack(
        [(step(w + h) - step(w - h)) / (2e-5) for h in 1e-5 * np.eye(6)], axis=1
    )
    np.testing.assert_allclose(np.array(value).ravel(), step(w), atol=1e-14, rtol=0)
    np.testing.assert_allclose(np.array(D), numeric, atol=1e-10, rtol=0)


def test_headless_model_matches_plant():
    pytest.importorskip("safe_control_gym")
    results = check()
    assert results["cases"] == 128
    assert results["max_native_error"] < 1e-11
    errors = results["max_jacobian_errors"]
    assert errors["upright"] < 1e-9
    assert errors["original"] > errors["thin_pole_substeps"] > 1e-4
