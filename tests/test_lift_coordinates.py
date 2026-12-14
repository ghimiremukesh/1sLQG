"""Differentiate a coupled terminal loss through the native command map."""

import numpy as np
import pytest

from experiments.lift_coordinates import physical_gradient


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_offset(seed):
    rng = np.random.default_rng(seed)
    a = rng.uniform(-0.25, 0.25, (2, 4))
    arms = rng.normal(size=(2, 3)) * 0.12
    q = rng.normal(size=(6, 6))
    q = q + q.T

    def offsets(u):
        return (0.018 * u[:, :3] + 0.05 * u[:, 3:] * np.cross([0, 0, 1], arms)).ravel()

    def value(u):
        x = offsets(u)
        return x @ q @ x / 2

    expected = physical_gradient(0.018 * (q @ offsets(a)).reshape(2, 3), arms)
    eps = 1e-5
    observed = [
        (value(a + eps * d) - value(a - eps * d)) / (2 * eps)
        for d in np.eye(8).reshape(8, 2, 4)
    ]
    np.testing.assert_allclose(expected.ravel(), observed, atol=1e-13, rtol=0)
