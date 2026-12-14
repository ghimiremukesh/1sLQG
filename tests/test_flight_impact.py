from contextlib import closing

import numpy as np
import pytest

from oslqg_bench.engines import make_engine
from oslqg_bench.lq.flight_impact import Impact, native_path
from oslqg_bench.tasks import make_task


def test_reject_jump_and_cusp():
    for f in [lambda v: np.full(24, abs(v[0])), lambda v: np.full(24, float(v[0] > 0))]:
        b = Impact(0, 1, np.zeros((2, 24)), np.zeros((1, 6)), f, np.zeros(30))
        with pytest.raises(ArithmeticError, match="Unresolved"):
            b.pullback(np.ones(24))


def test_native_collision_direction():
    pytest.importorskip("gym_pybullet_drones")
    pytest.importorskip("casadi")
    t = make_task("flight-landing")
    a = np.tile([0.16, 0.05, 0.05, -0.16, 0.05, 0.05], (30, 1))
    p = np.array([0.4, 0.6])
    d = np.random.default_rng(101).uniform(-1.0, 1.0, a.shape)
    with closing(make_engine(t)) as env:
        values, g, count = native_path(env, t, 1, a, p)
        assert count > 0

        def full(z):
            env.reset(1, 0)
            costs = np.zeros(2)
            for k, row in enumerate(z):
                state, done, _ = env.advance(row[:3], row[3:])
                assert not done
                costs += [t.cost(state, row[:3], row[3:], i, k == 29) for i in (0, 1)]
            return costs

        np.testing.assert_array_equal(full(a), values)
        h = 1.0e-7
        check = p @ (full(a + h * d) - full(a - h * d)) / (2 * h)
        np.testing.assert_allclose((g * d).sum(), check, rtol=1e-5, atol=1e-5)
