import numpy as np
import pytest

from experiments.full_duration_check import innovation_costs
from experiments.timing import terms
from oslqg_bench.full_horizon import FullHorizonPlanner
from oslqg_bench.tasks import make_task


@pytest.mark.parametrize(("simultaneous", "move"), [(False, 18), (True, 19)])
def test_coupled_flight_innovations(simultaneous, move):
    t = make_task("flight-bullet")
    model = FullHorizonPlanner(t, t.steps, 64, "cpu")
    assert model.game.cfg.T == 3 and model.depth == 30
    (*_, d), r = terms(model.game)
    w = innovation_costs(t, simultaneous)
    expected = ((r if simultaneous else 0) - d.cumsum(0)).flip(0).numpy()
    np.testing.assert_allclose(w[:-1], expected, rtol=1e-12, atol=1e-12)
    assert w[-1] == 0.0 and np.argmin(w) + 1 == move
