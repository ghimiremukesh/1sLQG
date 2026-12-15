"""CartPole encoding may change at the center of the response search."""

import numpy as np

from oslqg_bench.lq.ordered_effort import OrderedEffort, simultaneous_response
from oslqg_bench.tasks import make_task


def test_cartpole_response_retains_flip_at_center():
    solver = OrderedEffort(make_task("cartpole"))
    x = np.array([0, 0, 0.0017462398047592166, 0])
    p = np.array([0.5, 0.5])
    result = solver.evaluate(x[None], p[None], np.zeros((1, solver.K)))
    low, high = simultaneous_response(solver, x, p, result)
    # Reoptimizing with the self-consistent encoder pattern gives this cost.
    witness = 4.856838946411064e-6
    assert low <= high and low <= witness + 1e-15 <= high + 2e-15
    assert high - low < 2e-12
