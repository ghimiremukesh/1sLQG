import numpy as np

from oslqg_bench.lq.binary_signals import BinarySignals
from oslqg_bench.lq.lift_linear import LiftLinear
from oslqg_bench.lq.primal_control import PrimalControl
from oslqg_bench.tasks import make_task


def test_lift_condensation():
    t = make_task("manipulation")
    s = BinarySignals(t.steps, 2, 0.03)
    m = s.masses(s.initial(), [0.45, 0.55]).numpy()
    game = LiftLinear(t, s.paths)
    x = np.random.default_rng(16).normal(size=t.nx) * 0.01
    solver = PrimalControl(t, s.paths, bound=1e6)
    ref = solver.solve(x, m)
    costs, err, peak = game.solve(x, m)
    np.testing.assert_allclose(costs, ref.value_derivative, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(peak, abs(ref.variables[: solver.nc]).max(), atol=1e-10)
    assert err < 1e-9
