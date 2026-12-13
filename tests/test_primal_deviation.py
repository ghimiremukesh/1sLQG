import numpy as np
import pytest
import torch

from experiments.lq_private import setup
from oslqg_bench.lq.path_tree import evaluate, response_bounds
from oslqg_bench.lq.primal_control import FrozenSignals, PrimalControl
from oslqg_bench.lq.primal_deviation import DeviationProblem, search
from oslqg_bench.tasks import make_task

pytest.importorskip("casadi")


@pytest.mark.parametrize("native", [False, True])
def test_simultaneous_tree_gradient(native):
    g, x, p = setup("cartpole")
    paths = [(0,) * 50, (1,) * 50]
    m = np.array([[0.43, 0.04], [0.07, 0.46]])
    solver = PrimalControl(make_task("cartpole"), paths, nonlinear=native)
    problem = DeviationProblem(FrozenSignals(solver, m), native=native)
    assert problem.shape == (99, 1)
    start = np.zeros(problem.shape)
    d = np.random.default_rng(6).normal(size=problem.shape)
    y = problem.evaluate(x.numpy(), start)
    eps = 1e-5
    plus, minus = [problem.evaluate(x.numpy(), start + e * d) for e in (eps, -eps)]
    # Both P1 actions at the root precede the current P2 command.
    for h in ((0,), (1,)):
        np.testing.assert_array_equal(plus.actions[h], minus.actions[h])
    assert np.sum(y.gradient * d) == pytest.approx(
        (plus.cost - minus.cost) / (2 * eps), abs=1e-9, rel=0
    )
    result = search(problem, x.numpy(), start, 12)
    assert result.evaluations <= 12
    assert result.score.cost > y.cost
    assert np.max(abs(result.commands)) < 1
    if not native:
        tree = evaluate(g, x, p, torch.tensor(paths), torch.tensor(m))
        exact = response_bounds(g, x, tree)
        assert exact["exact"]
        assert result.score.cost == pytest.approx(exact["upper"], abs=1e-10, rel=0)
    else:
        # Recompute the score on both realized paths using the original stage function.
        replay = 0.0
        for path, weights in zip(paths, m, strict=True):
            for j, w in enumerate(weights):
                for t in range(50):
                    e = path[: t + 1]
                    v = result.commands[problem.index[e[:-1]]]
                    replay += w * solver.task.cost(
                        result.score.states[e], result.score.actions[e], v, j, t == 49
                    )
        assert replay == pytest.approx(result.score.cost, abs=1e-12, rel=0)


def test_response_scaling_preserves_box_and_score():
    from types import SimpleNamespace

    weights = np.array([[0.4], [1e-7], [0.8]])
    targets = np.array([[2.0], [-0.6], [0.2]])

    def evaluate(x, v):
        assert abs(v).max() <= 1.0
        g = (targets - v) * weights
        return SimpleNamespace(cost=-0.5 * np.sum(g * (targets - v)), gradient=g)

    problem = SimpleNamespace(shape=weights.shape, bound=1.0, evaluate=evaluate)
    initial = np.zeros_like(weights)
    with pytest.raises(ValueError, match="Invalid command scale"):
        search(problem, None, initial, 10, scale=initial)
    result = search(problem, None, initial, 10, scale=np.sqrt(weights))
    np.testing.assert_allclose(
        result.commands, np.clip(targets, -1.0, 1.0), atol=1.0e-10, rtol=0
    )
    assert result.score.cost == pytest.approx(-0.2)
