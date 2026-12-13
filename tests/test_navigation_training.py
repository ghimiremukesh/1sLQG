import numpy as np
import pytest
import torch

from oslqg_bench import planners
from oslqg_bench.experiment import build
from oslqg_bench.tasks import make_task


def planner(aligned=True):
    torch.manual_seed(4)
    return planners.TreePlanner(
        make_task("navigation"), "riccati", 4, 16, "cpu", 16, align_horizon=aligned
    )


def test_truncated_horizons_use_the_corresponding_suffix():
    x, p = np.zeros(8), [0.4, 0.6]
    m = planner()
    _, full = m.objective(x, p, 4, want_plan=True)
    for h in (1, 2, 3):
        _, short = m.objective(x, p, h, want_plan=True)
        torch.testing.assert_close(short.alpha, full.alpha[-h:, : 2**h])
    old = build(
        {
            "task": "navigation",
            "method": "riccati",
            "depth": 4,
            "width": 16,
            "inner": 16,
        },
        "cpu",
    )
    old.load_state_dict(m.state_dict())
    _, short = old.objective(x, p, 3, want_plan=True)
    torch.testing.assert_close(short.alpha, full.alpha[:3, :8])


def test_training_releases_every_level_and_evaluation_never_searches(monkeypatch):
    def fail(*args, **kwargs):
        pytest.fail("Learned execution cannot search for a revelation time")

    monkeypatch.setattr(planners, "revelation_trees", fail)
    x, p = np.zeros(8), [0.5, 0.5]
    m = planner()
    calls = []
    original = m._inner

    def count(*args):
        calls.append(1)
        return original(*args)

    monkeypatch.setattr(m, "_inner", count)
    loss = m.train_objective(x, p, 4, train_levels=3)
    loss.backward()
    grad = m.net.net[-1].bias.grad.view(4, 16, 2, 2)
    assert grad[0].count_nonzero() == 0
    assert grad[1].abs().max() > 1e-7
    m.zero_grad()
    m.train_objective(x, p, 4, train_levels=4).backward()
    assert m.net.net[-1].bias.grad.view(4, 16, 2, 2)[0].abs().max() > 1e-7
    calls.clear()
    _, deployed = m.objective(x, p, 4, want_plan=True)
    assert len(calls) == 1
    torch.testing.assert_close(
        deployed.alpha, m.net(torch.zeros(8), torch.tensor(p))[0]
    )


def test_continuation_reverses_the_root_gradient():
    m = planner().double()
    m.game.dtype = torch.float64
    x = m.game.A.new_zeros(8)
    p = m.game.A.new_full((2,), 0.5)

    def derivative(continuation):
        a = m.game.A.new_full((4, 16, 2, 2), 0.5)
        delta = torch.eye(2, dtype=x.dtype) - 0.5
        separation = x.new_tensor(0.5, requires_grad=True)
        a[0, 0] = 0.5 + separation * delta
        a[1] = 0.5 + continuation * delta
        cost = m._inner(a, m.index, x, p, False)
        return torch.autograd.grad(cost, separation)[0].item()

    assert derivative(0) < -0.19
    assert derivative(0.99) > 0.009
