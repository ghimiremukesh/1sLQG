import pytest
import torch

from experiments.drone_landing import DroneLanding, audit
from experiments.timing import terms


def test_landing_terminal_and_dynamics():
    g = DroneLanding()
    x = g.A.new_tensor([0.2, 0.3, 0.6, -0.7, 0.1, 0.3, 0.4, -0.4, 0.2, 0.7, 0.6, -0.5])
    a = g.A.new_tensor([[0.5, -0.7, 0.3], [-0.9, 0.4, -0.3]])
    y = g.step_dynamics(x, *a).reshape(2, 6)
    old = x.reshape(2, 6)
    torch.testing.assert_close(y[:, :3], old[:, :3] + 0.1 * old[:, 3:] + 0.005 * a)
    torch.testing.assert_close(y[:, 3:], old[:, 3:] + 0.1 * a)
    for i, site in enumerate([-1, 1]):
        e = old - x.new_tensor([site, site, 0, 0, 0, 0])
        weights = x.new_tensor(([1, 20] if i == 0 else [20, 1]) + [20] * 4)
        torch.testing.assert_close(
            g.terminal_cost_type(i, x), weights @ (e[0].square() - e[1].square())
        )
    with pytest.raises(ValueError, match="type-independent"):
        terms(g)


def test_landing_nominal_tree():
    assert audit() == pytest.approx(
        {
            "learned": 0.1518854131570804,
            "immediate": 0.2344494618010637,
            "pooled": 0.5936246715636746,
        },
        abs=1e-10,
        rel=0,
    )
