import numpy as np
import pytest
import torch

from experiments.cartpole_full import held_task
from experiments.landing_full import GRIDS, LandingNet, game, state
from experiments.lq_audit import FullIaryTreeIndexer, primal
from experiments.lq_private import INITIAL, informed, lower
from oslqg_bench.rollout import scenario
from oslqg_bench.tasks import make_task


@pytest.mark.parametrize("k", GRIDS)
def test_held_controls_preserve_private_terminal_cost(k):
    fine = make_task("flight-landing")
    coarse = held_task(fine, k)
    h = fine.steps // k
    assert np.isclose(coarse.steps * coarse.dt, 3.0)
    assert not np.array_equal(coarse.Q[0], coarse.Q[1])
    rng = np.random.default_rng(84)
    for kind in (0, 1):
        x = y = state(scenario(900001)[0]).numpy()
        np.testing.assert_allclose(x, INITIAL["flight-landing"])
        a = b = 0.0
        for j in range(k):
            u, v = rng.uniform(-1, 1, (2, 3))
            for i in range(h):
                x = fine.A @ x + fine.B1 @ u + fine.B2 @ v
                a += fine.cost(x, u, v, kind, j == k - 1 and i == h - 1)
            y = coarse.A @ y + coarse.B1 @ u + coarse.B2 @ v
            b += coarse.cost(y, u, v, kind, j == k - 1)
            np.testing.assert_allclose(x, y, rtol=1e-12, atol=1e-12)
        assert a == pytest.approx(b, rel=1e-12, abs=1e-12)


@pytest.mark.parametrize("k", GRIDS)
def test_landing_gradient_and_immediate_value(k):
    g = game(k)
    idx = FullIaryTreeIndexer(2, k)
    spawn, prior, *_ = scenario(900001)
    x = state(spawn)
    p = x.new_tensor(prior)
    torch.manual_seed(51)
    model = LandingNet(k).double()
    alpha = model(x, p)
    loss = primal(g, alpha, idx, x, p)
    assert lower(g, x, p) <= loss + 1e-10
    bias = model.net[-1].bias
    gradient = torch.autograd.grad(loss, bias)[0]
    assert gradient[-(2**k) :].norm() > 0
    direction = gradient / gradient.norm()
    with torch.no_grad():
        values = []
        for step in (1e-5, -2e-5):
            bias.add_(step * direction)
            values.append(primal(g, model(x, p), idx, x, p))
        fd = (values[0] - values[1]) / 2e-5
        torch.testing.assert_close(fd, gradient.norm(), rtol=1e-6, atol=1e-9)
        immediate = torch.full_like(alpha, 0.5)
        immediate[0, 0] = torch.eye(2)
        P, r, c = informed(g)[-1]
        torch.testing.assert_close(
            primal(g, immediate, idx, x, p),
            p @ (0.5 * (P @ x) @ x + r @ x + c),
            atol=1e-10,
            rtol=0.0,
        )
