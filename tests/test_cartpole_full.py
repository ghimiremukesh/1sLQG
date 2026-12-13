import numpy as np
import pytest
import torch

from experiments.cartpole_full import GRIDS, SignalingNet, game, held_task
from experiments.lq_audit import FullIaryTreeIndexer, primal
from experiments.lq_private import informed, lower
from oslqg_bench.tasks import make_task


@pytest.mark.parametrize("k", GRIDS)
def test_cartpole_duration_and_cost(k):
    task = make_task("cartpole")
    coarse = held_task(task, k)
    assert coarse.steps * coarse.dt == task.steps * task.dt == 2
    with pytest.raises(ValueError):
        held_task(task, 4)
    h = task.steps // k
    rng = np.random.default_rng(72)
    for kind in (0, 1):
        x = y = rng.uniform(-0.05, 0.05, 4)
        a = b = 0.0
        for j in range(k):
            u, v = rng.normal(size=(2, 1))
            for l in range(h):
                x = task.A @ x + task.B1 @ u + task.B2 @ v
                a += task.cost(x, u, v, kind, j == k - 1 and l == h - 1)
            y = coarse.A @ y + coarse.B1 @ u + coarse.B2 @ v
            b += coarse.cost(y, u, v, kind, j == k - 1)
            np.testing.assert_allclose(x, y, atol=1e-10, rtol=1e-10)
        assert a == pytest.approx(b, rel=1e-10)


@pytest.mark.parametrize("k", GRIDS)
def test_cartpole_whole_tree(k):
    g = game(k)
    idx = FullIaryTreeIndexer(2, k)
    x = g.A.new_tensor([0.03, -0.02, 0.04, 0.01])
    p = g.A.new_tensor([0.75, 0.25])
    torch.manual_seed(55)
    model = SignalingNet(k).double()
    alpha = model(x, p)
    torch.testing.assert_close(alpha, model(2 * x, p))
    v = primal(g, alpha, idx, x, p)
    torch.testing.assert_close(primal(g, alpha, idx, 2 * x, p), 4 * v)
    v.backward()
    assert all(torch.isfinite(par.grad).all() for par in model.parameters())
    assert model.net[-1].bias.grad[-(2**k) :].abs().sum() > 0
    assert lower(g, x, p) <= v + 1e-10
    immediate = torch.full_like(alpha, 0.5)
    immediate[0, 0] = torch.eye(2)
    P, r, c = informed(g)[-1]
    torch.testing.assert_close(
        primal(g, immediate, idx, x, p),
        p @ (0.5 * (P @ x) @ x + r @ x + c),
        atol=1e-10,
        rtol=0.0,
    )
