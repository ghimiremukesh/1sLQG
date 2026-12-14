import pytest
import torch

from experiments.fit_security import problem
from oslqg_bench.lq.dual_actor import DualActor
from oslqg_bench.lq.dual_pure import PurePolicy


@pytest.mark.parametrize(
    "name", ["hexner", "navigation", "flight-bullet", "manipulation"]
)
def test_one_command(name):
    game, x0, p0 = problem(name)
    model = DualActor(len(x0), 2, game.cfg.K).double()
    policy = PurePolicy(game, model)
    x = torch.tensor(x0, dtype=torch.double)
    p = torch.tensor(p0, dtype=torch.double)
    z = policy.initialize(x, p)
    torch.testing.assert_close(z, model.root(x, p))
    with torch.no_grad():
        for w in model.parameters():
            w.zero_()
    torch.testing.assert_close(policy.initialize(x, p), z)
    A, B, D, R, S, Q, q, c = [
        torch.as_tensor(getattr(game, key), dtype=x.dtype)
        for key in ("A", "B1", "B2", "R", "S", "Q", "q", "c")
    ]
    bound = policy.stages[0].pure(x, z)[0]
    for k in range(game.cfg.K):
        v = policy.act(k, x, z)
        assert v.shape == (D.shape[1],)
        u = torch.cos(torch.arange(B.shape[1], dtype=x.dtype) + k)
        new = policy.advance(z, u, v)
        torch.testing.assert_close(new, z - game.cfg.tau * (u @ R @ u - v @ S @ v) / 2)
        x, z = A @ x + B @ u + D @ v, new
    assert (z - 0.5 * (x @ Q @ x) - q @ x - c).max() <= bound + 1e-8


@pytest.mark.parametrize("name", ["cartpole", "landing", "flight-landing"])
def test_no_unsupported_substitution(name):
    g, x, _ = problem(name)
    with pytest.raises(ValueError, match="common"):
        PurePolicy(g, DualActor(len(x), 2, g.cfg.K).double())
