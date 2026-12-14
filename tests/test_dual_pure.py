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


def test_hexner_general_initial_data():
    """Independent scalar homing calculation with nonzero initial velocities."""
    from experiments.amortized_security import TEST
    from experiments.dual_fit import dataset

    g, _, _ = problem("hexner")
    policy = PurePolicy(g)
    X, p = dataset("hexner", 64, TEST)
    # Projections to terminal positions with zero controls.
    h = (19 - 2 * torch.arange(10, dtype=X.dtype)) / 200
    rho = X.new_tensor([[0.05, 0.025], [0.05, 0.1]]) * 0.1
    tail = torch.cat((h.square().flip(0).cumsum(0).flip(0), X.new_zeros(1)))
    D = rho / (rho + tail[:, None, None])
    a, b = (D[1:, :, 1] - D[:-1, :, 1]).T
    H = X.new_zeros(11)
    for k in reversed(range(10)):
        H[k] = b[k] + (H[k + 1] - a[k]).clamp_min(0)
    projection = X.reshape(-1, 2, 4)
    projection = projection[:, :, :2] + projection[:, :, 2:]
    goals = X.new_tensor([[0.0, -1.0], [0.0, 1.0]])
    costs = ((projection[:, :, None, :] - goals) ** 2 * D[0, :, None, :]).sum(-1)
    complete = costs[:, 0] - costs[:, 1]
    m = p[:, 1] - p[:, 0]
    expected = (p * complete).sum(1) - H[0] * (1 - m.square())
    root = policy.initialize(X, p)
    torch.testing.assert_close((root * p).sum(1), expected, atol=2.0e-12, rtol=0)
    torch.testing.assert_close(
        (root - complete).diff().flatten(), 4 * H[0] * m, atol=2.0e-12, rtol=0
    )
    rng = torch.Generator().manual_seed(127)
    for scale in [0.0, 0.5, 10.0]:
        y = projection.clone()
        x, z = X, root
        gap = 4 * H[0] * m
        for k in range(10):
            gain = h[k] / (rho + tail[k])
            r = (gap / (4 * H[k])).clamp(-1, 1)
            v = policy.act(k, x, z)
            desired = torch.stack((torch.zeros_like(r), r), 1)
            torch.testing.assert_close(
                v, (desired - y[:, 1]) * gain[1], atol=1.0e-10, rtol=0
            )
            u = torch.randn(v.shape, dtype=v.dtype, generator=rng) * scale
            s = y[:, 0, 1] + u[:, 1] / gain[0, 1]
            gap = gap + 4 * (a[k] * s - b[k] * r)
            y = y + h[k] * torch.stack((u, v), 1)
            x = x @ g.A.T + u @ g.B1.T + v @ g.B2.T
            z = policy.advance(z, u, v)
        terminal = 0.5 * torch.einsum("bi,tij,bj->bt", x, g.Q, x) + x @ g.q.T + g.c
        assert (terminal - z).min() > -1.0e-10
