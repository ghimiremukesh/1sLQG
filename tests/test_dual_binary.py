import numpy as np
import pytest
import torch

from experiments.fit_security import problem
from oslqg_bench.lq.dual_actor import DualActor, branch_loss, split
from oslqg_bench.lq.dual_binary import backward


def matrices(g):
    return [
        torch.as_tensor(getattr(g, k), dtype=torch.double)
        for k in ("A", "B1", "B2", "R", "S", "Q", "q", "c")
    ]


@pytest.mark.parametrize(
    "name", ["hexner", "navigation", "flight-bullet", "manipulation"]
)
def test_unrestricted_dual_bellman_and_offpath(name):
    g, x0, _ = problem(name)
    stages = backward(g)
    A, B, D, R, S, Q, q, c = matrices(g)
    tau = g.cfg.tau
    rng = torch.Generator().manual_seed(31)

    def draw(*size):
        return torch.randn(*size, dtype=torch.double, generator=rng)

    for k, st in enumerate(stages):
        x = torch.as_tensor(x0) + draw(31, len(x0))
        p = draw(31, 2).softmax(1)
        z = st.support(x, p)
        loss, v = st.pure(x, z)
        torch.testing.assert_close(loss, torch.zeros_like(loss), atol=1e-10, rtol=0)

        def shortfall(u, x=x, z=z, v=v, k=k):
            y = x @ A.T + u @ B.T + v @ D.T
            a = z - 0.5 * tau * ((u @ R[0] * u).sum(1) - (v @ S[0] * v).sum(1))[:, None]
            if k + 1 < len(stages):
                return stages[k + 1].pure(y, a)[0]
            costs = 0.5 * torch.einsum("bi,tij,bj->bt", y, Q, y) + y @ q.T + c
            return (a - costs).max(1).values

        assert shortfall(draw(31, B.size(1)) * 4).max() < 1e-9
        # Fixed-v convex envelope attained at posterior mean or both endpoints.
        m = p[:, 1] - p[:, 0]
        for sign in (-1, 1):
            mean = m if st.pooled_curvature > 0 else torch.full_like(m, sign)
            u = st.informed(x, mean, v)
            torch.testing.assert_close(shortfall(u), loss, atol=2e-9, rtol=0)


def test_physical_hexner_full_horizon():
    from experiments.dual_reference import homing_controls

    g, x0, _ = problem("hexner")
    A, B, D, R, S, Q, q, c = matrices(g)
    stages = backward(g)
    rng = np.random.default_rng(17)
    for factor in (0.0, 0.5, 10.0):
        x = torch.tensor(x0)
        z = stages[0].support(x, torch.tensor([0.5, 0.5], dtype=x.dtype))
        torch.testing.assert_close(
            z, torch.full_like(z, -2880 / 6413), atol=1e-12, rtol=0
        )
        actions = rng.normal(size=(10, 2)) * factor
        ref = homing_controls(
            x0, actions, torch.stack((R[0].diag(), S[0].diag())).numpy() / 2
        )
        for k, u in enumerate(torch.tensor(actions)):
            _, v = stages[k].pure(x, z)
            np.testing.assert_allclose(v, ref[k], atol=1e-10, rtol=0)
            x = A @ x + B @ u + D @ v
            z = z - g.cfg.tau * (u @ R @ u - v @ S @ v) / 2
        assert (0.5 * (x @ Q @ x) + q @ x + c - z).min() >= -1.0e-10


@pytest.mark.parametrize("name", ["cartpole", "landing", "flight-landing"])
def test_reject_type_dependent(name):
    with pytest.raises(ValueError, match="common"):
        backward(problem(name)[0])


def test_shift_and_gradients():
    torch.manual_seed(7)
    g, x0, _ = problem("hexner")
    s = backward(g)
    x = torch.tensor(x0).repeat(3, 1)
    z = torch.tensor(
        [[0.01, -0.01], [0.13, -0.13], [0.02, -0.02]], requires_grad=True, dtype=x.dtype
    )
    actor = DualActor(len(x0), 2, len(s)).double()
    actor.normalize_from(x, z)
    root = actor.root(x, torch.full_like(z, 0.5))
    torch.testing.assert_close(root.sum(-1), torch.zeros_like(z[:, 0]))
    for k in [0, 3, 9]:
        loss, w, y, v = branch_loss(actor, s[k], k, x, z)
        torch.testing.assert_close((w[..., None] * y).sum(1), z)
        shifted, w2, y2, v2 = branch_loss(actor, s[k], k, x, z + 3)
        for a, b in ((w, w2), (y + 3, y2), (v, v2), (loss + 3, shifted)):
            torch.testing.assert_close(a, b)
        assert torch.autograd.gradcheck(
            lambda z, k=k: branch_loss(actor, s[k], k, x, z)[::3], (z,)
        )
    logits = torch.zeros(2, 4, dtype=x.dtype)
    logits[1, 2] = 3
    offsets = torch.randn(2, 4, 4, dtype=x.dtype)
    z = torch.randn_like(logits)
    w, y = split(z, logits, offsets)
    assert (w[0] > 0).all() and (w[1] == 0).sum() == 3
    torch.testing.assert_close((w[..., None] * y).sum(1), z)


def test_deployed_actor_update():
    from oslqg_bench.lq.dual_actor import DualPolicy

    g, x0, p = problem("hexner")
    x = torch.tensor(x0)
    model = DualActor(len(x), 2, 10).double()
    policy = DualPolicy(g, model, backward(g))
    z = policy.root(x, torch.tensor(p))
    a = policy.decide(0, x, z)
    with torch.no_grad():
        for t in model.parameters():
            t.add_(0.3)
    torch.testing.assert_close(a, policy.decide(0, x, z))
    w, y, v = a
    i = w.argmax()
    u = torch.tensor([0.35, -0.25], dtype=x.dtype)
    z2 = policy.advance(y[i], u, v[i])
    torch.testing.assert_close(
        z2, y[i] - g.cfg.tau * (u @ g.R @ u - v[i] @ g.S @ v[i]) / 2
    )
    x2 = g.A @ x + g.B1 @ u + g.B2 @ v[i]
    p2, y2, _ = policy.decide(1, x2, z2)
    torch.testing.assert_close(p2 @ y2, z2)


@pytest.mark.parametrize("interior", [True, False])
def test_actor_configurations(interior):
    import torch

    from oslqg_bench.lq.dual_actor import DualActor

    model = DualActor(3, 4, 5, interior=interior, separate=True).double()
    x = torch.zeros((7, 3), dtype=torch.double)
    z = torch.randn(7, 4, dtype=torch.double)
    w, y = model(3, x, z)
    torch.testing.assert_close((w[:, :, None] * y).sum(1), z)
    assert (w >= 0).all()
    if interior:
        assert (w > 0).all()
    y.square().mean().backward()
    for k, head in enumerate(model.branches):
        for p in head.parameters():
            if k == 3:
                assert p.grad is not None and torch.isfinite(p.grad).all()
            else:
                assert p.grad is None
