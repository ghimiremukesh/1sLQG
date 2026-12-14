import pytest
import torch

from experiments.fit_security import problem
from oslqg_bench.lq.dual_binary import backward
from oslqg_bench.lq.dual_response_tree import ResponseTree

COMMON = ["hexner", "navigation", "flight-bullet", "manipulation"]


@pytest.mark.parametrize("name", COMMON + ["cartpole", "landing", "flight-landing"])
def test_full_game(name):
    g, x0, _ = problem(name)
    k = g.cfg.K
    x = torch.as_tensor(x0, dtype=torch.double).expand(2, -1)
    t = ResponseTree(g, [[1] + [0] * (k - 1), [0] * k, [0] * (k - 1) + [1]], [1, 0, 1])
    mass = x.new_tensor([[1.0, 2.0, 3.0], [2.0, 1.0, 1.0]], requires_grad=True)
    r = t.solve(x, mass)
    assert len(r.v) == len(r.u) == k
    assert r.v[0].shape == (2, 1, t.nv)
    assert r.u[0].shape == (2, 2, t.nu)
    p = mass / mass.sum(1, keepdim=True)
    if name in COMMON:
        prior = torch.stack((p[:, 1], p[:, 0] + p[:, 2]), 1)
        z = backward(g)[0].support(x, prior)
        assert ((prior * z).sum(1) <= r.value + 1.0e-9).all()
    a = torch.autograd.grad(r.value.sum(), mass)[0]
    b = torch.autograd.grad(t.solve(x, mass, envelope=True).value.sum(), mass)[0]
    torch.testing.assert_close(a, b, atol=1e-9, rtol=1e-8)
    torch.testing.assert_close(
        a, (r.costs - r.value[:, None]) / mass.sum(1, keepdim=True)
    )


def test_direct_extensive_form():
    g, _, _ = problem("coupled")
    # Different type costs, unequal numbers of children and unsorted leaves.
    paths = [[3, 0, 8], [0, 2, 1], [3, 0, 0], [0, 0, 0]]
    typ = [1, 1, 0, 0]
    t = ResponseTree(g, paths, typ)
    x = torch.tensor([[0.3]], dtype=torch.double, requires_grad=True)
    w = x.new_tensor([[0.15, 0.23, 0.21, 0.41]], requires_grad=True)
    ans = t.solve(x, w)

    def func(s, p):
        res = t.solve(s, p)
        return res.value, res.announcement

    assert torch.autograd.gradcheck(func, (x, w))
    # Build the dense first-order equations without a Riccati recursion.
    nodes = sorted(
        {tuple(h[:i]) for h in paths for i in range(4)}, key=lambda h: (len(h), h)
    )
    n = sum(len(h) < 3 for h in nodes)

    def cost(actions):
        v, u = actions[:n], actions[n:]
        rows = []
        for h, i in zip(paths, typ, strict=True):
            s = x[0, 0]
            c = 0.0
            for k in range(3):
                a = u[nodes.index(tuple(h[: k + 1])) - 1]
                b = v[nodes.index(tuple(h[:k]))]
                c = c + g.cfg.tau * (g.R[i][0][0] * a * a - g.S[i][0][0] * b * b) / 2
                s = g.A[0][0] * s + g.B1[0][0] * a + g.B2[0][0] * b
            rows.append(c + g.Q[i][0][0] * s * s / 2 + g.q[i][0] * s + g.c[i])
        return torch.stack(rows)

    f = lambda a: w[0] @ cost(a)
    zero = x.new_zeros(n + len(nodes) - 1)
    a = torch.linalg.solve(
        torch.autograd.functional.hessian(f, zero),
        -torch.autograd.functional.jacobian(f, zero),
    )
    torch.testing.assert_close(a, torch.cat([j.flatten() for j in ans.v + ans.u]))
    torch.testing.assert_close(ans.costs[0], cost(a))


def test_invalid():
    g, _, _ = problem("coupled")
    x = torch.zeros(1, 1, dtype=torch.double)
    with pytest.raises(ValueError):
        ResponseTree(g, [[0]], [0])
    with pytest.raises(ValueError):
        ResponseTree(g, [[0], [0]], [1, 0], start=2)
    g.S = [[[-1.0]], [[1.0]]]
    t = ResponseTree(g, [[0], [1]], [0, 1], start=2)
    with pytest.raises(ValueError):
        t.solve(x, x.new_tensor([[0.0, 1.0]]))
    with pytest.raises(torch.linalg.LinAlgError):
        t.solve(x, x.new_ones(1, 2))


def test_initial_target_depends_on_prior_only_up_to_common_offset():
    game, x0, _ = problem("hexner")
    s = backward(game)[0]
    x = torch.as_tensor(x0, dtype=torch.double)
    p = x.new_tensor([[0.5, 0.5], [0.25, 0.75]])
    z = s.support(x, p)
    w, v = s.pure(x, z)
    w2, v2 = s.pure(x, z + 7)
    torch.testing.assert_close(v, v2)
    torch.testing.assert_close(w2, w + 7)
    zero, v0 = s.pure(x, torch.zeros_like(z))
    gap = zero + (p * z).sum(1)
    torch.testing.assert_close(gap[0], x.new_zeros(()))
    torch.testing.assert_close(v0[0], v[0])
    assert gap[1] > 0.07 and (v0[1] - v[1]).norm() > 1.0


def test_three_types_and_suffix_aggregation():
    from oslqg_bench.lq.dual_response_net import ResponseNet

    g, _, _ = problem("coupled")
    for key in ("Q", "q", "c", "R", "S"):
        getattr(g, key).append(getattr(g, key)[0])
    x = torch.tensor([[0.25], [-0.24]], dtype=torch.double)
    net = ResponseNet(g, [[0, 0], [1, 0], [0, 1]], x[0], x.new_ones(1))
    p = x.new_tensor([[0.2, 0.3, 0.5], [0.05, 0.55, 0.4]])
    a = net(x, prior=p)
    torch.testing.assert_close(a.mass.sum(1), p)
    z = a.target.detach()
    assert net.family(0)[0].horizon == 3
    for k in range(3):
        r = net(x, z=z, k=k)
        assert r.mass.shape == (2, 3 - k, 3)
        shift = net(x, z=z + 3.0, k=k)
        torch.testing.assert_close(r.v, shift.v)
        torch.testing.assert_close(r.loss - 3.0, shift.loss)
        torch.testing.assert_close(r.mass, shift.mass)
        u = x.new_tensor([[0.8], [-0.1]])
        z = net.advance(z, u, r.v)
    a.loss.mean().backward()
    assert all(
        w.grad is not None and torch.isfinite(w.grad).all()
        for w in net.root.parameters()
    )


@pytest.mark.parametrize("name", COMMON)
def test_common_action_and_gradient(name):
    from oslqg_bench.lq.dual_centered import TypeValues

    game, x0, _ = problem(name)
    stages = TypeValues(game)
    k = game.cfg.K
    paths = [[0] * k, [0] * (k - 1) + [1], [1] * k, [1] + [0] * (k - 1)]
    tree = ResponseTree(game, paths, [0, 1, 1, 0])
    x = torch.tensor(x0, dtype=torch.double)[None].requires_grad_()
    logits = x.new_tensor([[1.0, 0.1, -0.5, -0.25]], requires_grad=True)
    w = logits.softmax(1)
    p = torch.stack([w[:, [0, 3]].sum(1), w[:, [1, 2]].sum(1)], 1)
    v = stages.command(0, x, p)
    r = tree.solve(x, w)
    torch.testing.assert_close(v, r.announcement, atol=1e-10, rtol=1e-10)
    grad1 = torch.autograd.grad(v.sum(), (x, logits), retain_graph=True)
    grad2 = torch.autograd.grad(r.announcement.sum(), (x, logits))
    torch.testing.assert_close(grad1, grad2, atol=1e-9, rtol=1e-9)


@pytest.mark.parametrize("name", ["landing", "cartpole"])
def test_centered_network_and_unequal_hessians(name):
    from oslqg_bench.lq.dual_centered import MarginalNet

    g, x0, _ = problem(name)
    x = torch.tensor(x0, dtype=torch.double)[None]
    net = MarginalNet(g, x[0], torch.ones_like(x[0]))
    d, _v = net.reference(0, x)
    z = d + x.new_tensor([[0.1, 0.2]])
    p = net(0, x, z)
    torch.testing.assert_close(net(0, x, z + 4), p)
    torch.testing.assert_close(p, x.new_tensor([[0.45, 0.55]]))
    assert torch.autograd.gradcheck(
        lambda a, b: net(0, a, b), (x.requires_grad_(), z.requires_grad_())
    )
    with pytest.raises(ValueError):
        net.reference.command(0, x, p)
