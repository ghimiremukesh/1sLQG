import pytest
import torch

from experiments.cartpole_full import game as cartpole
from experiments.landing_full import game as landing
from experiments.lq_audit import hexner
from oslqg_bench.lq.path_tree import evaluate, insertion_prices
from oslqg_bench.lq.primal_response import fixed_tree


def dense(paths, m, p):
    K = paths.shape[1]
    a = p.new_full((K, 2**K, 2, 2), 0.5)
    for k in range(K):
        for h in range(2**k):
            mask = (paths[:, :k] @ 2 ** torch.arange(k - 1, -1, -1)) == h
            b = torch.stack([m[mask & (paths[:, k] == j)].sum(0) for j in range(2)], 1)
            a[k, h] = torch.where(
                b.sum(1, keepdim=True) > 0,
                b / b.sum(1, keepdim=True).clamp_min(1e-15),
                0.5,
            )
    return a


@pytest.mark.parametrize("factory", [hexner, cartpole, landing])
def test_values_gradients_and_reopening(factory):
    g = factory(5)
    x = torch.linspace(-0.31, 0.2, g.dx, dtype=g.dtype)
    p = g.A.new_tensor([0.4, 0.6])
    paths = torch.tensor(
        [[0, 0, 0, 0, 0], [0, 1, 1, 0, 0], [1, 0, 1, 0, 1], [1, 1, 0, 1, 0]]
    )
    z = torch.randn(
        4,
        2,
        dtype=g.dtype,
        generator=torch.Generator().manual_seed(21),
        requires_grad=True,
    )
    m = z.softmax(0) * p
    tree = evaluate(g, x, p, paths, m)
    _, _, sol = fixed_tree(g, dense(paths, m, p), p)
    val = sol.value_at_root(x)
    torch.testing.assert_close(tree.value, val, rtol=0, atol=1e-10)

    def grad(y):
        return torch.autograd.grad(y, z, retain_graph=True)[0]

    torch.testing.assert_close(grad(tree.value), grad(val), atol=1e-9, rtol=1e-8)
    existing, missing = insertion_prices(g, x, tree)
    torch.testing.assert_close(
        grad(tree.value), grad((m * existing).sum()), atol=1e-10, rtol=1e-8
    )
    torch.testing.assert_close((existing * m).sum(), val, atol=1e-10, rtol=0)
    # Add previously absent edge 001. Its type-0 continuation is known.
    prefixes, prices = missing[2]
    assert prefixes[0].tolist() == [0, 0]
    expected = prices[0, 0] - existing[0, 0]
    new_path = torch.tensor([[0, 0, 1, 1, 1]])

    def changed(h):
        change = m.new_tensor([[h, 0.0]])
        mass = torch.cat([m[:1] - change, m[1:], change])
        return evaluate(g, x, p, torch.cat([paths, new_path]), mass).value

    h = 1e-4
    approx = (-3 * tree.value + 4 * changed(h) - changed(2 * h)) / (2 * h)
    torch.testing.assert_close(expected, approx, rtol=1e-4, atol=1e-7)


def test_coalescence_and_horizon():
    g = hexner(5)
    p = g.default_prior()
    x = g.default_initial_state()
    paths = torch.zeros(2, 5, dtype=torch.long)
    t = evaluate(g, x, p, paths, torch.diag(p))
    assert all(len(v) == 1 for v in t.joint)
    assert abs(t.value.item()) < 1e-12
    with pytest.raises(ValueError, match="full-length"):
        evaluate(g, x, p, paths[:, :4], torch.diag(p))


@pytest.mark.parametrize("name", ["cartpole", "flight-landing"])
def test_native_grid_and_heterogeneous_terminal(name):
    """Also compare to the independently derived one-unresolved-prefix recursion."""
    from experiments.lq_private import informed, objective, setup

    g, x, p = setup(name)
    K = g.cfg.K
    assert K == {"cartpole": 50, "flight-landing": 30}[name]
    z = torch.linspace(-3.0, -0.5, K, dtype=x.dtype, requires_grad=True)
    kinds = torch.arange(K) % 2
    f = z.sigmoid()
    remain = p
    masses = []
    for i in range(K):
        take = f[i] * remain * torch.nn.functional.one_hot(kinds[i], 2)
        masses.append(take)
        remain = remain - take
    rows = torch.cat(
        [torch.eye(K, dtype=torch.long), torch.zeros(1, K, dtype=torch.long)]
    )
    tree = evaluate(g, x, p, rows, torch.stack([*masses, remain]))
    ref = objective(g, x, p, informed(g), f[:, None], kinds[:, None])[0]
    torch.testing.assert_close(tree.value, ref, atol=1e-11, rtol=1e-10)
    torch.testing.assert_close(
        torch.autograd.grad(tree.value, z, retain_graph=True)[0],
        torch.autograd.grad(ref, z)[0],
        atol=1e-11,
        rtol=1e-8,
    )
    assert len(tree.parents) == K
    assert len(tree.prefixes[-1]) == K + 1


@pytest.mark.parametrize("name", ["cartpole", "flight-landing"])
def test_new_mixed_branch_at_full_horizon(name):
    """At zero support the derivative depends on the entire entrant law."""
    from experiments.lq_private import setup

    g, x, p = setup(name)
    K = g.cfg.K
    paths = torch.zeros(1, K, dtype=torch.long)
    base = evaluate(g, x, p, paths, p[None])
    donor, _ = insertion_prices(g, x, base)
    incoming = x.new_tensor([0.32, 0.68])
    # The incoming branch has a nondegenerate type mix and multiple distinct tails.
    extra = torch.zeros(2, K, dtype=torch.long)
    extra[:, 0] = 1
    extra[1, 1] = 1
    conditional = x.new_tensor([[0.15, 0.5], [0.17, 0.18]])
    aug = evaluate(g, x, incoming, extra, conditional)
    derivative = aug.value - donor[0] @ incoming

    def mass_shift(h):
        full = torch.cat([paths, extra])
        return evaluate(
            g, x, p, full, torch.cat([(p - h * incoming)[None], h * conditional])
        ).value

    h = 1e-4
    approx = (-3 * base.value + 4 * mass_shift(h) - mass_shift(2 * h)) / (2 * h)
    torch.testing.assert_close(approx, derivative, rtol=1e-5, atol=2e-8)


@pytest.mark.parametrize("factory", [hexner, cartpole, landing])
def test_encoded_response_replays_dense(factory):
    from oslqg_bench.lq.path_tree import response_bounds
    from oslqg_bench.lq.primal_response import best_response, response_interval

    g = factory(5)
    x = torch.linspace(-0.4, 0.2, g.dx, dtype=g.dtype)
    p = g.A.new_tensor([0.3, 0.7])
    paths = torch.cartesian_prod(*[torch.arange(2)] * 5)
    z = torch.randn(32, 2, dtype=g.dtype, generator=torch.Generator().manual_seed(8))
    m = z.softmax(0) * p
    a = dense(paths, m, p)
    out = response_bounds(g, x, evaluate(g, x, p, paths, m), delta=0.03)
    ref = response_interval(g, a, x, p, delta=0.03)
    for key in ("feasible", "primal", "allowance"):
        assert out[key] == pytest.approx(ref[key], abs=1e-10)
    if factory is cartpole:
        assert not out["exact"]
        assert out["upper"] == pytest.approx(ref["upper"], abs=1e-10)
    else:
        assert out["exact"]
        assert out["upper"] == pytest.approx(
            best_response(g, a, x, p, 0.03).value, abs=1e-10
        )


@pytest.mark.parametrize("name", ["cartpole", "flight-landing"])
def test_native_mixed_path_response(name):
    from experiments.lq_private import setup
    from oslqg_bench.lq.path_tree import response_bounds

    g, x, p = setup(name)
    paths = torch.randint(2, (12, g.cfg.K), generator=torch.Generator().manual_seed(24))
    m = g.A.new_full((12, 2), 1 / 24)
    result = response_bounds(g, x, evaluate(g, x, p, paths, m))
    assert result["feasible"] <= result["upper"] + 1e-9
