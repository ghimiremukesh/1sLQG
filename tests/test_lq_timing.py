import pytest
import torch

from experiments.lq_audit import DT, FullIaryTreeIndexer, hexner, primal, reference
from experiments.timing import (
    all_branches,
    bound,
    commands,
    corrections,
    simultaneous,
    terms,
)
from oslqg_bench.lq.outer_opt.amortized_alpha_adjoint import (
    primal_objective_from_alpha_adjoint as adjoint,
)
from oslqg_bench.tasks import PlanningGame, make_task


def game_for(name, k):
    if name == "hexner":
        return hexner(k)
    g = PlanningGame(make_task(name), k, "cpu").double()
    g.dtype = DT
    return g


def expand(z, k):
    a = torch.stack([z, -z], dim=-1).mul(0.5).softmax(-1)
    return torch.stack(
        [
            torch.nn.functional.pad(level, (0, 0, 0, 0, 0, 2**k - len(level)))
            for level in a.split([2**i for i in range(k)])
        ]
    )


@pytest.mark.parametrize(
    "name",
    [
        "hexner",
        "navigation",
        "flight-bullet",
        "manipulation",
        "cartpole",
        "flight-landing",
    ],
)
def test_derivatives(name):
    k = 5
    game = game_for(name, k)
    idx = FullIaryTreeIndexer(2, k)
    x = torch.linspace(-0.31, 0.27, game.dx, dtype=DT)
    p = x.new_tensor([0.41, 0.59])
    gen = torch.Generator().manual_seed(71)
    z = torch.randn(2**k - 1, 2, dtype=DT, generator=gen, requires_grad=True)
    v = torch.randn(z.shape, dtype=DT, generator=gen)

    def value(logits):
        return primal(game, expand(logits, k), idx, x, p)

    def common(logits):
        return simultaneous(game, expand(logits, k), x, p)[0]

    def grad(y):
        return torch.autograd.grad(y, z)[0]

    a = value(z)
    b = adjoint(game, expand(z, k), idx, x, p)
    torch.testing.assert_close(a, b, rtol=0, atol=1e-11)
    ga = grad(a)
    torch.testing.assert_close(ga, grad(b), rtol=0, atol=1e-10)
    s = common(z)
    gs = grad(s)
    for fn, g in ((value, ga), (common, gs)):
        h = 1e-5
        fd = (fn(z.detach() + h * v) - fn(z.detach() - h * v)) / (2 * h)
        torch.testing.assert_close((g * v).sum(), fd, atol=1e-8, rtol=1e-7)
    if name in ("cartpole", "flight-landing"):
        with pytest.raises(ValueError, match="type-independent"):
            terms(game)
        return
    (P, r, c, _, _, d), reveal = terms(game)
    base = 0.5 * x @ P[-1] @ x + p @ (r[-1] @ x + c[-1])
    for ref, g, cost in ((a, ga, d * 0), (s, gs, reveal)):
        joint = all_branches(z, p, d, cost) + base
        torch.testing.assert_close(joint, ref, rtol=0, atol=1e-11)
        torch.testing.assert_close(grad(joint), g, rtol=0, atol=1e-10)


@pytest.mark.parametrize(
    "name", ["hexner", "navigation", "flight-bullet", "manipulation"]
)
def test_simultaneous_feedback_and_gradient(name):
    k = 6
    game = game_for(name, k)
    x = torch.linspace(-0.31, 0.27, game.dx, dtype=DT)
    p = x.new_tensor([0.41, 0.59])
    t = torch.linspace(0.16, 0.84, k, dtype=DT, requires_grad=True)
    alpha = x.new_zeros((k, 2**k, 2, 2))
    b = p[None]
    for j, s in enumerate(t.sqrt().flip(0)):
        post = (1 - s) * b[:, None, :] + s * torch.eye(2, dtype=DT)
        alpha[j, : len(b)] = post
        b = post.reshape(-1, 2)
    ref, act = simultaneous(game, alpha, x, p)
    data, reveal = terms(game)
    P, r, c, _, _, d = data
    learned = (
        0.5 * x @ P[-1] @ x
        + p @ (r[-1] @ x + c[-1])
        + p.prod() * corrections(t, d, reveal)[-1]
    )
    u, v, _ = commands(game, data, x, p, 0, t[-1].sqrt())
    torch.testing.assert_close(torch.cat([u.flatten(), v]), act, rtol=0, atol=1e-10)
    torch.testing.assert_close(learned, ref, rtol=0, atol=1e-10)
    torch.testing.assert_close(
        torch.autograd.grad(learned, t)[0],
        torch.autograd.grad(ref, t)[0],
        rtol=0,
        atol=1e-10,
    )


@pytest.mark.parametrize("k", [10, 12, 14, 16, 18, 25, 50, 100])
def test_analytical_value(k):
    game = hexner(k)
    x, p = game.default_initial_state(), game.default_prior()
    (P, r, c, _, _, d), reveal = terms(game)
    base = 0.5 * x @ P[-1] @ x + p @ (r[-1] @ x + c[-1])
    for b, w in zip((d * 0, reveal), reference(k)[1:], strict=True):
        torch.testing.assert_close(base + bound(d, b) / 4, w.min(), atol=1e-12, rtol=0)


@pytest.mark.parametrize("name", ["cartpole", "flight-landing"])
def test_private_tree_recombination(name):
    from experiments.lq_private import INITIAL, informed, lower, objective

    k = 6
    g = game_for(name, k)
    x = g.A.new_tensor(INITIAL[name])
    p = x.new_tensor([0.33, 0.67])
    h = torch.linspace(0.17, 0.72, k, dtype=DT, requires_grad=True)
    types = torch.arange(k) % 2
    alpha = x.new_full((k, 2**k, 2, 2), 0.5)
    for j in range(k):
        alpha[j, 0] = x.new_tensor([[1.0, 0.0], [1.0, 0.0]])
        alpha[j, 0, types[j]] = torch.stack([1 - h[j], h[j]])
    dense = primal(g, alpha, FullIaryTreeIndexer(2, k), x, p)
    reduced = objective(g, x, p, informed(g), h[:, None], types[:, None])[0]
    torch.testing.assert_close(dense, reduced, rtol=0, atol=1e-10)
    torch.testing.assert_close(
        torch.autograd.grad(dense, h)[0],
        torch.autograd.grad(reduced, h)[0],
        rtol=0,
        atol=1e-10,
    )
    assert lower(g, x, p) <= reduced.item() + 1e-10


def test_cartpole_lower():
    from experiments.cartpole_audit import open_loop_bounds
    from experiments.lq_private import INITIAL, lower

    k = 4
    g = game_for("cartpole", k)
    x = g.A.new_tensor(INITIAL["cartpole"])
    p = g.default_prior()
    ref, _ = open_loop_bounds(make_task("cartpole"), k, x.numpy(), p.numpy())
    assert lower(g, x, p).item() == pytest.approx(ref, abs=1e-9)


def test_projected_feedback():
    from experiments.lq_projection import run

    for row in run():
        assert abs(row["gap"]) < 1e-12
        assert row["updates"] <= row["k"]
        if row["name"] == "hexner":
            assert row["value_error"] < 1e-12
            if row["timing"] == "simultaneous":
                assert row["command_error"] < 1e-10


def test_projected_random_initialization():
    from experiments.timing import projected_splits

    gen = torch.Generator().manual_seed(123)
    for _ in range(10):
        d, b = torch.randn(2, 15, generator=gen, dtype=DT)
        init = torch.rand(15, generator=gen, dtype=DT)
        t, _ = projected_splits(init, d, b)
        torch.testing.assert_close(
            corrections(t, d, b)[-1], bound(d, b), rtol=0, atol=1e-12
        )
