"""Uniform saddle comparison against independent dense-tree recursions."""

from types import SimpleNamespace

import numpy as np
import pytest
import sympy as sp
import torch

from experiments.saddle_certificate import GAMES, bracket, enclose, outward, summary
from oslqg_bench.lq.primal_response import fixed_tree


@pytest.mark.parametrize(
    "name,depth", list(zip(GAMES, [10, 10, 25, 50, 32, 30, 30], strict=True))
)
def test_entire_grid(name, depth):
    report = summary(name)
    assert report["moves"] == depth
    assert min(report["u_margin_lower"], report["v_margin_lower"]) >= 0.00149
    assert report["condition_upper"] <= 78


def test_outward_rounding_is_in_matrix_order():
    A = sp.Matrix(
        [
            [sp.Rational(-2, 7), sp.Rational(2, 9)],
            [sp.Rational(2, 9), sp.Rational(1, 5)],
        ]
    )
    for s in [-1, 1]:
        gap = s * (outward(A, s) - A)
        assert gap.is_positive_semidefinite
        assert max(abs(x) for x in gap) < sp.Rational(2, 10**15)
    with pytest.raises(ValueError, match="off-diagonals"):
        bracket([np.eye(2), np.ones((2, 2))])


@pytest.mark.parametrize(
    "name", ["cartpole", "flight-landing", "flight-bullet", "manipulation"]
)
def test_comparison_contains_mixed_continuations(name):
    # All benchmark models are time invariant. A short final subtree can be
    # materialized independently, including both strict edge Hessian blocks.
    from oslqg_bench.tasks import PlanningGame, make_task

    task = make_task(name)
    g = PlanningGame(task, 5, "cpu").double()
    g.dtype = torch.float64
    for key in ["A", "B1", "B2", "R", "S", "Q", "q", "c"]:
        getattr(g, key).copy_(torch.from_numpy(getattr(task, key)))
    steps = enclose(g)
    gen = torch.Generator().manual_seed(17)
    alpha = (4 * torch.randn(5, 32, 2, 2, generator=gen, dtype=torch.float64)).softmax(
        -1
    )
    _, costs, sol = fixed_tree(g, alpha, alpha.new_tensor([0.2, 0.8]))
    B = torch.cat([g.B1, g.B2], dim=1)
    for k, bound in enumerate(reversed(steps)):
        P = sol.P_nodes[k].numpy()
        for error in [
            P - np.array(bound.lower, dtype=float),
            np.array(bound.upper, dtype=float) - P,
        ]:
            assert np.linalg.eigvalsh(error).min() > -1e-10
        H = B.T @ sol.P_nodes[k + 1] @ B
        H[:, : g.du, : g.du] += g.cfg.tau * costs.R_bar[k].flatten(0, 1)
        H[:, g.du :, g.du :] -= g.cfg.tau * costs.S_bar[k].flatten(0, 1)
        assert (
            torch.linalg.eigvalsh(H[:, : g.du, : g.du]).min() >= float(bound.u) - 1e-12
        )
        assert (
            torch.linalg.eigvalsh(-H[:, g.du :, g.du :]).min() >= float(bound.v) - 1e-12
        )
        assert (
            torch.linalg.cond(H).max()
            <= float(bound.norm_bound / min(bound.u, bound.v)) + 1e-10
        )


def test_diagonal_failure_is_reported_before_elimination():
    game = SimpleNamespace(
        cfg=SimpleNamespace(tau=1.0, K=1),
        A=[[1]],
        B1=[[1]],
        B2=[[1]],
        Q=[[[2]]],
        R=[[[1]]],
        S=[[[1]]],
    )
    with pytest.raises(ArithmeticError, match="inconclusive"):
        enclose(game)


def test_uninformative_hexner_is_stationary_but_has_negative_curvature():
    from experiments.lq_audit import hexner
    from experiments.p1_homing import probabilities

    game = hexner(10)
    p, x = game.default_prior(), game.default_initial_state()
    z = torch.zeros(1023, 2, 2, dtype=game.dtype, requires_grad=True)
    direction = torch.zeros_like(z)
    direction[31:63] = x.new_tensor([[1, -1], [-1, 1]])

    def value(logits):
        return fixed_tree(game, probabilities(logits, 10), p)[2].value_at_root(x)

    zero = value(z)
    assert abs(zero.item()) < 1e-13
    grad = torch.autograd.grad(zero, z, create_graph=True)[0]
    assert grad.abs().max() < 1e-13
    hess_v = torch.autograd.grad((grad * direction).sum(), z)[0]
    assert (hess_v * direction).sum().item() == pytest.approx(
        -2 * 1980 / 5989, abs=1e-11
    )
    for t in [0.01, 0.5, 1.0, 8.0]:
        expected = -1980 / 5989 * float(np.tanh(t)) ** 2
        assert value(z + t * direction).item() == pytest.approx(expected, abs=1e-13)


@pytest.mark.parametrize("name", ["landing", "cartpole"])
def test_boundary_coupling_and_interior_path_derivative(name):
    from experiments.drone_landing import DroneLanding
    from experiments.lq_private import setup
    from oslqg_bench.lq.path_tree import evaluate, insertion_prices
    from oslqg_bench.tasks import PlanningGame, make_task

    if name == "cartpole":
        task = make_task(name)
        g = PlanningGame(task, 5, "cpu").double()
        g.dtype = torch.float64
        x = setup(name)[1]
    else:
        g = DroneLanding()
        x = g.default_initial_state()
    k = g.cfg.K
    p = x.new_tensor([0.32, 0.68])
    paths = torch.tensor(np.array(list(np.ndindex((2,) * k))))
    # A deterministic, type-dependent path for each type.
    m = x.new_zeros(len(paths), 2)
    m[0, 0], m[-1, 1] = p[0], p[1]
    C = 2.0
    eta = 2 / (np.exp(2 * C) + 1)
    alpha = torch.eye(2, dtype=g.dtype) * (1 - eta) + eta / 2
    logits = alpha.log()
    logits -= (logits.max() + logits.min()) / 2
    assert logits.abs().max() <= C + 1e-14
    smooth = logits.softmax(1).T[paths].prod(1) * p
    assert abs(float((smooth - m).abs().sum()) - 2 * (1 - (1 - eta / 2) ** k)) < 1e-13
    weights = (0.5 * (m + smooth)).requires_grad_()
    tree = evaluate(g, x, p, paths, weights)
    costs = insertion_prices(g, x, tree)[0]
    derivative = torch.autograd.grad(tree.value, weights)[0]
    torch.testing.assert_close(
        ((derivative - costs) * (smooth - m)).sum(), x.new_zeros(()), rtol=0, atol=1e-11
    )
