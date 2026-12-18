"""Regression checks for type counts that differ from the number of labels."""

import numpy as np
import pytest
import torch

from experiments.tree_width import WidthGame, closed_form, tree
from oslqg_bench.lq.outer_opt.amortized_alpha import primal_objective_from_alpha
from oslqg_bench.lq.outer_opt.amortized_alpha_adjoint import (
    primal_objective_from_alpha_adjoint,
)
from oslqg_bench.lq.primal_response import (
    _encoding_shifts,
    fixed_tree,
    response_interval,
)
from oslqg_bench.lq.tree.indexing import FullIaryTreeIndexer
from oslqg_bench.lq.tree.rollout import rollout_trajectory


@pytest.mark.parametrize(
    "rows,expected",
    [
        ([[1.0], [1.0]], 2 / 27),
        ([[1, 0], [0, 1]], 2 / 33),
        ([[0.5, 0.5, 0], [0, 0.5, 0.5]], 0),
        ([[0.5, 0.5, 0, 0], [0, 0.5, 0.5, 0]], 0),
    ],
)
def test_example(rows, expected):
    game = WidthGame()
    idx, alpha = tree(game, rows)
    bel, _, sol = fixed_tree(game, alpha, game.default_prior())
    assert bel.I == 2 and bel.indexer.I == len(rows[0])
    x = game.default_initial_state()
    assert sol.value_at_root(x).item() == pytest.approx(expected, abs=3e-15)
    bracket = response_interval(game, alpha, x, game.default_prior())
    assert bracket["upper"] >= bracket["feasible"] - 1e-13
    assert bracket["upper"] - expected < 4e-5
    if idx.I == 3:
        torch.testing.assert_close(
            bel.lambda_node[2][:3], x.new_tensor([0.25, 0.5, 0.25])
        )
        torch.testing.assert_close(
            bel.beliefs[2][:3], x.new_tensor([[1, 0], [0.5, 0.5], [0, 1]])
        )
        # A deviation by P2 changes the physical state but not the label weights.
        for t in [[-0.4, 0.7], [0, 0], [2.0, 0.1]]:
            y = x.clone()
            y[2:4] = x.new_tensor(t)
            obtained = (
                0.5 * y @ sol.P_nodes[1][0] @ y
                + sol.r_nodes[1][0] @ y
                + sol.c_nodes[1][0]
            )
            direct = sum(
                w * closed_form(m, t)
                for m, w in zip((-1, 0, 1), (0.25, 0.5, 0.25), strict=True)
            )
            assert obtained.item() == pytest.approx(direct, abs=1e-13)


def test_wider_rollout_updates_public_history():
    game = WidthGame()
    idx, a = tree(game, [[0.8, 0.1, 0.1], [0.1, 0.1, 0.8]])
    # Force the root to reach node 2, whose descendants begin at 6, not 4.
    a[0, 0] = a[0, 0].flip(-1)
    bel, _, sol = fixed_tree(game, a, game.default_prior())
    for player, signal in enumerate((0, 2)):
        rec = rollout_trajectory(
            game, idx, bel, sol, a, game.default_initial_state(), player
        )
        assert rec.proto_indices.tolist() == [2, signal]
        torch.testing.assert_close(rec.belief_traj[-1], bel.beliefs[-1][6 + signal])


@pytest.mark.parametrize("width", [2, 3, 4])
def test_wide_adjoint_and_analytic_root_cost(width):
    game = WidthGame()
    idx = FullIaryTreeIndexer(width, 2)
    rng = torch.Generator().manual_seed(604)
    z = torch.randn(
        (2, idx.max_nodes_per_depth, 2, width),
        dtype=game.dtype,
        generator=rng,
        requires_grad=True,
    )

    def f(z):
        return primal_objective_from_alpha(game, z.softmax(-1), idx)

    value = f(z)
    adj = primal_objective_from_alpha_adjoint(game, z.softmax(-1), idx)
    grad = torch.autograd.grad(value, z)[0]
    torch.testing.assert_close(value, adj)
    torch.testing.assert_close(
        grad, torch.autograd.grad(adj, z)[0], atol=2e-12, rtol=2e-12
    )
    direction = torch.randn(z.shape, dtype=game.dtype, generator=rng)
    eps = 1e-5
    torch.testing.assert_close(
        (grad * direction).sum(),
        (f(z + eps * direction) - f(z - eps * direction)) / (2 * eps),
        atol=1e-9,
        rtol=0,
    )
    a = z.detach().softmax(-1).numpy()
    joint = 0.5 * a[0, 0].T[:, :, None] * a[1, :width]
    mass = joint.sum(axis=1)
    means = (joint[:, 1] - joint[:, 0]) / mass
    r = means**2 / (1 - means**2 / 4)
    zbar = (mass * r).sum(axis=1) / mass.sum(axis=1)
    h = (mass * means).sum(axis=1) / mass.sum(axis=1)
    exact = np.sum(mass * r * (1 - means**2) / 3) + mass.sum(axis=1) @ (
        h**2 / 2 + (zbar - 2 / 3) ** 2 / (6 + zbar)
    )
    assert value.item() == pytest.approx(exact, abs=1e-13)


def test_multiway_encoding():
    delta = 1e-3
    raw = torch.zeros((2, 4, 2), dtype=torch.float64)
    raw[1, 1, 0] = 3 * delta
    shift = _encoding_shifts(raw, delta)
    assert torch.all(shift.norm(dim=2) <= 3 * delta * torch.arange(4, dtype=raw.dtype))
    encoded = raw + shift
    assert all(torch.pdist(row).min() > delta for row in encoded)
