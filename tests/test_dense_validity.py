"""Regression cases for admissible feedback and rare public signals."""

import pytest
import torch

from oslqg_bench.lq.tree.belief_tree import build_belief_tree
from oslqg_bench.lq.tree.indexing import FullIaryTreeIndexer
from oslqg_bench.lq.tree.riccati_tree import _local_lq_saddle, _local_lq_saddle_batched
from oslqg_bench.lq.tree.riccati_tree_adjoint import _local_lq_saddle_batched_with_cache


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
@pytest.mark.parametrize("mass", [1e-9, 0.0])
def test_rare_signal(dtype, mass):
    prior = torch.tensor([0.5, 0.5], dtype=dtype)
    a = torch.tensor([[2 * mass, 1 - 2 * mass], [0., 1.]], dtype=dtype, requires_grad=True)
    tree = build_belief_tree(a.expand(1, 2, 2, 2), prior, FullIaryTreeIndexer(2, 1))
    post = tree.beliefs[1]
    torch.testing.assert_close(post[0], prior.new_tensor([1., 0.]) if mass else prior)
    torch.testing.assert_close(tree.lambda_edge[0][0] @ post, prior)
    post[:, 0].sum().backward()
    assert a.grad.isfinite().all()


@pytest.mark.parametrize("solve", [
    _local_lq_saddle, _local_lq_saddle_batched, _local_lq_saddle_batched_with_cache
])
@pytest.mark.parametrize("player", ["P1", "P2"])
def test_stationary_point_is_not_always_a_saddle(solve, player):
    one = torch.ones(1, 1, dtype=torch.float64)
    b1, b2, p = (one, 0 * one, -2 * one) if player == "P1" else (0 * one, one, 2 * one)
    edge = [one, one, p, one[0] * 0, one[0, 0] * 0]
    if solve is not _local_lq_saddle:
        edge = [t[None] for t in edge]
    with pytest.raises(torch.linalg.LinAlgError, match=player):
        solve(one, b1, b2, 1., *edge)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_subnormal_signal_rejected_before_backward(dtype):
    p = torch.tensor([0.5, 0.5], dtype=dtype)
    a = p.new_tensor([[torch.finfo(dtype).tiny, 1.], [0., 1.]])
    with pytest.raises(ArithmeticError, match="underflow"):
        build_belief_tree(a.expand(1, 2, 2, 2), p, FullIaryTreeIndexer(2, 1))


def test_positive_signal_rounding_to_zero():
    tiny = torch.finfo(torch.float32).tiny
    p = torch.tensor([tiny, 1.], dtype=torch.float32)
    a = p.new_tensor([[tiny, 1.], [0., 1.]])
    with pytest.raises(ArithmeticError, match="underflow"):
        build_belief_tree(a.expand(1, 2, 2, 2), p, FullIaryTreeIndexer(2, 1))


def test_mixed_curvature_overflow():
    p = torch.tensor([[0., 1e38], [1e38, 0.]], dtype=torch.float32)
    b = torch.eye(2, dtype=p.dtype) * 2
    r = p.new_ones(1, 1)
    with pytest.raises(ArithmeticError, match="mixed"):
        _local_lq_saddle(p * 0, b[:, :1], b[:, 1:], 1., r, r, p, p[0] * 0, p[0, 0])
