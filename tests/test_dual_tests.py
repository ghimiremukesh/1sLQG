from types import SimpleNamespace

import numpy as np
import pytest
import torch

from experiments.fit_security import problem
from oslqg_bench.lq.dual_columns import ColumnActor
from oslqg_bench.lq.dual_exchange import solve, terminal_oracle
from oslqg_bench.lq.dual_tests import reduce_stage, terminal


@pytest.mark.parametrize(
    "name",
    [
        "hexner",
        "landing",
        "navigation",
        "cartpole",
        "flight-bullet",
        "flight-landing",
        "manipulation",
    ],
)
def test_last(name):
    g, x, _ = problem(name)
    s = reduce_stage(g, terminal(g))
    x = torch.tensor(x, dtype=torch.double)
    y = torch.tensor([[-0.05, 0.1], [0.0, 0.0], [0.02, -0.1]], dtype=x.dtype)
    vals, v = s.pure(x, y)
    for i, z in enumerate(y):
        ref = solve(terminal_oracle(g, x.numpy()), z.numpy(), tol=1e-8, vertices=True)
        assert ref.lower - 2e-9 <= vals[i] <= ref.upper + 2e-9
        u = s.response @ torch.cat((x, x.new_ones(1), v[i]))
        A, B, D, R, S, Q, q, c = [
            torch.as_tensor(getattr(g, k), dtype=x.dtype)
            for k in ("A", "B1", "B2", "R", "S", "Q", "q", "c")
        ]
        z1 = x @ A.T + u @ B.T + v[i] @ D.T
        cost = (
            0.5 * g.cfg.tau * (torch.einsum("ij,ijk,ik->i", u, R, u) - v[i] @ S @ v[i])
            + 0.5 * torch.einsum("ij,ijk,ik->i", z1, Q, z1)
            + (z1 * q).sum(1)
            + c
        )
        torch.testing.assert_close((z - cost).max(), vals[i])


def example():
    return SimpleNamespace(
        cfg=SimpleNamespace(tau=0.1, K=3),
        A=np.eye(2),
        B1=0.2 * np.eye(2),
        B2=0.1 * np.eye(2),
        R=np.arange(1, 4)[:, None, None] * np.eye(2),
        S=np.broadcast_to(np.eye(2) * 3.0, (3, 2, 2)).copy(),
        Q=np.arange(1, 4)[:, None, None] * np.eye(2),
        q=np.array([[0, 1], [1, 0], [-1, -1]]),
        c=np.zeros(3),
    )


def test_multistage_tree():
    g = example()
    x = torch.zeros(2, dtype=torch.double)
    # Equalize minimized costs at v=0. The informed response moves the intercept.
    y = -torch.tensor([1.0, 0.5, 2.0 / 3], dtype=x.dtype) * (
        0.5 * 0.2**2 / (0.1 + 0.2**2)
    )
    stage = reduce_stage(g, terminal(g))
    v0 = stage.pure(x, y)[1]
    torch.testing.assert_close(v0, torch.zeros_like(v0))
    assert torch.autograd.gradcheck(
        lambda a, b: stage.pure(a, b)[0], (x.requires_grad_(), y.requires_grad_())
    )
    z = torch.tensor(
        [[1.0, 0.0, -1.0], [0.2, 0.3, 0.5], [-0.1, 0.6, 0.4]],
        dtype=x.dtype,
        requires_grad=True,
    )

    def tree(a):
        st = stage
        for _ in range(2):
            st = reduce_stage(g, st.combine(a.softmax(1)))
        return st.pure(x, y)[0]

    assert torch.autograd.gradcheck(tree, (z,))
    st = reduce_stage(g, stage.combine(z.softmax(1)))
    actor = ColumnActor(2, 3, 3).double()
    value, w, targets, cmd = actor(st, 1, x[None], y[None])
    torch.testing.assert_close((w[..., None] * targets).sum(1), y[None])
    assert cmd.shape == (1, 3, 2)
    value.sum().backward()
    assert all(torch.isfinite(p.grad).all() for p in actor.heads[1].parameters())


def test_nonconcave_announcement_rejected():
    g = example()
    g.S = -g.S
    with pytest.raises(torch.linalg.LinAlgError):
        reduce_stage(g, terminal(g))
