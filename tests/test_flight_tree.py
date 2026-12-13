from dataclasses import replace

import numpy as np
import pytest
import torch

from experiments.cartpole_full import held_task
from experiments.landing_full import game
from experiments.lq_private import setup
from oslqg_bench.lq.flight_tree import FlightTree, initialization
from oslqg_bench.lq.primal_response import best_response, fixed_tree
from oslqg_bench.tasks import make_task


def expand(s, z):
    a = z.new_zeros(s.K, 2**s.K, 2, 2)
    for t, v in enumerate(z.split(s.widths)):
        a[t, s.levels[t]] = v
    return a


@pytest.mark.parametrize("K,branching", [(5, 0), (5, 1), (10, 0.18)])
def test_dense_adam_trajectory(K, branching):
    task = held_task(make_task("flight-landing"), K)
    s = FlightTree(task, initialization(K, 51, branching))
    g = game(K)
    rng = np.random.default_rng(32)
    x = g.A.new_tensor(rng.normal(scale=0.34, size=g.dx))
    p = x.new_tensor([0.37, 0.63])
    z = x.new_tensor(rng.normal(size=(s.count, 2, 2)), requires_grad=True)
    d = expand(s, z.detach()).requires_grad_()
    opt = torch.optim.Adam([z, d], lr=0.03)
    for _ in range(4):
        opt.zero_grad()
        alpha = d.softmax(-1)
        dense = fixed_tree(g, alpha, p)[2].value_at_root(x)
        loss = s.evaluate(x[None], p[None], z[None])[0]
        dense.backward()
        loss.backward()
        torch.testing.assert_close(loss, dense, atol=2e-12, rtol=0)
        torch.testing.assert_close(expand(s, z.grad), d.grad, atol=3e-13, rtol=0)
        score = s.evaluate(x[None], p[None], z.detach()[None], 0.001)
        br = best_response(g, alpha.detach(), x, p, 0.001)
        assert br.value == pytest.approx(score.simultaneous.item(), abs=1e-11, rel=0)
        opt.step()
        torch.testing.assert_close(d, expand(s, z), atol=1e-8, rtol=0)


def test_uniform_flight_tree_and_action_encoding():
    task = make_task("flight-landing")
    _, x, p = setup(task.name)
    for branching in (0.0, 0.13):
        s = FlightTree(task, initialization(task.steps, 331, branching))
        z = x.new_zeros(1, s.count, 2, 2, requires_grad=True)
        br = s.evaluate(x[None], p[None], z, 0.001)
        assert br.innovation.abs().max() < 1e-25
        assert br.encoding.item() > 0
        assert br.primal.item() + br.encoding.item() == pytest.approx(
            br.simultaneous.item(), abs=1e-13, rel=0
        )
        assert torch.autograd.grad(br.primal, z)[0].abs().max() < 1e-13
        # Independent optimization of all sixty controls under the mean type.
        from experiments.fit_security import SequenceGame, problem

        g, x0, _ = problem(task.name)
        H = SequenceGame.condense(g, x0).matrix.mean(0)
        v = H[-1, -1] - H[-1, :-1] @ np.linalg.solve(H[:-1, :-1], H[:-1, -1])
        assert br.primal.item() == pytest.approx(v / 2, abs=1e-12, rel=0)


def test_directional_derivative_all_decisions_and_batch():
    task = make_task("flight-landing")
    K = task.steps
    s = FlightTree(task, initialization(K, 7, 0.09))
    rng = np.random.default_rng(332)
    x = torch.tensor(rng.normal(size=(3, 12)))
    p = torch.tensor(rng.dirichlet([2, 2], 3))
    z = x.new_tensor(rng.normal(scale=0.3, size=(3, s.count, 2, 2)))
    z[:, :, :, 0] += 3
    z.requires_grad_()
    loss = s.evaluate(x, p, z)
    grad = torch.autograd.grad(loss.sum(), z)[0]
    assert all(level.abs().max() > 1e-14 for level in grad.split(s.widths, 1))
    d = x.new_tensor(rng.normal(size=z.shape))
    h = 1e-5
    approx = (s.evaluate(x, p, z + h * d) - s.evaluate(x, p, z - h * d)) / (2 * h)
    torch.testing.assert_close(approx, (grad * d).sum((1, 2, 3)), atol=2e-9, rtol=1e-6)
    for j in range(len(x)):
        torch.testing.assert_close(
            s.evaluate(x[j : j + 1], p[j : j + 1], z[j : j + 1]), loss[j : j + 1]
        )
    with pytest.raises(ValueError):
        FlightTree(task, s.levels[:-1])
    with pytest.raises(ValueError):
        FlightTree(replace(task, name="flight-bullet"), s.levels)


def test_flight_observation_certificates():
    from experiments.flight_bound import verify
    from experiments.flight_timing import ROOT, check, guarantee, primal_floor

    moments = np.load(ROOT / "flight-timing.npy")
    assert check()[2] > 0.01124
    assert -0.302601 < float(primal_floor()) < verify()
    for advance in (0, 1):
        bad = moments.copy()
        bad[advance, 0, 0, 2 * (1 - advance)] = 1
        with pytest.raises(ValueError, match="timing"):
            guarantee(bad)


def test_tracking_coefficients_against_physical_replay():
    from experiments.fit_security import problem
    from experiments.flight_timing import SCALE, tracking, vertical

    g, x, p = problem("flight-landing")
    rng = np.random.default_rng(2)
    V = rng.integers(-SCALE, SCALE, size=(30, 2, 61))
    U = np.eye(61, dtype=np.int64)[:60].reshape(30, 2, 61) * SCALE
    a = np.r_[rng.normal(scale=0.02, size=60), 1.0]
    u, v = (U @ a) / SCALE, (V @ a) / SCALE
    assert p[0] == 0.5
    from experiments.fit_security import SequenceGame

    H = SequenceGame.condense(g, x).matrix[0]
    I = np.arange(2, 180, 3)
    c = H[I, -1]
    z_value = (
        x[2] ** 2
        - x[8] ** 2
        - 1.7 * (x[2] - x[8])
        - c @ np.linalg.solve(H[np.ix_(I, I)], c) / 2
    )
    assert float(vertical()) == pytest.approx(z_value, abs=1e-12, rel=0)
    for i in range(2):
        y = x.copy()
        for b, c in zip(u, v, strict=True):
            y = g.A @ y + g.B1 @ np.r_[b, 0] + g.B2 @ np.r_[c, 0]
        y[[2, 8]] = 0
        J = (
            g.cfg.tau
            * (g.R[i, 0, 0] * (u * u).sum() - g.S[i, 0, 0] * (v * v).sum())
            / 2
            + y @ g.Q[i] @ y / 2
            + g.q[i] @ y
        )
        A, den = tracking(i, 0, U)
        B, _ = tracking(i, 1, V)
        assert J == pytest.approx(
            a @ np.asarray((A - B) / den, float) @ a, abs=1e-11, rel=0
        )
