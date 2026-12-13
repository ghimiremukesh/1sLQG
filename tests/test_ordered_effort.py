from dataclasses import replace

import mpmath as mp
import numpy as np
import pytest
import torch

from experiments.cartpole_full import game, held_task
from experiments.lq_private import setup
from oslqg_bench.lq.ordered_effort import OrderedEffort
from oslqg_bench.lq.path_tree import evaluate
from oslqg_bench.lq.primal_response import fixed_tree
from oslqg_bench.tasks import make_task


def physical(task, s, x, p, L, c):
    # Parameterize by the original physical u sequence. Form the terminal
    # state and all realized stage costs, independently of the value formula.
    K = task.steps
    if K == 5:
        # Composing ten native steps into one gives ill-conditioned
        # terminal matrices in the open-loop physical coordinates.
        with mp.workdps(45):

            def matrix(a):
                return mp.matrix(a.tolist())

            X = mp.zeros(len(x), K + 1)
            X[:, K] = matrix(x)
            A, V = mp.zeros(K, K + 1), mp.zeros(K, K + 1)
            U = mp.eye(K + 1)[:K, :]
            for t, (C, D, h) in enumerate(s.scale):
                G = matrix(s.feedback[t]) * X
                A[t, :] = float(C) * (U[t, :] - G[0, :])
                V[t, :] = (
                    G[1, :]
                    + float(h) * (U[t, :] - G[0, :])
                    + matrix(L[t]).T * A / float(D)
                )
                V[t, K] += float(c[t] / D)
                X = (
                    matrix(task.A) * X
                    + matrix(task.B1) * U[t, :]
                    + matrix(task.B2) * V[t, :]
                )
            out = 0
            for i in range(2):
                H = X.T * matrix(task.Q[i]) * X + float(task.dt) * (
                    float(task.R[i, 0, 0]) * U.T * U - float(task.S[i, 0, 0]) * V.T * V
                )
                v = mp.cholesky_solve(H[:K, :K], H[:K, K])
                out += float(p[i]) * (H[K, K] - (H[K, :K] * v)[0]) / 2
            return float(out)
    X = np.zeros((len(x), K + 1))
    X[:, -1] = x
    A = np.zeros((K, K + 1))
    U = np.eye(K, K + 1)
    V = np.zeros_like(U)
    assert not np.triu(L, 1).any()
    for t, (C, D, h) in enumerate(s.scale):
        u0, v0 = s.feedback[t] @ X
        A[t] = C * (U[t] - u0)
        V[t] = v0 + h * (U[t] - u0) + (L[t] @ A) / D
        V[t, -1] += c[t] / D
        X = task.A @ X + task.B1 @ U[t : t + 1] + task.B2 @ V[t : t + 1]
    out = 0
    for i in range(2):
        H = X.T @ task.Q[i] @ X + task.dt * (
            task.R[i, 0, 0] * U.T @ U - task.S[i, 0, 0] * V.T @ V
        )
        np.linalg.cholesky(H[:-1, :-1])
        out += (
            p[i]
            * (H[-1, -1] - H[-1, :-1] @ np.linalg.solve(H[:-1, :-1], H[:-1, -1]))
            / 2
        )
    return out


@pytest.mark.parametrize("K", [5, 50])
def test_ordered_value_and_logit_gradient(K):
    g, x, _ = setup("cartpole")
    task = make_task("cartpole")
    if K == 5:
        g = game(K)
        task = held_task(task, K)
    solver = OrderedEffort(task)
    rng = np.random.default_rng(411)
    p = x.new_tensor([0.74, 0.26])
    z = x.new_tensor(rng.normal(-2, 0.6, K), requires_grad=True)
    w = torch.cat([p.new_ones(1), (-z).sigmoid().cumprod(0)])
    w = torch.cat([z.sigmoid() * w[:-1], w[-1:]])
    m = torch.stack([p[0] * w, torch.eye(K + 1, dtype=p.dtype)[-1] * p[1]], 1)
    paths = (torch.arange(K) >= torch.arange(K + 1)[:, None]).long()
    tree = evaluate(g, x, p, paths, m)
    tree.value.backward()
    e = solver.evaluate(x[None], p[None], z.detach()[None])
    np.testing.assert_allclose(e.value[0], tree.value.item(), atol=1e-13, rtol=0)
    np.testing.assert_allclose(e.gradient[0], z.grad.numpy(), atol=1e-14, rtol=1e-7)
    if K == 5:
        alpha = p.new_full((K, 2**K, 2, 2), 0.5)
        alpha[:, 0, 1] = p.new_tensor([1, 0])
        alpha[:, 0, 0] = torch.stack([(-z).sigmoid(), z.sigmoid()], 1)
        *_, sol = fixed_tree(g, alpha, p)
        value = sol.value_at_root(x)
        np.testing.assert_allclose(value.item(), e.value[0], atol=1e-13, rtol=0)
        np.testing.assert_allclose(
            torch.autograd.grad(value, z)[0], e.gradient[0], atol=1e-13
        )


@pytest.mark.parametrize("K", [5, 50])
def test_security_against_physical_sequences(K):
    task = held_task(make_task("cartpole"), K)
    s = OrderedEffort(task)
    rng = np.random.default_rng(118)
    X = rng.uniform(-0.05, 0.05, (12, 4))
    p = rng.dirichlet([2, 2], len(X))
    z = rng.normal(-1, 3, (len(X), K))
    z[0] = np.inf
    z[1] = -np.inf
    e = s.evaluate(X, p, z)
    for i, x in enumerate(X):
        lower, _, _ = s.witness(x, p[i], e, i)
        assert lower <= e.value[i] + 1e-12
        lower, L, c = s.witness(x, p[i], e, i, shrink=0.05)
        assert physical(task, s, x, p[i], L, c) == pytest.approx(
            lower, abs=1e-10, rel=0
        )
        if K == 5:
            # Both types free to mix at every public history.
            g = game(K)
            for _ in range(3):
                alpha = g.A.new_tensor(rng.dirichlet([0.1, 0.1], (K, 2**K, 2)))
                *_, sol = fixed_tree(g, alpha, g.A.new_tensor(p[i]))
                assert sol.value_at_root(g.A.new_tensor(x)) >= lower - 1e-12


def test_immediate_matches_lower_and_can_fail():
    task = make_task("cartpole")
    s = OrderedEffort(task)
    X = np.random.default_rng(8).uniform(-0.05, 0.05, (42, 4))
    p = np.full((len(X), 2), 0.5)
    z = np.full((len(X), task.steps), np.inf)
    e = s.evaluate(X, p, z)
    minima = e.prefix.argmin(1)
    assert 0 < np.count_nonzero(minima) < len(X)
    for i, x in enumerate(X):
        lower, _, _ = s.witness(x, p[i], e, i)
        if not minima[i]:
            assert lower == pytest.approx(e.value[i], abs=1e-13, rel=0)
        else:
            z[i, 0] = np.log(999)
            z[i, 1 : minima[i]] = -np.inf
    assert (s.evaluate(X, p, z).value[minima > 0] < e.value[minima > 0]).all()
    with pytest.raises(ValueError):
        OrderedEffort(replace(task, R=task.R[::-1]))


@pytest.mark.parametrize("delta", [1e-3, 1e-6])
def test_encoded_response_on_native_grid(delta):
    from oslqg_bench.lq.ordered_effort import simultaneous_response
    from oslqg_bench.lq.path_tree import response_bounds

    g, x, p = setup("cartpole")
    s = OrderedEffort(make_task("cartpole"))
    K = s.K
    paths = (torch.arange(K) >= torch.arange(K + 1)[:, None]).long()
    for logits in [np.zeros((1, K)), np.full((1, K), -3.0), np.full((1, K), np.inf)]:
        e = s.evaluate(x[None], p[None], logits)
        m = p.new_zeros((K + 1, 2))
        m[:, 0] = p[0] * torch.tensor(e.weights[0])
        m[-1, 1] = p[1]
        take = m.sum(1) > 0
        tree = evaluate(g, x, p, paths[take], m[take])
        br = response_bounds(g, x, tree, delta)
        lo, hi = simultaneous_response(s, x.numpy(), p.numpy(), e, delta=delta)
        assert br["feasible"] <= hi + 1e-12
        assert lo <= br["upper"] + 1e-12
        assert hi - lo < 1e-11
        if br["exact"]:
            assert abs(hi - br["feasible"]) < 1e-12


def test_encoded_response_against_exhaustive_quadratics():
    # On a short *native* prefix, obtain each possible response quadratic
    # independently by physical rollouts and interpolation of its coefficients.
    import itertools

    from oslqg_bench.lq.ordered_effort import simultaneous_response

    K = 3
    task = replace(make_task("cartpole"), steps=K)
    s = OrderedEffort(task)
    p = np.array([0.7, 0.3])
    x = np.array([0.01, 0.03, -0.04, 0.05])
    e = s.evaluate(x[None], p[None], np.array([[-1.0, 0.0, 1.0]]))
    for delta in (1e-6, 1e-3, 0.1):
        lo, hi = simultaneous_response(s, x, p, e, delta=delta)
        best = -np.inf
        any_pattern = -np.inf
        for flags in itertools.product((0, 1), repeat=K):

            def payoff(V, flags=flags, delta=delta):
                total = 0.0
                valid = True
                for i in (0, 1):
                    for j in range(K + 1) if i == 0 else (K,):
                        y = x.copy()
                        cost = 0.0
                        for t in range(K):
                            u0, v0 = s.feedback[t] @ y
                            u = e.gains[0, t, 0] @ y
                            if t == j:
                                valid &= (abs(u0 - u) <= delta) == flags[t]
                                u = u0 + 3 * delta * flags[t]
                            elif t > j:
                                u = u0
                            v = V[t] if t <= j else v0
                            y = task.A @ y + task.B1[:, 0] * u + task.B2[:, 0] * v
                            cost += task.dt * (
                                task.R[i, 0, 0] * u * u - task.S[i, 0, 0] * v * v
                            )
                        total += (
                            p[i]
                            * (e.weights[0, j] if i == 0 else 1.0)
                            * (cost + y @ task.Q[i] @ y)
                            / 2
                        )
                return total, valid

            c = payoff(np.zeros(K))[0]
            eye = np.eye(K)
            f = np.array([payoff(v)[0] for v in eye])
            g = (f - np.array([payoff(-v)[0] for v in eye])) / 2
            H = (
                np.array([[payoff(a + b)[0] for a in eye] for b in eye])
                - f[:, None]
                - f[None, :]
                + c
            )
            np.linalg.cholesky(-H)
            value, valid = payoff(np.linalg.solve(-H, g))
            any_pattern = max(any_pattern, value)
            if valid:
                best = max(best, value)
        assert lo <= any_pattern + 1e-12
        assert hi == pytest.approx(best, abs=1e-12, rel=0)
        assert hi - lo < 1e-12
