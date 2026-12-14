"""Reproduce a profitable unilateral change in each rejected native trial."""

from contextlib import closing

import numpy as np

from oslqg_bench.engines import make_engine
from oslqg_bench.rollout import scenario
from oslqg_bench.tasks import make_task

from .lift_native import History


def check():
    with np.load("results/diagnostics/lift-rejected.npz") as z:
        idx, a, m, g, D, y, delta = (
            z[k] for k in ("idx", "a", "m", "g", "D", "y", "delta")
        )
    residual = a - np.clip(a - g / D.reshape(g.shape), -1, 1)
    edge, j = np.unravel_index(abs(residual).argmax(), a.shape)
    ((leaf, k),) = np.argwhere(idx == edge)
    assert (leaf, k, j) == (3, 5, 1)
    np.testing.assert_allclose(m.sum(), 1.0)
    task = make_task("manipulation")
    with closing(make_engine(task)) as env:
        env.reset(scenario(940001)[0], 0)
        history = History(env)
        root = history.save()

        def play(path):
            history.restore(root)
            value = np.zeros(2)
            assert len(path) == task.steps and abs(path).max() <= 1
            for l, cmd in enumerate(path):
                u, v = cmd[:4], cmd[4:]
                state, done, _ = env.advance(u, v)
                if done:
                    raise ValueError("Unexpected termination")
                value += [
                    task.cost(state, u, v, r, l == task.steps - 1) for r in range(2)
                ]
            return value @ m[leaf], state

        for scale, direction in ((0.0, 1.0), (0.125, -1.0)):
            path = (a + scale * delta)[idx[leaf]]
            cost, last = play(path)
            if scale == 0:
                np.testing.assert_allclose(last, y[leaf], atol=1e-12, rtol=0)
            for eps in (1e-7, 2e-8):
                step = np.zeros_like(path)
                step[k, j] = eps
                f = (play(path + step)[0] - cost) / eps
                b = (cost - play(path - step)[0]) / eps
                if max(direction * f, direction * b) >= 0:
                    raise ArithmeticError("Failed to reproduce feasible decrease")
                if scale == 0:
                    np.testing.assert_allclose([f, b], g[edge, j], rtol=0.001, atol=0)
                print(scale, eps, f, b)


if __name__ == "__main__":
    check()
