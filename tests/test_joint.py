import json

import numpy as np
import pytest

from experiments.fit_security import problem, replay
from experiments.joint import COMMON, ROOT
from oslqg_bench.lq.lower_dual_affine import DualHeads


@pytest.mark.parametrize("name", ["cartpole", "landing", "flight-landing"])
def test_head_gradient_and_off_path(name):
    g, x, p = problem(name)
    solver = DualHeads(g, x, p)
    rng = np.random.default_rng(472)
    d = rng.normal(size=solver.shape)
    d /= np.linalg.norm(d)
    h = 0.001 * d
    z, grad = solver.evaluate(h)
    eps = 1e-6
    diff = (
        p
        @ (solver.evaluate(h - eps * d)[0] - solver.evaluate(h + eps * d)[0])
        / (2 * eps)
    )
    np.testing.assert_allclose(diff, (grad * d).sum(), atol=2e-7, rtol=1e-6)
    policy = solver.history(h)
    dense, u = solver.seq.best_response(policy)
    np.testing.assert_allclose(dense, z, atol=1e-9, rtol=0)
    for i in range(2):
        np.testing.assert_allclose(
            replay(g, x, policy, u[i], i), z[i], atol=1e-9, rtol=0
        )
    for scale in (0.001, 0.1, 1.0):
        path = rng.normal(size=u[0].shape) * scale
        state = x.copy()
        remaining = z.copy()
        for k, F in enumerate(h):
            v = policy.action(path[:k])
            np.testing.assert_allclose(v, F @ np.r_[state, 1], atol=1e-10, rtol=1e-10)
            a = path[k]
            remaining -= (
                g.cfg.tau * (a @ np.asarray(g.R) @ a - v @ np.asarray(g.S) @ v) / 2
            )
            state = (
                np.asarray(g.A) @ state + np.asarray(g.B1) @ a + np.asarray(g.B2) @ v
            )
        terminal = (
            state @ np.asarray(g.Q) @ state / 2
            + np.asarray(g.q) @ state
            + np.asarray(g.c)
        )
        assert (remaining - terminal).max() < 1.0e-8


@pytest.mark.parametrize("name", COMMON + ("cartpole", "landing", "flight-landing"))
def test_pairs(name):
    data = json.loads((ROOT / f"{name}.json").read_text())
    with np.load(ROOT / f"{name}-p1.npz") as a, np.load(ROOT / f"{name}-p2.npz") as b:
        np.testing.assert_array_equal(a["steps"], b["steps"])
        assert a["steps"][0] == 0
        for seed in range(5):
            rows = [r for r in data["rows"] if r["seed"] == seed]
            assert len(rows) == len(a[f"s{seed}"])
            np.testing.assert_array_equal([r["step"] for r in rows], a["steps"])
            for r in rows:
                assert r["B_lower"] == r["B"]
                np.testing.assert_allclose(
                    [
                        r["p1_gain"] + r["p2_gain"],
                        r["nash_conv"],
                        2 * r["exploitability"],
                    ],
                    r["B"] - r["L"],
                    atol=1.0e-14,
                    rtol=0,
                )
