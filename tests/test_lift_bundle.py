import json
from pathlib import Path

import numpy as np

from experiments.lift_bundle import conditional, estimate
from experiments.lift_full_probe import load, rays
from oslqg_bench.lq.tree_ilqr import Tree


def test_gaussian_score_shared_history():
    # Weighted basis quadrature exactly integrates a linear response.
    t = Tree(np.array([[0, 1], [0, 2]]), np.array([[0.2, 0.1], [0.3, 0.4]]), 1)
    k = np.array([[1.0, 0.75], [0.75, 1.0]])
    noise = np.linalg.cholesky(k) @ (2 * np.eye(4).reshape(4, 2, 2))
    scale = np.array([0.5, -0.3])
    a = np.arange(6).reshape(3, 2) * 0.04
    per_path = np.array([[[1.0, 2.0], [3.0, 4.0]], [[5.0, 6.0], [7.0, 8.0]]])
    diff = np.einsum("ptj,ltj->pl", noise, per_path)
    g = a + np.array([[3.8, 4.8], [3.0, 4.0], [7.0, 8.0]]) / scale
    want = (
        np.stack(
            [
                g[0] + 0.75 * (0.3 * g[1] + 0.7 * g[2]),
                g[1] + 0.75 * g[0],
                g[2] + 0.75 * g[0],
            ]
        )
        / 1.75
    )
    np.testing.assert_allclose(estimate(t, a, noise, diff, k, scale), want)
    np.testing.assert_allclose(conditional(t, a[t.idx]), a)


def test_full_rays():
    task, t, a, _, g = load()
    d = rays(task, g)
    assert not np.any(d[0, :, 4:]) and not np.any(d[1, :, :4])
    folder = Path("results/diagnostics/lift-bundle")
    rows = json.loads((folder / "rays.json").read_text())
    witness = json.loads((folder / "rays-verify.json").read_text())
    with np.load(folder / "rays.npz") as data:
        np.testing.assert_array_equal(data["a"], a)
        for i, row in enumerate(rows["players"]):
            np.testing.assert_allclose(row["slope"], t.reach @ (g * d[i]).sum(1))
            np.testing.assert_allclose(row["slope"], row["probes"][1][3], rtol=1e-4)
            sl = slice(i * 4, i * 4 + 4)
            np.testing.assert_allclose(
                data["separate"][:, sl],
                np.clip(a + row["best_step"] * d[i], -1, 1)[:, sl],
            )
            np.testing.assert_allclose(
                row["gain"], witness["gains"][i], rtol=0, atol=1e-12
            )
