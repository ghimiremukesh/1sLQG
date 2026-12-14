import numpy as np
import pytest

from experiments.lift_branch import choose
from oslqg_bench.lq.tree_ilqr import Tree
from oslqg_bench.tasks import make_task


def test_shared_gradient_and_suffix_selection():
    task = make_task("manipulation")
    idx = np.array([[0, *range(1, 32)], [0, *range(32, 63)]])
    tree = Tree(idx, np.array([[0.35, 0.15], [0.15, 0.35]]), 4)
    A = np.tile(np.eye(6), (tree.n, 1, 1))
    B = np.zeros((tree.n, 6, 8))
    B[0, 0, 0] = 0.001
    base = {"a": np.zeros((tree.n, 8)), "X": np.zeros((tree.n, 6)), "A": A, "B": B}
    base["a"][1, 0] = 0.6
    trial = {k: v.copy() for k, v in base.items()}
    trial["a"][1, 0] = 0.01
    trial["a"][32, 6] = 0.9
    trial["X"][31, 0] = 0.001
    _, mask, stats = choose(task, tree, base, trial, "cpu", 64)
    assert mask.tolist() == [True, False]
    assert stats["max"] == pytest.approx(0.01)
    trial["a"][0, 1] = 0.03
    with pytest.raises(AssertionError):
        choose(task, tree, base, trial, "cpu", 64)


def test_archived_native_residuals():
    import json
    from pathlib import Path

    folder = Path("results/diagnostics/lift-curvature")
    task = make_task("manipulation")
    with np.load(folder.parent / "lift-rejected.npz") as src:
        tree = Tree(src["idx"], src["m"], 4)
    with np.load(folder / "extended.npz") as d:
        a, g, pose = d["a"], d["g"], d["pose"]
        info = json.loads(str(d["metrics"]))
    assert a.shape == g.shape == (tree.n, 8)
    assert np.all(np.isfinite(pose)) and pose.shape == (tree.n, 6)
    assert abs(a).max() <= 1.0
    signed = task.dt * np.r_[task.R[0].diagonal(), -task.S[0].diagonal()]
    residual = a - np.clip(a - g / signed, -1, 1)
    report = json.loads((folder / "extended.json").read_text())
    assert info == report["metrics"]
    np.testing.assert_allclose(
        np.sqrt(tree.reach @ (residual**2 @ abs(signed))), info["weighted"]
    )
    for i in range(2):
        witness = report["witnesses"][f"P{i + 1}"]
        e = witness["edge"]
        j = witness["component"] - 1 + 4 * i
        assert tree.depth[e] + 1 == witness["move"]
        assert abs(residual[e, j]) == pytest.approx(info[f"p{i + 1}"])
        assert g[e, j] == pytest.approx(witness["gradient"])
        values = np.array(witness["probes"])
        np.testing.assert_allclose(
            values[:, 0] * values[:, 1] * (2 * i - 1), values[:, 2]
        )
        np.testing.assert_allclose(values[-2:, 1], g[e, j], rtol=1e-3)
        assert values[:, 2].max() == witness["best_gain"] > 0
