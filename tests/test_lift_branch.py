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
