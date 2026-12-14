import numpy as np

from experiments.lift_joint_sampling import choose, pair, weights


def test_sampled_pure_gap():
    rng = np.random.default_rng(8)
    for payoff in (
        np.ones((6, 6)),
        np.array([[1.0, -1.0], [-1.0, 1.0]]),
        rng.normal(size=(6, 6)),
    ):
        costs = np.empty_like(payoff)
        for (i, j), v in np.ndenumerate(payoff):
            costs[i, j] = (v - min(payoff[:, j])) + (max(payoff[i]) - v)
        i, j, start, end = choose(payoff)
        np.testing.assert_allclose(
            [start, end, end], [costs[0, 0], costs.min(), costs[i, j]], atol=1e-14
        )
    assert choose(np.array([[1.0, -1.0], [-1.0, 1.0]]))[-1] == 2


def test_robust_blend_and_pair():
    np.testing.assert_allclose(weights(np.zeros(5)), 0.2)
    w = weights(np.arange(5))
    np.testing.assert_allclose(w.sum(), 1)
    assert np.all(np.diff(w) > 0)
    pool = np.arange(6 * 4 * 8).reshape(6, 4, 8)
    joined = pair(pool, 1, 5)
    np.testing.assert_array_equal(joined[:, :4], pool[1, :, :4])
    np.testing.assert_array_equal(joined[:, 4:], pool[5, :, 4:])


def test_joint_archives():
    import json
    from pathlib import Path

    folder = Path("results/diagnostics/lift-joint")
    record = json.loads((folder / "trace.json").read_text())
    with (
        np.load(folder.parent / "lift-trust/candidate.npz") as base,
        np.load(folder / "candidate.npz") as end,
        np.load(folder.parent / "lift-rejected.npz") as tree,
    ):
        prefix = tree["idx"][:, :28]
        np.testing.assert_array_equal(base["a"][prefix], end["a"][prefix])
        trace = np.array([g["trace"] for g in record["joint"]["groups"]])
        assert trace.shape == (29, 6, 4)
        assert np.all(trace[:, :, 1] <= trace[:, :, 0])
        assert np.sum(trace[:, :, 1] < 1e-14) == 163
        for seed in (605, 3605):
            key = f"joint{seed}"
            with np.load(folder / f"{key}.npz") as sample:
                np.testing.assert_array_equal(sample["a"], end["a"])
                np.testing.assert_array_equal(
                    sample["separate"][prefix], end["a"][prefix]
                )
                assert np.max(np.abs(sample["separate"])) <= 1
                cost, p1, p2 = record[key]["ordered_costs"]
                np.testing.assert_allclose(
                    sample["history"][:, -1], [cost - p1, p2 - cost], rtol=0, atol=1e-12
                )
