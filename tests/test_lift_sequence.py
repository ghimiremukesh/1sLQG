import numpy as np

from experiments.lift_cut import cut
from experiments.lift_sequence import design, game, oracle
from oslqg_bench.lq.tree_ilqr import Tree


def test_matching_pennies():
    payoff = np.array([[[1.0, -1.0], [-1.0, 1.0]]])
    labels = np.array([1])
    matrix = np.ones((1, 1))
    x, y = game(payoff, labels, matrix, {0}, {0})
    np.testing.assert_allclose([x, y], 0.5)
    np.testing.assert_allclose(oracle(payoff, labels, matrix, x, y)[:3], 0, atol=1e-12)


def test_sequence_oracle():
    paths = np.array([np.arange(32), np.r_[np.arange(19), np.arange(32, 45)]])
    t = Tree(paths, np.array([[0.2, 0.2], [0.3, 0.3]]), 4)
    labels, M = design(paths, 2)
    costs = np.random.default_rng(92).normal(size=(2, 9, 9))
    active = set(range(len(labels)))
    x, y = game(costs, labels, M, active, active)
    value, g1, g2, _, _ = oracle(costs, labels, M, x, y)
    np.testing.assert_allclose([g1, g2], 0, atol=1e-10)
    np.testing.assert_allclose(value, np.einsum("lij,li,lj", costs, x, y))
    for p, plan in enumerate((x, y)):
        assert plan.min() >= -1e-10
        np.testing.assert_allclose(plan.sum(1), 1)
        np.testing.assert_allclose(plan[0, 1:5], plan[1, 1:5])
        cond = (
            np.einsum("lij,lj->li", costs, y)
            if not p
            else np.einsum("lij,li->lj", costs, x)
        )
        changes = np.zeros((4, 2, t.n))
        for i, d in enumerate((0, 16, 24, 28)):
            for l in range(2):
                changes[i, :, paths[l, d]] += (2 * p - 1) * (
                    cond[l, 1 + i * 2 : 3 + i * 2] - cond[l, 0]
                )
        gain, _ = cut(t, changes, [0, 16, 24, 28])
        np.testing.assert_allclose(
            cond[:, 0].sum() + (2 * p - 1) * gain, value, atol=1e-10
        )


def test_replay_cached_solution():
    import json
    from pathlib import Path

    import torch

    from experiments.lift_full_probe import load
    from experiments.lift_sequence_grad import cached_game, layer, recover
    from experiments.lift_sequence_verify import check

    folder = Path("results/diagnostics/lift-sequence")
    _, t, *_ = load()
    with np.load(folder / "seq-cost.npz") as data:
        raw = data["raw"]
        np.testing.assert_array_equal(data["idx"], t.idx)
        assert int(data["sid"]) == 940001
        assert abs(data["controls"]).max() <= 1
    with np.load(folder / "seq-solution.npz") as data:
        x, y = data["x"], data["y"]
    value, gaps = check(t, raw, x, y)
    np.testing.assert_allclose(gaps, 0, atol=1e-10)
    assert abs(value - 0.531279802289063) < 1e-10
    s, z, prior = recover(t)
    z.requires_grad_()
    m = s.masses(torch.stack((z, -z), -1) * 0.5, prior)
    loss, gains, *_ = layer(cached_game(raw, t), raw, m)
    loss.backward()
    assert abs(loss.item() - value) < 1e-10 and max(map(abs, gains)) < 1e-10
    reference = json.loads((folder / "seq-grad.json").read_text())
    np.testing.assert_allclose(
        z.grad.ravel().numpy(), np.asarray(reference["rows"])[:, 1], atol=1e-10, rtol=0
    )
    assert reference["max_perturbed_gap"] < 1e-10
    with np.load(folder / "exchange.npz") as replay:
        np.testing.assert_array_equal(replay["actions"][3], replay["actions"][7])
