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


def test_frozen_extra_plans():
    import json
    from pathlib import Path

    import torch

    from experiments.lift_full_probe import load
    from experiments.lift_sequence_grad import cached_game
    from experiments.lift_sequence_verify import check

    folder = Path("results/diagnostics/lift-sequence")
    _, t, *_ = load()
    with np.load(folder / "expanded.npz") as d:
        raw, x, y = d["raw"], d["x"], d["y"]
    expected, gaps = check(t, raw, x, y, extra=True)
    assert max(map(abs, gaps)) < 1e-10
    solve = cached_game(raw, t, extra=True)
    value, left, right, *_ = solve(torch.from_numpy(t.mass[t.idx[:, -1]]))
    np.testing.assert_allclose(
        [value, left, right], [expected, 0, 0], atol=1e-10, rtol=0
    )
    with np.load(folder / "seq-solution.npz") as d:
        original_x, original_y = d["x"], d["y"]
    costs = np.einsum("lijk,lk->lij", raw, t.mass[t.idx[:, -1]])
    anchor = np.einsum(
        "lij,li,lj", np.nan_to_num(costs[:, :-1, :-1]), original_x, original_y
    )
    gains = [
        anchor - (costs[:, -1, :-1] * original_y).sum(),
        (costs[:, :-1, -1] * original_x).sum() - anchor,
    ]
    reference = json.loads((folder / "seq-stress.json").read_text())
    np.testing.assert_allclose(gains, reference["gains"], atol=1e-12, rtol=0)
    assert json.loads((folder / "expanded-grad.json").read_text())["max_error"] < 1e-10


def test_signal_comparison():
    import json
    from pathlib import Path

    from experiments.lift_full_probe import load
    from experiments.lift_sequence_grad import recover
    from experiments.lift_signal_check import contrast

    folder = Path("results/diagnostics/lift-sequence")
    _, t, *_ = load()
    signals, _, _ = recover(t)
    first = np.array(signals.paths)[:, 0] == 0
    for i, mass in enumerate(
        [
            t.mass[t.idx[:, -1]],
            np.array(json.loads((folder / "second/mass.json").read_text())),
        ]
    ):
        dm, b = contrast(mass, first)
        changed = mass + 1e-5 * dm
        np.testing.assert_allclose(mass.sum(0), changed.sum(0))
        np.testing.assert_allclose(mass[first].sum(), changed[first].sum())
        new = changed[first].sum(0) / mass.sum(0)
        np.testing.assert_allclose(abs(new[0] - new[1]) - abs(b[0] - b[1]), 1e-5)
        row = json.loads((folder / "disclosure.json").read_text())[2 * i]
        np.testing.assert_allclose(row["branch_probabilities"], b)
        np.testing.assert_allclose(
            row["slope_LQ_finite"], row["central_LQ_finite"], rtol=0, atol=2e-10
        )
        assert max(row["slope_LQ_finite"]) < 0


def test_first_training_pair():
    import json
    from pathlib import Path

    from experiments.lift_full_probe import load
    from experiments.lift_sequence_verify import check

    folder = Path("results/diagnostics/lift-sequence")
    _, t, *_ = load()
    records = json.loads((folder / "paired/record.json").read_text())
    assert records["updated"]["value"] < records["initial"]["value"]
    for j, d in enumerate((folder, folder / "second")):
        sid = 940001 + j
        with np.load(d / "seq-cost.npz") as data:
            assert int(data["sid"]) == sid
            raw = data["raw"]
        with np.load(folder / f"paired/{sid}.npz") as data:
            raw[tuple(data["indices"].T)] = data["costs"]
            for k, label in enumerate(("initial", "updated")):
                tree = Tree(t.idx, data[f"m{k}"], 4)
                value, gaps = check(tree, raw, data[f"x{k}"], data[f"y{k}"])
                assert max(map(abs, gaps)) < 1e-9
                assert abs(value - records[label]["cases"][j]["value"]) < 1e-11
