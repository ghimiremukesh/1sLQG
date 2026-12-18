"""Check the disclosed information and control comparisons reported in Figures 2 and 4."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from experiments.simulator_comparison import cartpole, percent
from oslqg_bench.lq.ordered_effort import OrderedEffort
from oslqg_bench.tasks import make_task
from tools.plot_disclosure import (
    ROOT,
    fraction,
    primal_coefficients,
    read_runs,
    reveal_moves,
)


@pytest.mark.parametrize(
    "name, move",
    [
        ("navigation", 23),
        ("cartpole", 1),
        ("flight-bullet", 18),
        ("flight-landing", 28),
        ("manipulation", 1),
    ],
)
def test_disclosure_over_all_histories(name, move):
    runs = read_runs(name)
    assert runs.shape == (5, make_task(name).steps + 1)
    np.testing.assert_array_equal(reveal_moves(runs), [move] * 5)
    assert runs[:, :move].max() < 0.0005
    assert runs[:, move].min() > 0.99
    if name in ("navigation", "flight-bullet", "manipulation"):
        scores = primal_coefficients(make_task(name))
        assert np.all(scores[: move - 1] < 0) and scores[move - 1] > 0
    if name == "manipulation":
        assert np.all(scores > 0)


def test_scalar_fraction_matches_explicit_branching():
    task = SimpleNamespace(name="navigation", steps=3)
    p = np.array([0.3, 0.7])
    w = np.array([0.8, 0.2, 0.6])
    active = [(1.0, p)]
    actual = []
    for s in w[::-1]:
        active = [
            (mass * q[i], (1 - s) * q + s * np.eye(2)[i])
            for mass, q in active
            for i in range(2)
        ]
        actual.append(1 - sum(mass * np.prod(q) for mass, q in active) / np.prod(p))
    np.testing.assert_allclose(fraction(task, None, p, w, 0), actual)


def test_cartpole_separating_force_and_full_exit_distribution():
    task = make_task("cartpole")
    solver = OrderedEffort(task)
    with np.load(ROOT / "cartpole-p1.npz") as data:
        x, p = data["x"], data["p"]
        for i in range(5):
            signal = data[f"s{i}"][-1]
            tree = solver.evaluate(x[None], p[None], signal[None])
            assert tree.weights[0, 0] > 0.998
            forces = 6 * np.array([solver.feedback[0, 0] @ x, tree.gains[0, 0, 0] @ x])
            np.testing.assert_allclose(forces, [-1.35, -1.19], atol=0.005)
            # Sum the exit histories. Only the continuing node remains ambiguous.
            mass = p[1] + p[0] * np.cumsum(tree.weights[0, :0:-1])[::-1]
            posterior = p[1] / mass
            reference = 1 - mass * posterior * (1 - posterior) / np.prod(p)
            np.testing.assert_allclose(
                fraction(task, x, p, signal, i), reference, atol=1e-14
            )


@pytest.mark.parametrize(
    "case, expected",
    [
        ("test", (0.00003549172, 0.00003262277)),
        ("triple", (0.003378192, 0.003367150)),
    ],
)
def test_cartpole_gains_are_paired_within_each_disclosure_law(case, expected):
    folder = ROOT.parent / "cartpole-control"
    protocol = json.loads((folder / f"{case}.json").read_text())["protocol"]
    learned, fixed = cartpole(folder / f"{case}.csv", protocol)
    for paired, count, result in zip((learned, fixed), (5, 1), expected, strict=True):
        baseline = paired["tangent"]
        assert baseline.shape == (count, 64)
        mean, lo, hi = percent(baseline - paired["native"], baseline)
        assert lo < mean < hi and mean == pytest.approx(result, rel=1e-6)
