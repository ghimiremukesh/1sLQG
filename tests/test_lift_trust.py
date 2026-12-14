from types import SimpleNamespace

import numpy as np
import pytest

from experiments.lift_branch import contributions
from experiments.lift_trust import direction, ratio, signature
from oslqg_bench.lq.tree_ilqr import Tree
from oslqg_bench.tasks import make_task


def test_shared_direction():
    task = make_task("manipulation")
    t = Tree(
        np.array([[0, *range(1, 32)], [0, *range(32, 63)]]),
        np.array([[0.25, 0.05], [0.25, 0.45]]),
        4,
    )
    rng = np.random.default_rng(5)
    B = rng.normal(0, 1e-4, (t.n, 6, 8))
    A = np.tile(np.eye(6), (t.n, 1, 1))
    a = rng.uniform(-0.04, 0.04, (t.n, 8))

    def linear(actions):
        X = np.zeros((t.n + 1, 6))
        for e, p in enumerate(t.parent):
            X[e] = X[p] + B[e] @ actions[e]
        return {"a": actions, "A": A, "B": B, "X": X[:-1]}

    data = linear(a)
    raw, s = contributions(task, t, data)
    g = raw.sum(0)
    u, H = direction(task, t, data, np.arange(t.n), np.arange(2), g, s)
    b = a + 0.3 * u
    change = contributions(task, t, linear(b))[0].sum(0)
    np.testing.assert_allclose(change, 0.7 * g, atol=1e-12)
    assert ratio(a, g, b, change, H, s) == pytest.approx(1.0)
    assert ratio(a, g, b, 2 * g, H, s) < 0


def test_contact_signature():
    contacts = [
        SimpleNamespace(geom1=2, geom2=3, efc_address=7),
        SimpleNamespace(geom1=1, geom2=4, efc_address=-1),
    ]
    orig = signature(SimpleNamespace(contact=contacts))
    contacts.reverse()
    assert orig == signature(SimpleNamespace(contact=contacts))
    contacts[0].efc_address = 0
    assert orig != signature(SimpleNamespace(contact=contacts))


def test_contact_secant_and_radius():
    from experiments.lift_trust import secant, trust_step

    H = np.eye(8)
    step = np.arange(8).reshape(1, -1) * 0.001
    change = step * 2
    new = secant(H, step, change)
    np.testing.assert_allclose(new @ step.ravel(), change.ravel())
    weight = np.ones_like(step)
    d = trust_step(new, change, weight, 0.001)
    assert np.linalg.norm(d) == pytest.approx(0.001)
    np.testing.assert_allclose(
        trust_step(new, change, weight, 1.0), -step, atol=1.0e-13
    )


def test_archived_responses():
    import json
    from pathlib import Path

    folder = Path("results/diagnostics/lift-trust")
    summary = json.loads((folder / "trace.json").read_text())
    with np.load(folder.parent / "lift-rejected.npz") as tree:
        prefix = tree["idx"][:, :28]
    for i, source in enumerate(
        [folder.parent / "lift-curvature/extended.npz", folder / "candidate.npz"]
    ):
        with (
            np.load(source) as candidate,
            np.load(folder / f"sample{i}.npz") as sampled,
        ):
            np.testing.assert_array_equal(candidate["a"], sampled["a"])
            np.testing.assert_array_equal(
                sampled["separate"][prefix], candidate["a"][prefix]
            )
            assert np.max(np.abs(sampled["separate"])) <= 1
            history = sampled["history"]
            assert history.shape == (2, 4)
            assert np.all(np.diff(history, axis=1) >= 0)
            initial, one, two = summary[f"verify{i}"]["ordered_costs"]
            np.testing.assert_allclose(
                history[:, -1], [initial - one, two - initial], atol=1e-12, rtol=0
            )


def test_alternating_sample_replay():
    import json
    from pathlib import Path

    folder = Path("results/diagnostics/lift-trust")
    rows = json.loads((folder / "sequential.json").read_text())
    with np.load(folder.parent / "lift-rejected.npz") as tree:
        prefix = tree["idx"][:, :28]
    with np.load(folder / "candidate.npz") as data:
        start = data["a"]
    cost = rows["pre"]["replay"]["ordered_costs"][0]
    assert rows["pre"]["seed"] == rows["post"]["seed"]
    for stage in ("pre", "alt1", "alt2", "post"):
        with np.load(folder / f"{stage}.npz") as data:
            np.testing.assert_array_equal(data["a"][prefix], start[prefix])
            assert np.max(np.abs(data["a"])) <= 1
            if stage.startswith("alt"):
                start = data["a"]
                one, two = data["sequential_changes"][:, -1]
                cost += two - one
                assert rows[stage]["seed"] != rows["pre"]["seed"]
            else:
                np.testing.assert_array_equal(data["a"], start)
                np.testing.assert_array_equal(data["separate"][prefix], start[prefix])
                assert np.max(np.abs(data["separate"])) <= 1
                initial, one, two = rows[stage]["replay"]["ordered_costs"]
                assert initial == pytest.approx(cost, abs=1e-12)
                np.testing.assert_allclose(
                    data["history"][:, -1],
                    [initial - one, two - initial],
                    atol=1e-12,
                    rtol=0,
                )
