"""Independent response, information, and dual tests for the P2 tree."""

import itertools

import numpy as np
import pytest
import torch

from experiments.fit_security import problem
from experiments.hexner_dual import fit, score
from oslqg_bench.lq.dual_tree import DualTree, FeedbackTree
from oslqg_bench.lq.security import SequenceGame


def extensive_response(seq, tree):
    # Independently assign one scalar P1 decision per observable label history.
    # Solve once over this entire contingent plan without a backward recursion.
    widths = [a.shape[1] for a in tree.probabilities]
    shift = int(tree.timing == "lower")
    keys = [
        (t, h)
        for t in range(seq.steps)
        for h in itertools.product(*(range(w) for w in widths[: t + shift]))
    ]
    eye = np.eye(len(keys) + 1)
    H = np.zeros((len(tree.security), len(eye), len(eye)))
    for path in itertools.product(*(range(w) for w in widths)):
        U = np.stack(
            [eye[keys.index((t, path[: t + shift]))] for t in range(seq.steps)]
        )
        prob = 1.0
        V = []
        node = 0
        for t, a in enumerate(path):
            prob *= tree.probabilities[t][node, a]
            node = widths[t] * node + a
            V.append(tree.rows[t][node, 0] @ np.vstack([eye[-1], U[:t]]))
        T = np.vstack([U, V, eye[-1]])
        H += prob * T.T @ seq.matrix @ T
    np.linalg.cholesky(H[:, :-1, :-1])
    sol = np.linalg.solve(H[:, :-1, :-1], -H[:, :-1, -1:])
    return (H[:, -1, -1] + (H[:, -1:, :-1] @ sol).ravel()) / 2


def test_information_and_gradients(tmp_path):
    g, x, p = problem("coupled")
    seq = SequenceGame.condense(g, x)
    scores = []
    for timing in ["lower", "simultaneous"]:
        model = DualTree(seq, p, [2, 2, 2], timing=timing)
        z = torch.tensor(model.initial(42) * 40, requires_grad=True)
        tree = model.evaluate(z, export=True)
        file = tmp_path / "policy.npz"
        tree.save(file)
        tree = FeedbackTree.load(file)
        np.testing.assert_allclose(
            tree.security, extensive_response(seq, tree), rtol=0, atol=1e-12
        )
        scores.append(tree.security)
        for mu in (0.0, 0.001):
            assert torch.autograd.gradcheck(
                lambda a, model=model, mu=mu: model.evaluate(a, mu), (z,), atol=1e-8
            )
        if timing == "simultaneous":
            with pytest.raises(ValueError, match="lower"):
                tree.split(tree.security, [])
    assert np.all(scores[0] < scores[1] - 1e-7)


def test_dual_barycenter_and_deviation():
    g, x, p = problem("coupled")
    model = DualTree(SequenceGame.condense(g, x), p, [2, 2, 2])
    tree = model.evaluate(torch.tensor(model.initial(7) * 50), export=True)
    z = tree.security.copy()
    u = []
    labels = []
    state = x.copy()
    for t, (label, action) in enumerate(zip([0, 1, 0], [0.31, -1.2, 0.4], strict=True)):
        probs, v, children = tree.split(z, u, labels)
        np.testing.assert_allclose(probs @ children, z, atol=1e-13)
        assert np.linalg.norm(children[0] - children[1]) > 1e-8
        a = v[label, 0]
        loss = 0.5 * g.cfg.tau * (np.ravel(g.R) * action**2 - np.ravel(g.S) * a**2)
        z = children[label] - loss
        state = (
            np.asarray(g.A) @ state
            + np.asarray(g.B1)[:, 0] * action
            + np.asarray(g.B2)[:, 0] * a
        )
        labels.append(label)
        u.append([action])
        if t < 2:
            path = tree.leaf(labels + [0] * (2 - t))
            np.testing.assert_allclose(path.action(u[:-1]), [a])
    terminal = 0.5 * np.ravel(g.Q) * state[0] ** 2 + np.ravel(g.q) * state[0] + g.c
    assert np.all(terminal >= z - 1e-12)
    with pytest.raises(ValueError, match="completed"):
        tree.choices(u[:1])
    with pytest.raises(ValueError, match="label"):
        tree.choices(u[:1], [2])


@pytest.mark.parametrize(
    "k,m,scale,expected", [(3, 2, 0.5, -0.7248072687224669), (10, 1, 1.0, -2880 / 6413)]
)
def test_hexner_recovery(k, m, scale, expected):
    g, x, p, tree, _ = fit(k, m, effort_scale=scale)
    report = score(g, x, p, tree)
    assert abs(report["lower"] - expected) < 1e-10
    assert abs(report["gap"]) < 1e-10
    assert report["max_on_path_error"] < 2e-5
    assert report["max_response_replay_error"] < 1e-10
    if m == 1:
        np.testing.assert_allclose(tree.security, expected, atol=1e-10, rtol=0)
        assert abs(report["clairvoyant_lower"] - expected) < 1e-10


def test_bounded_tracking_controls():
    from experiments.fit_security import replay
    from experiments.hexner_dual import BoundedHexner

    g, x, _p, tree, _ = fit(3, 1, effort_scale=0.5)
    raw = tree.leaf([0] * 3)
    bounded = BoundedHexner(raw, g, x)
    assert bounded.limit < 16
    rng = np.random.default_rng(352)
    paths = list(rng.uniform(-16, 16, (50, 3, 2)))
    # Exact box extremum of one physical row of the unconstrained policy.
    paths.append(16 * np.sign(raw.gain[-1, 1]) * np.sign(raw.offset[-1, 1] or 1))
    assert max(np.max(np.abs(raw.action(u[:2]))) for u in paths) > 16
    for u in paths:
        for t in range(3):
            assert np.max(np.abs(bounded.action(u[:t]))) <= bounded.limit + 1e-12
        for i in range(2):
            assert replay(g, x, bounded, u, i) >= replay(g, x, raw, u, i) - 1e-11
