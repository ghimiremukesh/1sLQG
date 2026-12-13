"""Cross-check the timing certificate against the physical plant and saved trees."""

import json

import numpy as np
import pytest
import torch

from experiments.landing_timing import (
    CERT,
    DroneLanding,
    minimum,
    verify,
    witnesses,
)
from oslqg_bench.lq.path_tree import evaluate
from oslqg_bench.lq.security import SequenceGame


def test_separation_applies_to_every_final_seed_and_to_a_feasible_tree():
    bound = verify()
    assert bound["simultaneous_gap_lower"] > 0.1965
    traces = json.loads((CERT.parents[1] / "p1/traces.json").read_text())["landing"]
    assert traces["seeds"] == list(range(5)) and traces["update"][-1] == 2000
    scores = np.array(traces["primal"])[:, -1]
    assert np.all(scores + bound["encoding_allowance"] < bound["current_ceiling"])
    assert np.all(
        np.array(traces["br_p2"])[:, -1] + 4 * (scores + bound["encoding_allowance"])
        >= bound["weighted_lower"]
    )
    g = DroneLanding()
    x, p = g.default_initial_state(), g.default_prior()
    masses = x.new_tensor([[0.438, 0], [0.062, 0.019], [0, 0.481]])
    paths = torch.tensor([[0] * 10, [1] + [0] * 9, [1] + [0] * 6 + [1, 0, 0]])
    tree = evaluate(g, x, p, paths, masses)
    assert tree.value.item() == pytest.approx(bound["labeled_example"], abs=1e-12)
    # Perturbing u can never affect the other drone, even after ten moves.
    for k in range(10):
        B = torch.linalg.matrix_power(g.A, k) @ g.B1
        assert not torch.count_nonzero(B[6:])
        curvature = g.cfg.tau * g.R + B.T @ g.Q @ B
        assert torch.linalg.eigvalsh(curvature).max().item() <= 0.7635 + 1e-14


def test_direct_unconstrained_minima_match_both_rational_schur_complements():
    g = DroneLanding()
    H = SequenceGame.condense(g, g.default_initial_state().numpy()).matrix
    laws = witnesses(json.loads(CERT.read_text()))
    weighted = np.zeros((2, 31, 31))
    for law, w in zip(laws, [4, 1], strict=True):
        L = np.array(law, dtype=float)
        T = np.vstack((np.eye(31)[:30], np.c_[L[:, 1:], L[:, 0]], np.eye(31)[30]))
        weighted += w * (T.T @ H @ T)
    for i, D in enumerate(weighted):
        np.linalg.cholesky(D[:-1, :-1])
        x = np.linalg.solve(D[:-1, :-1], -D[:-1, -1])
        score = (D[-1, -1] + x @ D[-1, :-1]) / 2
        assert float(minimum(i, laws)) > [-0.95274, 1.51819][i]
        assert score == pytest.approx(float(minimum(i, laws)), abs=1e-10)


@pytest.mark.parametrize("name,column", [("current", 4), ("simultaneous", 1)])
def test_illegal_information_invalidates_the_certificate(name, column):
    raw = json.loads(CERT.read_text())
    raw[name][0][column] = 1
    with pytest.raises(ValueError, match="observation"):
        verify(raw)
