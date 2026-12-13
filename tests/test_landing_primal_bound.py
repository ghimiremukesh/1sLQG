"""Verify the P1 training bound in the original plant and timing."""

import json

import numpy as np
import pytest

from experiments.landing_primal_bound import CERT, SequenceGame, problem, read, verify


def test_primal_witness_needs_current_u_and_rejects_future_controls():
    raw = json.loads(CERT.read_text())
    assert np.any(np.asarray(raw["matrices"])[:, :3, 1:4])
    raw["matrices"][0][0][4] = 1
    with pytest.raises(ValueError, match="Future"):
        read(raw)


def test_interval_minima_by_independent_physical_condensation():
    bound = verify()
    edges, matrices = read(json.loads(CERT.read_text()))
    g, x, _ = problem("landing")
    H = SequenceGame.condense(g, x).matrix
    scores = []
    for j, L in enumerate(matrices):
        law = np.array(L, dtype=float)
        lift = np.vstack(
            [np.eye(31)[:30], np.c_[law[:, 1:], law[:, 0]], np.eye(31)[30]]
        )
        D = lift.T @ H @ lift
        np.linalg.cholesky(D[:, 1:30, 1:30])
        costs = []
        for matrix in D:

            def optimum(s, matrix=matrix):
                u = np.linalg.solve(
                    matrix[1:30, 1:30], -matrix[1:30, -1] - matrix[1:30, 0] * s
                )
                y = np.r_[s, u, 1.0]
                return y @ matrix @ y / 2

            lo, hi = edges[j : j + 2]
            candidates = list(map(float, filter(lambda a: a is not None, (lo, hi))))
            s = np.linalg.solve(matrix[:30, :30], -matrix[:30, -1])[0]
            if (lo is None or s > float(lo)) and (hi is None or s < float(hi)):
                candidates.append(s)
            costs.append(min(map(optimum, candidates)))
        scores.append(costs)
    np.testing.assert_allclose(
        np.min(scores, axis=0), bound["typewise"], rtol=0, atol=2e-9
    )
    rows = json.loads((CERT.parents[1] / "p1" / "traces.json").read_text())["landing"]
    end = np.array(rows["primal"])[:, -1]
    assert len(end) == 5
    assert np.max(end - bound["lower"]) < 5e-5
    assert np.min(end - bound["lower"]) > 0
    assert bound["width"] < 1.7e-5
