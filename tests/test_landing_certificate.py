"""Check the rational witness against the actual ten-step landing model."""

import json

import numpy as np
import pytest

from experiments.fit_landing_switch import generate
from experiments.fit_security import problem, replay
from experiments.landing_certificate import (
    DEFAULT,
    SwitchingPolicy,
    read,
    tracking,
    verify,
)
from oslqg_bench.lq.security import SequenceGame


def test_exact_landing_separation(tmp_path):
    saved = verify()
    assert saved["improvement_lower"] > 0.00092
    refit = generate(tmp_path / "refit.json")
    assert refit["improvement_lower"] > 0.00092


def test_exact_cost_uses_same_plant_and_convention():
    g, x, _ = problem("landing")
    H = SequenceGame.condense(g, x).matrix
    for i in range(2):
        ref = np.zeros((61, 61))
        for j in range(2):
            for axis in range(3):
                ids = [*(30 * j + np.arange(10) * 3 + axis), 60]
                ref[np.ix_(ids, ids)] += (-1) ** j * np.array(
                    tracking(i, j, axis), dtype=float
                )
        np.testing.assert_allclose(ref, H[i] / 2, atol=1e-14, rtol=0)


def test_physical_best_responses_on_both_sides():
    g, x, _ = problem("landing")
    policy = SwitchingPolicy()
    np.testing.assert_array_equal(policy.action([]), policy.pieces[1].action([]))
    H = SequenceGame.condense(g, x).matrix
    report = verify()
    for h, affine in enumerate(policy.pieces):
        T = np.vstack(
            [
                np.eye(31)[:30],
                np.c_[affine.gain.reshape(30, 30), affine.offset.ravel()],
                np.eye(31)[-1],
            ]
        )
        for i, M in enumerate(T.T @ H @ T):
            unconstrained = np.linalg.solve(M[:30, :30], -M[:30, 30])
            boundary = 9.0 if h == 0 else np.nextafter(9.0, np.inf)
            first = (min if h == 0 else max)(boundary, unconstrained[0])
            tail = np.linalg.solve(M[1:30, 1:30], -M[1:30, 30] - first * M[1:30, 0])
            path = np.r_[first, tail].reshape(10, 3)
            np.testing.assert_allclose(
                replay(g, x, policy, path, i),
                report["piece_infima"][i][h],
                atol=1e-10,
                rtol=0,
            )


def test_reject_anticipation(tmp_path):
    raw = json.loads(DEFAULT.read_text())
    f = tmp_path / "bad.json"
    raw["rows"][1][3][4] = 1
    f.write_text(json.dumps(raw))
    with pytest.raises(ValueError, match="Noncausal"):
        read(f)
