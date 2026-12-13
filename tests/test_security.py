"""Regression checks for simultaneous continuous-action security examples."""

import numpy as np
import sympy as sp

from experiments import p2_security
from experiments.exploitability import ct, hexner_audit, play, response


def test_exact_reference_policies():
    coupled = p2_security.coupled()
    assert coupled["P2_first_control_gain"][0] == 0
    assert coupled["value"] == sp.Rational(2170375887097493311, 2607540355408213000)
    assert coupled["dual_difference"] > 1
    assert p2_security.hexner()["value"] == -sp.Rational(2880, 6413)


def test_full_hexner_tree_gains():
    row = hexner_audit()
    np.testing.assert_allclose(row["gap_security"], 8.8226728071e-5, atol=1e-11)
    np.testing.assert_allclose(row["gain_p1"] + row["gain_p2"], row["gap_security"])
    assert np.argmin(row["reveal_sweep"]) == 5
    assert min(row["variance_weights"]) >= 0


def test_continuous_response_with_all_prototypes_coincident():
    game = ct.Game(
        np.array([[1.1]]),
        np.array([[0.25]]),
        np.array([[0.15]]),
        np.array([[[1.3]], [[1.7]]]),
        np.array([[[2.5]], [[3.0]]]),
        np.array([[[2.0]], [[2.0]]]),
        np.array([[2.0], [-2.0]]),
        np.ones(2),
        1.0,
        3,
    )
    tree = ct.build_tree(game, np.zeros((7, 2, 2)), np.array([0.45, 0.55]))
    attained, upper = response(tree, 0.3, 0.001)
    assert abs(upper - attained) < 1e-11
    assert play(tree, 0.3, lambda j, u: 0, 0.001) <= attained
    assert upper <= ct.value(tree, np.array([0.3])) + ct.encoding_penalty(
        tree, 1, 0.001
    )
