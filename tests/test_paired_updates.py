import json
from pathlib import Path

import numpy as np
import pytest
import torch

from experiments import paired_updates as pair
from experiments.feedback_security import upper_bound
from experiments.fit_security import SequenceGame, problem, replay
from experiments.landing_pair import LandingPair, infimum, verify

ROOT = Path(__file__).resolve().parents[1]
DATA = json.loads(
    (ROOT / "results/simultaneous/exploitability/paired.json").read_text()
)


def test_poker_convention_and_current_policy():
    for rows in DATA.values():
        assert [r["iteration"] for r in rows] == list(range(len(rows)))
        assert len({r["br_p2"] for r in rows}) > 10
        assert len({r["br_p1"] for r in rows}) > 10
        for r in rows:
            a, b = r["pair"] - r["br_p1"], r["br_p2"] - r["pair"]
            assert min(a, b) >= 0
            assert (a, b) == (r["gain_p1"], r["gain_p2"])
            assert a + b == pytest.approx(r["nash_conv"], abs=1e-14)
            assert (a + b) / 2 == pytest.approx(r["exploitability"], abs=1e-14)


def test_paired_coupled_tree_matches_independent_p1_trace():
    fixed = json.loads(
        (ROOT / "results/simultaneous/exploitability/audit.json").read_text()
    )
    recomputed = pair.coupled()
    np.testing.assert_allclose(
        [r["br_p2"] for r in recomputed],
        [r["br_p2"] for r in fixed["coupled"]["rows"]],
        rtol=0,
        atol=1e-11,
    )
    assert recomputed[0]["br_p1"] != recomputed[-1]["br_p1"]


def test_hexner_vectorized_response_matches_tree_traversal():
    manifest = json.loads((ROOT / "results/simultaneous/hexner/run.json").read_text())
    logits = torch.load(
        ROOT / manifest["checkpoint"], weights_only=True, map_location="cpu"
    )["alpha_state_dict"]["logits"].double()
    levels = [tuple(x.numpy() for x in row) for row in pair.posterior_levels(logits)]
    g, x, p = problem("hexner")
    seq = SequenceGame.condense(g, x)
    current = []
    result = seq.fit(p, callback=current.append)
    assert len(current) == 1 + result.iterations
    B, _ = pair.hexner_payoffs(seq, levels, current[0])
    expected = json.loads(
        (ROOT / "results/simultaneous/exploitability/audit.json").read_text()
    )["hexner"]["br_p2"]
    assert B == pytest.approx(expected, abs=1e-12)


def test_landing_pair_against_actual_dynamics():
    d = verify()
    assert d["exploitability"] < 5e-9
    pol = LandingPair()
    g, x, p = problem("landing")
    seq = SequenceGame.condense(g, x)
    types = np.array([0, 1, 0, 1])
    B = upper_bound(seq, p, types, pol.mass, pol.paths)
    assert B == pytest.approx(d["upper"], abs=1e-11)
    J = sum(
        m * replay(g, x, pol, u, i)
        for i, m, u in zip(types, pol.mass, pol.paths, strict=True)
    )
    r = DATA["landing"][-1]
    np.testing.assert_allclose(
        [J, d["lower"], B], [r["pair"], r["br_p1"], r["br_p2"]], atol=1e-10, rtol=0
    )
    for j, k in enumerate(pol.knots):
        for x, h in [(k, j), (np.nextafter(k, np.inf), j + 1)]:
            u = [[x, 0, 0]]
            np.testing.assert_array_equal(pol.action(u), pol.pieces[h].action(u))
    assert infimum(np.diag([-1, 0]), -1, 2) == -4
