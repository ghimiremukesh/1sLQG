"""Regression and held-out checks using the original simultaneous costs."""

import json

import numpy as np
import pytest

from experiments.amortized_security import COMMON, TEST, TRAIN, contexts, run
from experiments.fit_security import problem
from experiments.lq_audit import ROOT
from oslqg_bench.lq.amortized_security import CommonPolicy, train_common
from oslqg_bench.lq.security import SequenceGame

DATA = ROOT / "results/simultaneous/amortized"


@pytest.mark.parametrize("game", COMMON)
def test_frozen_pairs(game):
    rows = run(game, DATA, True)
    assert len(rows) == 64
    assert max(abs(r["exploitability"]) for r in rows) < 1e-9


def test_fresh_fit_and_no_online_solve(tmp_path, monkeypatch):
    game, x, p = problem("hexner")
    model, _ = train_common(game, *contexts("hexner", 32, TRAIN))
    model.save(tmp_path / "pair.npz")
    restored = CommonPolicy.load(tmp_path / "pair.npz")
    state, prior = next(zip(*contexts("hexner", 4, TEST), strict=True))
    reference = SequenceGame.condense(game, state).fit(prior)

    def forbidden(*args, **kwargs):
        raise AssertionError("No online optimizer allowed")

    with monkeypatch.context() as m:
        m.setattr(np.linalg, "solve", forbidden)
        m.setattr(SequenceGame, "fit", forbidden)
        pair = restored(state, prior)
        np.testing.assert_allclose(pair.plans, reference.p1, atol=1e-10)
        a = pair.p2.action([])
        assert (
            np.linalg.norm(pair.p2.action([[1.0, -2.0]]) - pair.p2.action([[0.0, 0.0]]))
            > 1e-7
        )
        np.testing.assert_array_equal(a, pair.p2.action([]))
    np.testing.assert_allclose(
        SequenceGame.condense(game, state).best_response(pair.p2)[0] @ prior,
        reference.lower,
        atol=1e-10,
    )
    with pytest.raises(ValueError):
        restored(x, [0.8, 0.8])
    with pytest.raises(ValueError):
        restored(x, p).p1(2)
    with pytest.raises(ValueError):
        restored(x, p).p2.action(np.zeros((10, 2)))
    with pytest.raises(ValueError, match="common quadratic"):
        train_common(problem("landing")[0], *contexts("landing", 32, TRAIN))


@pytest.mark.parametrize("name", ["coupled", "cartpole"])
def test_effort_policy(name):
    from experiments.amortized_security import audit
    from oslqg_bench.lq.effort_security import EffortPolicy, train_effort

    path = DATA / (name + ".npz")
    model = EffortPolicy.load(path)
    g, x, p = problem(name)
    fitted = train_effort(g, *contexts(name, 128, TRAIN), name == "cartpole")
    np.testing.assert_allclose(model.center, fitted.center, atol=1e-9)
    scores = json.loads(path.with_suffix(".json").read_text())
    for row in scores["rows"]:
        x, p = np.array(row["x"]), np.array(row["p"])
        check = audit(g, x, p, model(x, p))
        np.testing.assert_allclose(
            [row["B"], row["L"]], [check["B"], check["L"]], atol=1e-9, rtol=0
        )
    assert scores["max_absolute"] < 1e-6
