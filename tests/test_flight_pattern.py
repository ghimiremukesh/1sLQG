"""Stationarity and replay checks, not benchmark scores."""

import contextlib

import numpy as np
import pytest

from oslqg_bench.engines import make_engine
from oslqg_bench.lq.flight_history import FlightHistory, lifted, replay
from oslqg_bench.lq.flight_pattern import Pattern
from oslqg_bench.rollout import scenario
from oslqg_bench.tasks import make_task

PATHS = [(0,) * 30, (1,) * 30, (0,) * 16 + (1,) * 14]
MASS = np.array([[0.38, 0.01], [0.02, 0.46], [0.1, 0.03]])
SEED = scenario(900001)[0]


@pytest.fixture
def engine():
    pytest.importorskip("casadi")
    pytest.importorskip("gym_pybullet_drones")
    with contextlib.closing(make_engine(make_task("flight-bullet"))) as e:
        yield e


def setup_tree(engine, game, m):
    t = FlightHistory(make_task(game), PATHS)
    x = lifted(engine.reset(SEED, 0))
    u = np.zeros(t.ushape)
    v = np.zeros(t.vshape)
    return t, t.play(x, m, u, v)


@pytest.mark.parametrize("game", ["flight-bullet", "flight-landing"])
def test_local_candidate_replay(engine, game):
    t, r = setup_tree(engine, game, MASS)
    q = Pattern(t, r).solve(MASS)
    assert np.all(t.depth[q.rollout.end] == 30)
    assert q.stationarity < 5.0e-6
    assert np.all(q.switch_mu <= 1.0e-7)
    assert np.all(q.switch_mu >= q.switch_slope - 1.0e-7)
    check = replay(t, q.rollout, engine, SEED, MASS)
    if game == "flight-landing":
        # A solution of the free-flight equations must fail verification
        # when the original physical bodies make contact.
        assert check.state_error > 1.0e-4
        with pytest.raises(ArithmeticError, match="Unverified free flight"):
            check.check()
    else:
        check.check()
        assert check.cost == pytest.approx(q.rollout.cost, abs=1e-10, rel=0)


def test_signal_envelope_after_native_resolve(engine):
    d = np.array([[0.1, -0.04], [-0.04, 0.12], [-0.06, -0.08]])

    def solve(h):
        m = MASS + h * d
        t, r = setup_tree(engine, "flight-bullet", m)
        q = Pattern(t, r).solve(m, budget=180, tol=1e-9)
        diag = replay(t, q.rollout, engine, SEED, m)
        diag.check()
        return diag.cost, float((d * q.rollout.path_cost).sum())

    eps = 1.0e-5
    grad = solve(0.0)[1]
    fd = (solve(eps)[0] - solve(-eps)[0]) / (2 * eps)
    assert grad == pytest.approx(fd, abs=1.0e-7, rel=0)
