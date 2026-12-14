"""Stationarity and replay checks, not benchmark scores."""

import contextlib

import numpy as np
import pytest

from oslqg_bench.engines import make_engine
from oslqg_bench.lq.flight_pattern import Pattern, initialize_pattern
from oslqg_bench.lq.flight_stopped import FlightHistory, lifted, replay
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


def setup_tree(engine, game, mode, m):
    t = FlightHistory(make_task(game), PATHS)
    x = lifted(engine.reset(SEED, 0))
    u = np.zeros(t.ushape)
    v = np.zeros(t.vshape)
    if mode == "early":
        v[:, 2] = -0.98
    if mode == "mixed":
        v[[h[0] == 0 for h in t.edges], 2] = -0.85
    return t, t.play(x, m, u, v)


@pytest.mark.parametrize("game", ["flight-bullet", "flight-landing"])
@pytest.mark.parametrize("mode", ["full", "early", "mixed"])
def test_local_candidate_replay(engine, game, mode):
    t, r = setup_tree(engine, game, mode, MASS)
    if mode == "full":
        p = Pattern(t, r)
        q = p.solve(MASS)
    else:
        coupled = game == "flight-bullet"
        p, report = initialize_pattern(t, r, MASS, sweeps=3 if coupled else 1)
        assert all(n > 0 for _, n in report)
        q = p.solve(
            MASS, budget=350, initialize=True, proximal=1.0 if coupled else 12.0
        )
        assert q.multipliers.max() > 0.0
        assert q.boundary < 1.0e-7
    assert q.stationarity < 5.0e-6
    assert np.all(q.switch_mu <= 1.0e-7)
    assert np.all(q.switch_mu >= q.switch_slope - 1.0e-7)
    if mode == "mixed" and game == "flight-bullet":
        # The free coordinate at this controller clip is an actual
        # nonsmooth minimum in this direction. Test both sides in Bullet.
        assert len(q.switch_mu) > 0
        edge, vehicle, _, axis, _ = p.switches.spec[0]
        assert vehicle == 0
        for h in (-1.0e-5, 1.0e-5):
            u = q.rollout.u.copy()
            u[edge, axis] += h
            trial = t.play(p.x0, MASS, u, q.rollout.v)
            response = replay(t, trial, engine, SEED, MASS)
            response.check()
            assert response.cost > q.rollout.cost
    check = replay(t, q.rollout, engine, SEED, MASS)
    if game == "flight-landing" and mode != "early":
        # A solution of the free-flight equations must fail verification
        # when the original physical bodies make contact.
        assert check.state_error > 1.0e-4
        with pytest.raises(ArithmeticError, match="Unverified free flight"):
            check.check()
    else:
        check.check()
        assert check.cost == pytest.approx(q.rollout.cost, abs=1e-10, rel=0)


@pytest.mark.parametrize("mode", ["early", "full"])
def test_signal_envelope_after_native_resolve(engine, mode):
    d = np.array([[0.1, -0.04], [-0.04, 0.12], [-0.06, -0.08]])

    def solve(h):
        m = MASS + h * d
        t, r = setup_tree(engine, "flight-bullet", mode, m)
        q = Pattern(t, r).solve(
            m, budget=180, tol=1e-9, damping=0.5 if mode == "early" else 1.0
        )
        diag = replay(t, q.rollout, engine, SEED, m)
        diag.check()
        return diag.cost, float((d * q.rollout.path_cost).sum())

    eps = 1.0e-5
    grad = solve(0.0)[1]
    fd = (solve(eps)[0] - solve(-eps)[0]) / (2 * eps)
    assert grad == pytest.approx(fd, abs=1.0e-7, rel=0)
