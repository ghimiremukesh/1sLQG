from contextlib import closing

import numpy as np
import pytest

from oslqg_bench.engines import make_engine
from oslqg_bench.lq.flight_box import BoxFeedback
from oslqg_bench.lq.flight_deviation import _gain, response_gradient
from oslqg_bench.lq.flight_feedback import FlightFeedback
from oslqg_bench.lq.flight_history import FlightHistory, lifted
from oslqg_bench.lq.flight_pattern import Pattern
from oslqg_bench.lq.flight_response import NativeLaw
from oslqg_bench.rollout import scenario
from oslqg_bench.tasks import make_task

pytest.importorskip("casadi")
pytest.importorskip("gym_pybullet_drones")
PATHS = [(1,) * 30, (0,) * 16 + (1,) * 14, (0,) * 30]
M = np.array([[0.02, 0.46], [0.1, 0.03], [0.38, 0.01]])
SEED = scenario(900001)[0]


@pytest.mark.parametrize("method", ["lq", "box", "native"])
def test_closed_loop_gradient(method):
    task = make_task("flight-bullet")
    t = FlightHistory(task, PATHS)
    law = NativeLaw(FlightHistory(task, PATHS, simultaneous=True), M)
    with closing(make_engine(task)) as engine:
        if method == "lq":
            policy = law.linear_feedback()
        elif method == "box":
            policy = BoxFeedback(t, M)
        else:
            x = lifted(engine.reset(SEED, 0))
            r = t.play(x, M, np.zeros(t.ushape), np.zeros(t.vshape))
            q = Pattern(t, r, compiled=True).solve(M, tol=1.0e-10)
            policy = FlightFeedback(t, M, q, ())
        rng = np.random.default_rng(203)
        v = rng.uniform(-0.03, 0.03, law.tree.vshape)
        direction = rng.normal(size=v.shape)
        score, g = response_gradient(law, engine, SEED, policy, v)
        assert score.u.shape == t.ushape and g.shape == v.shape
        ref = law.evaluate(engine, SEED, policy, v)
        np.testing.assert_array_equal(ref.u, score.u)
        h = 1.0e-5
        left, right = [
            law.evaluate(engine, SEED, policy, v + i * h * direction).cost
            for i in (-1, 1)
        ]
        assert (right - left) / (2 * h) == pytest.approx(
            (g * direction).sum(), abs=2e-6, rel=1e-6
        )


def test_clipping_and_label_branches():
    raw = np.array([[1.2, 0.0, 0.0], [0.8, 0.5, 0.3]])
    du = np.ones((2, 3, 24))
    K = _gain(raw, du, 1.0e-3)
    assert not K[0, 0].any() and K[1].all()
    raw[0, 0] = 1.0
    with pytest.raises(ArithmeticError, match="clipping"):
        _gain(raw, du, 1.0e-3)
    raw[0] = raw[1] + np.array([0.0, 0.0, 0.001])
    with pytest.raises(ArithmeticError, match="encoding"):
        _gain(raw, du, 1.0e-3)


def test_response_uses_feasible_side_at_reset():
    task = make_task("flight-bullet")
    t = FlightHistory(task, PATHS, simultaneous=True)
    law = NativeLaw(t, M)
    policy = law.linear_feedback()
    v = np.zeros(t.vshape)
    v[0] = [1.0, -1.0, 1.0]
    d = np.zeros_like(v)
    d[0] = [-0.9, 0.7, -0.8]
    with closing(make_engine(task)) as engine:
        score, g = response_gradient(law, engine, SEED, policy, v)
        h = 1.0e-5
        a, b = [law.evaluate(engine, SEED, policy, v + i * h * d).cost for i in (1, 2)]
        assert (-3 * score.cost + 4 * a - b) / (2 * h) == pytest.approx(
            (g * d).sum(), abs=1.0e-7, rel=1.0e-6
        )


def test_response_rejects_impacts():
    t = FlightHistory(make_task("flight-bullet"), PATHS, simultaneous=True)
    law = NativeLaw(t, M)
    v = np.zeros(t.vshape)
    v[:, 2] = -0.65
    with (
        closing(make_engine(t.task)) as engine,
        pytest.raises(ArithmeticError, match="contact|Unverified"),
    ):
        response_gradient(law, engine, SEED, law.linear_feedback(), v)


def test_fixed_state_tie_is_not_a_smooth_feedback_branch():
    from oslqg_bench.lq.flight_feedback import _check_root_switches

    state = np.zeros(24)
    actions = np.array([[0.0, 0.0, 0.0, 0.0, 1.0, 0.0]])
    with pytest.raises(ArithmeticError, match="limits coincide"):
        _check_root_switches(state, actions)
    state[16] = 0.01
    _check_root_switches(state, actions)
