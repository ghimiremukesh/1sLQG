"""Compare free-flight derivatives and native observations without changing the engine."""

import contextlib

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from oslqg_bench.engines import make_engine
from oslqg_bench.lq.flight_transition import transition
from oslqg_bench.tasks import make_task


def snapshot(engine):
    obs = engine.obs
    return np.c_[
        obs[:, :3],
        obs[:, 10:13],
        Rotation.from_quat(obs[:, 3:7]).as_rotvec(),
        obs[:, 13:16],
    ]


@pytest.fixture
def flight():
    pytest.importorskip("gym_pybullet_drones")
    pytest.importorskip("casadi")
    with contextlib.closing(make_engine(make_task("flight-bullet"))) as e:
        yield e


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_complete_free_flight(flight, seed):
    f = transition()
    rng = np.random.default_rng(seed)
    obs = flight.reset(seed, 0)
    x = np.c_[obs.reshape(2, 6), np.zeros((2, 6))]
    for _ in range(30):
        u = (
            rng.uniform(-1, 1, (2, 3))
            if seed
            else np.array([[0.2, 0.25, 0.1], [0.0, 0.3, 0.0]])
        )
        x = np.stack(
            [np.asarray(f(row, a)).ravel() for row, a in zip(x, u, strict=True)]
        )
        state, done, _ = flight.advance(*u)
        assert not done
        np.testing.assert_allclose(state, x[:, :6].ravel(), atol=1e-11, rtol=0.0)
        np.testing.assert_allclose(snapshot(flight), x, atol=1e-11, rtol=0.0)


def test_jacobian_on_public_history(flight):
    import casadi as ca

    f = transition()
    state = ca.SX.sym("state", 12)
    a = ca.SX.sym("command", 3)
    J = ca.Function(
        "derivative", [state, a], [ca.jacobian(f(state, a), ca.vertcat(state, a))]
    )
    rng = np.random.default_rng(163)
    U = rng.uniform(-0.8, 0.8, (30, 3))
    d = rng.normal(size=U.shape)
    x = np.r_[flight.reset(73, 0)[:6], np.zeros(6)]
    v = np.zeros(12)
    refs = []
    for u, du in zip(U, d, strict=True):
        A = np.asarray(J(x, u))
        v = A @ np.r_[v, du]
        refs.append(v)
        x = np.asarray(f(x, u)).ravel()

    def native(controls):
        flight.reset(73, 0)
        out = []
        for u in controls:
            _, done, _ = flight.advance(u, np.array([0.25, 0.15, 0]))
            assert not done
            out.append(snapshot(flight)[0])
        return np.array(out)

    eps = 1.0e-6
    FD = (native(U + eps * d) - native(U - eps * d)) / (2 * eps)
    np.testing.assert_allclose(refs, FD, rtol=2e-6, atol=1e-7)


def test_opponent_descent_preserves_terminal_time(flight):
    flight.reset(42, 0)
    heights = []
    for k in range(30):
        state, done, _ = flight.advance(
            np.zeros(3), np.array([0.0, 0.0, -1.0 if k < 15 else 1.0])
        )
        assert not done
        heights.append(state[8])
    assert min(heights) < 0.12 and heights[-1] > 0.12
