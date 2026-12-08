"""Check the released ten-step trajectories by a direct terminal-position solve."""
from pathlib import Path

import numpy as np
import pytest


DATA = Path(__file__).resolve().parents[1] / 'results/simultaneous/hexner/raw_arrays.npz'


def direct_solution(x0, goal, weights, start_y):
    # Unit horizon, zero initial velocity, and held acceleration for 0.1 s.
    # The terminal displacement from a_k is (10 - k - 1/2) * dt² * a_k.
    dt = .1
    terminal = (9.5 - np.arange(10)) * dt**2
    u = np.zeros((10, 2))
    cost = 0.
    for dim, start in enumerate([0, start_y]):
        h = terminal[start:]
        error = x0[dim] - goal[dim]
        if len(h):
            u[start:, dim] = np.linalg.solve(np.outer(h, h) + dt * weights[dim] * np.eye(len(h)), -h * error)
        cost += (error + terminal @ u[:, dim])**2 + dt * weights[dim] * (u[:, dim] @ u[:, dim])
    vel = np.vstack((np.zeros(2), np.cumsum(dt * u, axis=0)))
    pos = np.vstack((x0, x0 + np.cumsum(dt * vel[:-1] + .5 * dt**2 * u, axis=0)))
    return np.column_stack((pos, vel)), u, cost


@pytest.mark.parametrize('theta', [-1., 1.])
def test_hexner_against_direct_control_solve(theta):
    with np.load(DATA) as data:
        prefix = f'type{theta}_'
        np.testing.assert_allclose(data['time'], np.arange(11) * .1)
        # The uninformed player can use the goal one move after P1 separates.
        # In the complete-information game both can use it on move zero.
        costs = []
        for switch in range(11):
            _, _, j1 = direct_solution([-1., 0.], [0., theta], [.05, .025], switch)
            _, _, j2 = direct_solution([1., 0.], [0., theta], [.05, .1], min(switch + 1, 10))
            costs.append(j1 - j2)
        np.testing.assert_allclose(data['switch_cost'], costs, atol=1e-7, rtol=0)
        best = int(np.argmin(costs))
        for label, k1, k2 in [('complete_', 0, 0), ('switch_', best, best + 1)]:
            x1, u, _ = direct_solution([-1., 0.], [0., theta], [.05, .025], k1)
            x2, v, _ = direct_solution([1., 0.], [0., theta], [.05, .1], k2)
            for field, expected in [('x_traj', np.column_stack((x1, x2))), ('u_traj', u), ('v_traj', v)]:
                np.testing.assert_allclose(data[prefix + label + field], expected, atol=2e-6, rtol=0)
        x = data[prefix + 'x_traj']
        a = np.column_stack((data[prefix+'u_traj'], data[prefix+'v_traj']))
        pos = x[:, [0, 1, 4, 5]]
        vel = x[:, [2, 3, 6, 7]]
        np.testing.assert_allclose(np.diff(pos, axis=0), .1 * vel[:-1] + .005 * a, atol=2e-7, rtol=0)
        np.testing.assert_allclose(np.diff(vel, axis=0), .1 * a, atol=2e-7, rtol=0)
        np.testing.assert_array_equal(data[prefix+'v_traj'][:best+1], data[f'type{-theta}_v_traj'][:best+1])
        np.testing.assert_array_equal(data[prefix+'belief_traj'][:best+1], data[f'type{-theta}_belief_traj'][:best+1])
        assert data[prefix+'belief_traj'][best+1, int(theta > 0)] > .99
