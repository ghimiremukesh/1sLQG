"""Check the released ten-step trajectories by a direct terminal-position solve."""
import json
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
        for j, (initial, weights) in enumerate([([-1., 0.], [.05, .025]), ([1., 0.], [.05, .1])], 1):
            # The notebook's `t_k <= tr` keeps both targets at the midpoint
            # up to and including move 5. The public-goal game tracks it from move 0.
            x_ref, a_ref, _ = direct_solution(initial, [0., theta], weights, start_y=6)
            np.testing.assert_allclose(data[f'{prefix}notebook_x{j}'], x_ref, atol=2e-6, rtol=0)
            np.testing.assert_allclose(data[f'{prefix}notebook_u{j}'], a_ref, atol=2e-6, rtol=0)
            x_full, a_full, _ = direct_solution(initial, [0., theta], weights, start_y=0)
            start = (j - 1) * 4
            np.testing.assert_allclose(data[prefix+'complete_x_traj'][:, start:start+4], x_full, atol=2e-6, rtol=0)
            field = 'u_traj' if j == 1 else 'v_traj'
            np.testing.assert_allclose(data[prefix+'complete_'+field], a_full, atol=2e-6, rtol=0)
            delta = data[prefix+'x_traj'][:, start:start+2].astype(float) - data[f'{prefix}notebook_x{j}'][:, :2]
            metrics = json.loads(DATA.with_name('summary.json').read_text())['by_goal'][str(theta)]
            assert metrics[f'max_position_error_p{j}'] == pytest.approx(np.linalg.norm(delta, axis=1).max())
        x = data[prefix + 'x_traj']
        a = np.column_stack((data[prefix+'u_traj'], data[prefix+'v_traj']))
        pos = x[:, [0, 1, 4, 5]]
        vel = x[:, [2, 3, 6, 7]]
        np.testing.assert_allclose(np.diff(pos, axis=0), .1 * vel[:-1] + .005 * a, atol=2e-7, rtol=0)
        np.testing.assert_allclose(np.diff(vel, axis=0), .1 * a, atol=2e-7, rtol=0)
        np.testing.assert_array_equal(data[prefix+'v_traj'][:6], data[f'type{-theta}_v_traj'][:6])
        np.testing.assert_array_equal(data[prefix+'belief_traj'][:6], data[f'type{-theta}_belief_traj'][:6])
        assert data[prefix+'belief_traj'][6, int(theta > 0)] > .99
