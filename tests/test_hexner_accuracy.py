"""Check the analytical and checkpoint grids by direct terminal-position solves."""
import json
from pathlib import Path

import numpy as np
import pytest


DATA = Path(__file__).resolve().parents[1] / 'results/simultaneous/hexner/raw_arrays.npz'


def direct_solution(x0, goal, weights, steps, start_y):
    # The terminal displacement from held acceleration a_k is (N - k - 1/2) * dt² * a_k.
    dt = 1. / steps
    terminal = (steps - .5 - np.arange(steps)) * dt**2
    u = np.zeros((steps, 2))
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
        np.testing.assert_allclose(data['analytical_time'], np.arange(101) * .01, atol=1e-7, rtol=0)
        shared = data['analytical_indices_at_rollout_times']
        np.testing.assert_array_equal(shared, np.arange(0, 101, 10))
        np.testing.assert_allclose(data['analytical_time'][shared], data['time'], atol=1e-7, rtol=0)
        # Independently minimize the dense quadratic at each candidate release step.
        candidates = []
        for step in range(11):
            *_, c1 = direct_solution([-1., 0.], [0., theta], [.05, .025], 10, step)
            *_, c2 = direct_solution([1., 0.], [0., theta], [.05, .1], 10, min(step + 1, 10))
            candidates.append(c1 - c2)
        s = int(np.argmin(candidates))
        report = json.loads(DATA.with_name('summary.json').read_text())
        assert report['analytical_first_revealing_step'] == s == 5
        assert report['analytical_first_p2_response_step'] == s + 1
        metrics = report['by_goal'][str(theta)]
        for j, (initial, weights) in enumerate([([-1., 0.], [.05, .025]), ([1., 0.], [.05, .1])], 1):
            x_ref, a_ref, _ = direct_solution(initial, [0., theta], weights, steps=100, start_y=51)
            np.testing.assert_allclose(data[f'{prefix}notebook_x{j}'], x_ref, atol=2e-6, rtol=0)
            np.testing.assert_allclose(data[f'{prefix}notebook_u{j}'], a_ref, atol=2e-6, rtol=0)
            x_full, a_full, _ = direct_solution(initial, [0., theta], weights, steps=10, start_y=0)
            start = (j - 1) * 4
            np.testing.assert_allclose(data[prefix+'complete_x_traj'][:, start:start+4], x_full, atol=2e-6, rtol=0)
            field = 'u_traj' if j == 1 else 'v_traj'
            np.testing.assert_allclose(data[prefix+'complete_'+field], a_full, atol=2e-6, rtol=0)
            ref, acc, _ = direct_solution(initial, [0., theta], weights, steps=10, start_y=s+j-1)
            analytical = data[prefix+'analytical_x_traj'][:, start:start+4]
            np.testing.assert_allclose(analytical, ref, rtol=0, atol=1e-7)
            np.testing.assert_allclose(data[prefix+'analytical_'+field], acc, rtol=0, atol=1e-7)
            delta = data[prefix+'x_traj'][:, start:start+2].astype(float) - analytical[:, :2]
            assert metrics[f'max_position_error_p{j}'] == pytest.approx(np.linalg.norm(delta, axis=1).max())
            assert metrics[f'max_position_error_p{j}'] < 2e-5
        x = data[prefix + 'x_traj']
        a = np.column_stack((data[prefix+'u_traj'], data[prefix+'v_traj']))
        pos = x[:, [0, 1, 4, 5]]
        vel = x[:, [2, 3, 6, 7]]
        np.testing.assert_allclose(np.diff(pos, axis=0), .1 * vel[:-1] + .005 * a, atol=2e-7, rtol=0)
        np.testing.assert_allclose(np.diff(vel, axis=0), .1 * a, atol=2e-7, rtol=0)
        np.testing.assert_array_equal(data[prefix+'v_traj'][:6], data[f'type{-theta}_v_traj'][:6])
        np.testing.assert_array_equal(data[prefix+'belief_traj'][:6], data[f'type{-theta}_belief_traj'][:6])
        assert data[prefix+'belief_traj'][6, int(theta > 0)] > .99


def test_hexner_cost_convention_and_simultaneous_value():
    """Compare the solver's half-quadratic payoff with the notebook norms."""
    from experiments.lq_audit import hexner

    game = hexner(10)
    np.testing.assert_allclose(game.R.numpy() / 2, [np.diag([.05, .025])] * 2)
    np.testing.assert_allclose(game.S.numpy() / 2, [np.diag([.05, .1])] * 2)
    with np.load(DATA) as data:
        for i, theta in enumerate([-1., 1.]):
            base = f'type{theta}_analytical_'
            u, v = data[base + 'u_traj'], data[base + 'v_traj']
            x = game.default_initial_state().numpy()
            running = 0.
            for a, b in zip(u, v, strict=True):
                running += game.cfg.tau * (a @ game.R[i].numpy() @ a -
                                           b @ game.S[i].numpy() @ b) / 2
                x = game.A.numpy() @ x + game.B1.numpy() @ a + game.B2.numpy() @ b
            np.testing.assert_allclose(x, data[base + 'x_traj'][-1], atol=1e-13)
            terminal = (x @ game.Q[i].numpy() @ x / 2
                        + x @ game.q[i].numpy() + game.c[i].item())
            assert running + terminal == pytest.approx(-2880 / 6413, abs=1e-12)
