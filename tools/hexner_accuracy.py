"""Matched discrete reference trajectories for the Hexner accuracy experiment."""
import hashlib
import importlib.metadata
import json
from pathlib import Path

import numpy as np
import torch


def tracking_path(A, B, gains, x0, targets):
    states = [x0]
    controls = []
    for gain, target in zip(gains, targets, strict=True):
        action = gain @ (target - states[-1])
        controls.append(action)
        states.append(A @ states[-1] + B @ action)
    return np.stack(states), np.stack(controls)


def reference_path(game, gains, theta, switch, complete=False):
    steps = np.arange(game.cfg.K)
    prior_mean = float(game.default_prior() @ game.theta_vals)
    # P1 commits its first target-dependent control at `switch`. P2 observes
    # this control only after both players have moved. With public goals both
    # players instead know theta before their first move.
    informed = (steps >= switch) | complete
    public = (np.arange(game.cfg.K + 1) > switch) | complete
    mean1 = np.where(informed, theta, prior_mean)
    mean2 = np.where(public, theta, prior_mean)
    z = game.target_z.numpy()
    n = game.dx1
    start = game.default_initial_state().numpy()
    A = game.A.numpy()
    x1, u = tracking_path(A[:n, :n], game.B1.numpy()[:n], gains[0], start[:n], mean1[:, None] * z)
    x2, v = tracking_path(A[n:, n:], game.B2.numpy()[n:], gains[1], start[n:], mean2[:-1, None] * z)
    if np.any((u < game.cfg.u_min) | (u > game.cfg.u_max)) or np.any((v < game.cfg.v_min) | (v > game.cfg.v_max)):
        raise ValueError('A reference control exceeds the checkpoint bounds')
    belief = np.where(public[:, None], game.theta_vals.numpy() == theta, game.default_prior().numpy())
    return dict(x_traj=np.column_stack((x1, x2)), u_traj=u, v_traj=v, belief_traj=belief)


def cost(game, index, path):
    x, u, v = (path[k] for k in ('x_traj', 'u_traj', 'v_traj'))
    end = x[-1].astype(float)
    terminal = 0.5 * end @ game.Q[index].numpy() @ end + game.q[index].numpy() @ end + float(game.c[index])
    effort = np.sum((u @ game.R[index].numpy()) * u) - np.sum((v @ game.S[index].numpy()) * v)
    return float(terminal + 0.5 * game.cfg.tau * effort)


def run(root, out, threads):
    if threads is not None:
        torch.set_num_threads(threads)
    notebook = root / 'notebooks/hexner_2d_demo-discrete-adjoint.ipynb'
    cells = json.loads(notebook.read_text())['cells']
    ns = {'__name__': '__notebook__'}
    # Load the notebook's reference functions and its checkpoint. Evaluate the
    # reference on the decision grid stored in that checkpoint.
    def execute(index):
        exec(compile(''.join(cells[index]['source']), f'{notebook.name}:cell{index}', 'exec'), ns)

    for index in (2, 4, 6, 7, 8, 10, 11, 20):
        execute(index)
    game = ns['game']
    grid = np.arange(game.cfg.K + 1) * game.cfg.tau
    gt, ns['theta_vals'] = ns['compute_hexner_ground_truth_discrete'](
        T=game.cfg.T, K=game.cfg.K, dtype=ns['dtype'], device=ns['device'])
    np.testing.assert_allclose(gt.t_grid.numpy(), grid, atol=1e-7, rtol=0)
    np.testing.assert_array_equal(ns['theta_vals'].numpy(), game.theta_vals.numpy())
    execute(22)
    gains = [np.asarray(g, dtype=float) for g in (gt.K1_grid, gt.K2_grid)]
    goals = game.theta_vals.tolist()
    prior = game.default_prior().numpy()
    schedules = [[reference_path(game, gains, theta, step) for theta in goals] for step in range(len(grid))]
    costs = np.array([sum(prior[i] * cost(game, i, path) for i, path in enumerate(pair)) for pair in schedules])
    best = int(np.argmin(costs))
    distinct = (gt.u1_paths[goals[0]] != gt.u1_paths[goals[1]]).any(dim=1).numpy()
    notebook_step = int(np.flatnonzero(distinct)[0]) if distinct.any() else game.cfg.K
    arrays = dict(time=grid, theta=np.array(goals), prior=prior, switch_cost=costs)
    summary = dict(reference_family='discrete LQR tracking with one pooling-to-revealing switch, or pooling throughout',
                   best_first_informative_step=best, step_duration=game.cfg.tau,
                   notebook_first_informative_step=notebook_step, by_goal={})
    for i, theta in enumerate(goals):
        ro = ns['learned_rollouts'][theta]
        learned = {f: getattr(ro, f).detach().cpu().numpy() for f in ('x_traj', 'u_traj', 'v_traj', 'belief_traj')}
        matched = schedules[best][i]
        literal = schedules[notebook_step][i]
        complete = reference_path(game, gains, theta, 0, complete=True)
        # The notebook uses its prescribed switch for both players. Preserve its
        # literal arrays and verify the public-history adaptation preserves P1.
        for j in (1, 2):
            arrays[f'type{theta}_notebook_x{j}'] = getattr(gt, f'x{j}_paths')[theta].numpy()
            arrays[f'type{theta}_notebook_u{j}'] = getattr(gt, f'u{j}_paths')[theta].numpy()
        np.testing.assert_allclose(literal['x_traj'][:, :game.dx1], gt.x1_paths[theta], atol=2e-6, rtol=0)
        np.testing.assert_allclose(literal['u_traj'], gt.u1_paths[theta], atol=2e-6, rtol=0)
        p = learned['belief_traj']
        targets = (p[:-1] @ np.array(goals))[:, None] * game.target_z.numpy()
        expected_v = np.einsum('kij,kj->ki', gains[1], targets - learned['x_traj'][:-1, game.dx1:])
        np.testing.assert_allclose(learned['v_traj'], expected_v, atol=2e-6, rtol=0)
        for label, path in [('', learned), ('switch_', matched), ('notebook_public_', literal), ('complete_', complete)]:
            for field, value in path.items():
                arrays[f'type{theta}_{label}{field}'] = value
        delta = learned['x_traj'] - matched['x_traj']
        crosses = np.flatnonzero(p[:, i] >= .99)
        summary['by_goal'][str(theta)] = dict(
            learned_first_posterior_99_step=int(crosses[0]) if len(crosses) else None,
            max_position_error_p1=float(np.linalg.norm(delta[:, :2], axis=1).max()),
            max_position_error_p2=float(np.linalg.norm(delta[:, game.dx1:game.dx1+2], axis=1).max()),
            modal_path_cost=cost(game, i, learned), single_switch_cost=cost(game, i, matched),
            complete_information_value=cost(game, i, complete))
    checkpoint = Path(ns['CHECKPOINT_PATH'])
    metadata = dict(case='hexner', timing='simultaneous', notebook=notebook.name,
                    notebook_sha256=hashlib.sha256(notebook.read_bytes()).hexdigest(),
                    checkpoint=str(checkpoint.relative_to(root)), checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                    horizon=game.cfg.T, decisions=game.cfg.K, prior=prior.tolist(),
                    branch_selection='most probable branch given the true type',
                    completed_cells=[2, 4, 6, 7, 8, 10, 11, 20, 22], threads=torch.get_num_threads(),
                    versions={s: importlib.metadata.version(s) for s in ('torch', 'numpy', 'matplotlib')},
                    finished=True)
    np.savez_compressed(out / 'raw_arrays.npz', **arrays)
    (out / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    (out / 'run.json').write_text(json.dumps(metadata, indent=2) + '\n')
    return summary
