"""Compare the notebook's analytical trajectories with the Hexner checkpoint."""
import hashlib
import importlib.metadata
import json
from pathlib import Path

import numpy as np
import torch
from hexner_reference import simultaneous_path, simultaneous_reveal_step


def tracking_path(A, B, gains, x0, targets):
    states = [x0]
    controls = []
    for gain, target in zip(gains, targets, strict=True):
        action = gain @ (target - states[-1])
        controls.append(action)
        states.append(A @ states[-1] + B @ action)
    return np.stack(states), np.stack(controls)


def complete_information_path(game, gains, theta):
    targets = np.tile(theta * game.target_z.numpy(), (game.cfg.K, 1))
    n = game.dx1
    start = game.default_initial_state().numpy()
    A = game.A.numpy()
    x1, u = tracking_path(A[:n, :n], game.B1.numpy()[:n], gains[0], start[:n], targets)
    x2, v = tracking_path(A[n:, n:], game.B2.numpy()[n:], gains[1], start[n:], targets)
    if np.any((u < game.cfg.u_min) | (u > game.cfg.u_max)) or np.any((v < game.cfg.v_min) | (v > game.cfg.v_max)):
        raise ValueError('A reference control exceeds the checkpoint bounds')
    belief = np.tile((game.theta_vals.numpy() == theta).astype(float), (game.cfg.K + 1, 1))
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
    def execute(index):
        exec(compile(''.join(cells[index]['source']), f'{notebook.name}:cell{index}', 'exec'), ns)

    setup_cells = (2, 4, 6, 7, 8, 10, 11, 20)
    for index in setup_cells:
        execute(index)
    game = ns['game']
    grid = np.arange(game.cfg.K + 1) * game.cfg.tau
    # Run the same discrete solution cell as the adjoint notebook (T=1, K=100).
    ns.update(T=game.cfg.T, K=100)
    execute(14)
    gt = ns['gt_discrete']
    analytical_time = gt.t_grid.numpy()
    analytical_dt = ns['T'] / ns['K']
    shared = np.rint(grid / analytical_dt).astype(int)
    np.testing.assert_allclose(analytical_time[shared], grid, atol=1e-7, rtol=0)
    np.testing.assert_array_equal(ns['theta_vals_discrete'].numpy(), game.theta_vals.numpy())
    ns['theta_vals'] = ns['theta_vals_discrete']
    execute(22)
    # P2's public feedback and the public-goal game use the checkpoint's moves.
    decision_grid_lqr, _ = ns['compute_hexner_ground_truth_discrete'](
        T=game.cfg.T, K=game.cfg.K, dtype=ns['dtype'], device=ns['device'])
    gains = [np.asarray(g, dtype=float) for g in (decision_grid_lqr.K1_grid, decision_grid_lqr.K2_grid)]
    goals = game.theta_vals.tolist()
    prior = game.default_prior().numpy()
    distinct = (gt.u1_paths[goals[0]] != gt.u1_paths[goals[1]]).any(dim=1).numpy()
    notebook_step = int(np.flatnonzero(distinct)[0]) if distinct.any() else None
    arrays = dict(time=grid, analytical_time=analytical_time, analytical_indices_at_rollout_times=shared,
                  theta=np.array(goals), prior=prior)
    effort = np.stack([np.diag(matrix[0].numpy()).astype(float) / 2 for matrix in (game.R, game.S)])
    reveal = simultaneous_reveal_step(grid, effort[:, 1])
    summary = dict(analytical_solution='simultaneous', step_duration=game.cfg.tau,
                   analytical_first_revealing_step=reveal, analytical_first_p2_response_step=reveal+1,
                   notebook_critical_time=float(gt.tr), notebook_step_duration=analytical_dt,
                   notebook_first_informative_step=notebook_step, by_goal={})
    for i, theta in enumerate(goals):
        ro = ns['learned_rollouts'][theta]
        learned = {f: getattr(ro, f).detach().cpu().numpy() for f in ('x_traj', 'u_traj', 'v_traj', 'belief_traj')}
        complete = complete_information_path(game, gains, theta)
        reference = simultaneous_path(grid, game.default_initial_state().numpy(), theta, effort)
        for field, lower, upper in (('u_traj', game.cfg.u_min, game.cfg.u_max),
                                    ('v_traj', game.cfg.v_min, game.cfg.v_max)):
            if np.any((reference[field] < lower) | (reference[field] > upper)):
                raise ValueError('The analytical solution exceeds the control bounds')
        # Cell 27 of the notebook plots these two state arrays directly.
        for j in (1, 2):
            arrays[f'type{theta}_notebook_x{j}'] = getattr(gt, f'x{j}_paths')[theta].numpy()
            arrays[f'type{theta}_notebook_u{j}'] = getattr(gt, f'u{j}_paths')[theta].numpy()
        p = learned['belief_traj']
        targets = (p[:-1] @ np.array(goals))[:, None] * game.target_z.numpy()
        expected_v = np.einsum('kij,kj->ki', gains[1], targets - learned['x_traj'][:-1, game.dx1:])
        np.testing.assert_allclose(learned['v_traj'], expected_v, atol=2e-6, rtol=0)
        for label, path in [('', learned), ('complete_', complete), ('analytical_', reference)]:
            for field, value in path.items():
                arrays[f'type{theta}_{label}{field}'] = value
        delta = learned['x_traj'].astype(float) - reference['x_traj']
        crosses = np.flatnonzero(p[:, i] >= .99)
        summary['by_goal'][str(theta)] = dict(
            learned_first_posterior_99_step=int(crosses[0]) if len(crosses) else None,
            max_position_error_p1=float(np.linalg.norm(delta[:, :2], axis=1).max()),
            max_position_error_p2=float(np.linalg.norm(delta[:, game.dx1:game.dx1+2], axis=1).max()),
            modal_path_cost=cost(game, i, learned),
            complete_information_value=cost(game, i, complete))
    checkpoint = Path(ns['CHECKPOINT_PATH'])
    metadata = dict(case='hexner', timing='simultaneous', notebook=notebook.name,
                    notebook_sha256=hashlib.sha256(notebook.read_bytes()).hexdigest(),
                    checkpoint=str(checkpoint.relative_to(root)), checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                    horizon=game.cfg.T, decisions=game.cfg.K, analytical_steps=game.cfg.K,
                    notebook_reference_steps=ns['K'], notebook_reference_timing='same-step response',
                    complete_information_decisions=game.cfg.K, prior=prior.tolist(),
                    branch_selection='most probable branch given the true type',
                    completed_cells=[*setup_cells, 14, 22], threads=torch.get_num_threads(),
                    versions={s: importlib.metadata.version(s) for s in ('torch', 'numpy', 'matplotlib')},
                    finished=True)
    np.savez_compressed(out / 'raw_arrays.npz', **arrays)
    (out / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    (out / 'run.json').write_text(json.dumps(metadata, indent=2) + '\n')
    return summary
