import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]


def test_original_files_and_checkpoints_match_manifest():
    manifest = json.loads((ROOT / 'docs/hexner-sources.json').read_text())
    for entry in manifest['files']:
        assert hashlib.sha256((ROOT / entry['destination']).read_bytes()).hexdigest() == entry['sha256'], entry['source']


@pytest.fixture(scope='module')
def notebook():
    # Execute the original notebook setup and function definitions, without the trial loop.
    path = ROOT / 'notebooks/noisy_obs_hexner_mod_amortized-backup_trace_term.ipynb'
    cells = json.loads(path.read_text())['cells']
    ns = {'__name__': '__notebook_test__'}
    for i in range(1, 7):
        exec(compile(''.join(cells[i]['source']), f'{path.name}:cell{i}', 'exec'), ns)
    return ns


def test_original_noise_enters_dynamics_and_future_control(notebook):
    ns = notebook
    game = ns['game']
    context = ns['scenarios'][0]
    with torch.no_grad():
        alpha = ns['model'].single_alpha(x0=context['x0'], p0=context['prior'])
    common = dict(game=game, alpha_full=alpha, indexer=ns['indexer'], action_space=None,
                  x0=context['x0'], p0=context['prior'], type_index=1, seed=123,
                  dyn_noise_mask=ns['make_dynamics_noise_mask'](game, 'p2_vel_only'))
    nominal = ns['rollout_no_resolve_with_dyn_noise'](**common, dyn_noise_std=0.)
    noisy = ns['rollout_no_resolve_with_dyn_noise'](**common, dyn_noise_std=.5)
    again = ns['rollout_no_resolve_with_dyn_noise'](**common, dyn_noise_std=.5)
    for k in range(game.cfg.K):
        expected = game.step_dynamics(noisy['x_traj'][k], noisy['u_traj'][k], noisy['v_traj'][k])
        torch.testing.assert_close(noisy['x_traj'][k+1], expected + noisy['w_traj'][k])
    torch.testing.assert_close(noisy['x_traj'], again['x_traj'], rtol=0, atol=0)
    assert torch.count_nonzero(noisy['w_traj'][:, :6]) == 0
    assert not torch.allclose(noisy['x_traj'][2:, 4:6], nominal['x_traj'][2:, 4:6])
    assert not torch.allclose(noisy['v_traj'][1:], nominal['v_traj'][1:])


def test_original_replanning_pairs_disturbances_and_has_nine_solves(notebook):
    ns = notebook
    game = ns['game']; ctx = ns['scenarios'][0]
    with torch.no_grad():
        alpha = ns['model'].single_alpha(x0=ctx['x0'], p0=ctx['prior'])
    common = dict(game=game, alpha_full=alpha, action_space=None, x0=ctx['x0'],
                  p0=ctx['prior'], type_index=1, seed=123, dyn_noise_std=.5,
                  dyn_noise_mask=ns['make_dynamics_noise_mask'](game, 'p2_vel_only'))
    offline = ns['rollout_no_resolve_with_dyn_noise'](**common, indexer=ns['indexer'])
    online = ns['rollout_resolve_with_dyn_noise'](**common, indexer_full=ns['indexer'], online_alpha_iters=1)
    assert online['num_replans'] == game.cfg.K - 1 == 9
    torch.testing.assert_close(offline['w_traj'], online['w_traj'], rtol=0, atol=0)
    assert len(online['adaptation_diag']) == 9


def test_original_adjoint_matches_autograd(notebook):
    from oslqg_bench.lq.outer_opt.amortized_alpha import primal_objective_from_alpha
    from oslqg_bench.lq.outer_opt.amortized_alpha_adjoint import primal_objective_from_alpha_adjoint
    from oslqg_bench.lq.tree.indexing import FullIaryTreeIndexer
    ns = notebook
    idx = FullIaryTreeIndexer(I=2, K=3)
    z = torch.randn(3, idx.max_nodes_per_depth, 2, 2, generator=torch.Generator().manual_seed(321), requires_grad=True)
    kwargs = dict(game=ns['game'], indexer=idx, x0=ns['scenarios'][0]['x0'], p0=ns['scenarios'][0]['prior'])
    v1 = primal_objective_from_alpha(alpha=z.softmax(-1), **kwargs)
    g1, = torch.autograd.grad(v1, z)
    v2 = primal_objective_from_alpha_adjoint(alpha=z.softmax(-1), **kwargs)
    g2, = torch.autograd.grad(v2, z)
    torch.testing.assert_close(v1, v2, rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(g1, g2, rtol=2e-3, atol=2e-5)
