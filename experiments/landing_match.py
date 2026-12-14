"""Matched nominal landing comparison on all 1,024 terminal histories.

Run each arm in a fresh process. P1 and P2 are independent trackers. Thus for
fixed probabilities their ordered-game equilibrium paths can be represented
by one open-loop command per edge. The direct baseline optimizes both sets
of commands and the logits by simultaneous Adam descent/ascent.
"""

import argparse
import json
import resource
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from oslqg_bench.lq.primal_response import (
    _affine_response, _encoded_offsets, best_response, fixed_tree,
)
from .drone_landing import DroneLanding
from .hexner_pair import rollout, running, terminal
from .p1_homing import initial_logits, probabilities

LOWER = -0.52185453018
UPPER = -0.52185452096


def ordered_controls(g, sol):
    x = g.default_initial_state()[None]
    controls = []
    for ku, bu, kv, bv in zip(sol.K_u, sol.kappa_u, sol.K_v, sol.kappa_v, strict=True):
        u = (ku @ x[:, None, :, None]).squeeze(-1) + bu
        v = (kv @ x[:, None, :, None]).squeeze(-1) + bv
        controls.append(torch.cat([u, v], -1))
        x = ((x @ g.A.T)[:, None] + u @ g.B1.T + v @ g.B2.T).flatten(0, 1)
    return torch.cat(controls)


def direct(g, z, commands):
    """Primal expected cost. P2 sees the edge, never the private type."""
    weights = z.softmax(-1)
    x = g.default_initial_state()[None]
    mass = g.default_prior()[None]
    value = x.new_zeros(())
    for k in range(g.cfg.K):
        level = slice(2**k - 1, 2**(k + 1) - 1)
        mass = (mass[:, :, None] * weights[level]).transpose(1, 2).flatten(0, 1)
        u, v = commands[level].flatten(0, 1).chunk(2, dim=-1)
        x = (x @ g.A.T).repeat_interleave(2, 0) + u @ g.B1.T + v @ g.B2.T
        value = value + mass.sum(1) @ running(g, u, v)
    return value + (mass * terminal(g, x)).sum()


@torch.no_grad()
def score(g, z, commands=None, *, delta=1e-3):
    """Freeze P1, encode siblings, and solve P2 anew with one action per parent."""
    x, p = g.default_initial_state(), g.default_prior()
    a = probabilities(z, g.cfg.K)
    if commands is None:
        response = best_response(g, a, x, p, delta)
    else:
        tree, costs, sol = fixed_tree(g, a, p)
        # Replace all informed controls. No P2 training command enters scoring.
        for k in range(g.cfg.K):
            sol.K_u[k].zero_()
            sol.kappa_u[k] = commands[2**k - 1:2**(k+1) - 1, :, :3]
        offsets = _encoded_offsets(g, sol, x, delta)
        response = _affine_response(g, x, tree, costs, sol, offsets)
    value = rollout(g, a, response, x, p).item()
    np.testing.assert_allclose(value, response.value, atol=1e-10, rtol=0)
    if value < LOWER - 1e-9:
        raise ValueError("Response violates the certified security floor")
    return dict(B=value, gap_lower=value-UPPER, gap_upper=value-LOWER)


def fixed_signals(g):
    # Both types choose the same deterministic label after the opening.
    z = g.A.new_full((2**g.cfg.K - 1, 2, 2), -torch.inf)
    z[:, :, 0] = 0
    pooling = score(g, z)
    z[0, 1] = z[0, 1].flip(0)
    return dict(pooling=pooling, immediate=score(g, z))


def train(arm, seed, updates, seconds, output, lr=0.03):
    torch.set_num_threads(1)
    g = DroneLanding()
    z = initial_logits(g, seed, False)
    x, p = g.default_initial_state(), g.default_prior()
    a = probabilities(z, g.cfg.K)
    _, _, sol = fixed_tree(g, a, p)
    warm = ordered_controls(g, sol)
    torch.testing.assert_close(direct(g, z, warm), sol.value_at_root(x), atol=1e-10, rtol=0)
    params = [z.requires_grad_()]
    commands = None
    if arm == 'joint':
        commands = warm.requires_grad_()
        params.append(commands)
    opt = torch.optim.Adam([{"params": [q], "lr": 0.03 if i == 0 else lr}
                            for i, q in enumerate(params)])
    times = [0.]
    snapshots = {}

    def save(step):
        snapshots[step] = [q.detach().clone() for q in params]

    save(0)
    step = 0
    limits = [seconds * f for f in (0.25, 0.5, 0.75, 1.)]
    milestones = []
    while step < updates or len(milestones) < len(limits):
        start = perf_counter()
        opt.zero_grad(set_to_none=True)
        if commands is None:
            _, _, sol = fixed_tree(g, probabilities(z, g.cfg.K), p)
            loss = sol.value_at_root(x)
        else:
            loss = direct(g, z, commands)
        loss.backward()
        if commands is not None:
            commands.grad[..., 3:].neg_()
        opt.step()
        elapsed = times[-1] + perf_counter() - start
        times.append(elapsed)
        step += 1
        if step <= updates and (step % 100 == 0 or step == updates):
            save(step)
        while len(milestones) < len(limits) and elapsed >= limits[len(milestones)]:
            milestones.append(step)
            save(step)
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    rows = []
    for j, args in snapshots.items():
        opening = args[0][0].softmax(-1).tolist()
        rows.append(dict(step=j, seconds=times[j], opening=opening, **score(g, *args)))
    doc = dict(arm=arm, seed=seed, logit_lr=0.03, command_lr=lr if commands is not None else None, updates=updates, limits=limits,
               milestones=milestones, variables=sum(q.numel() for q in params),
               peak_mib=rss / (2**20 if sys.platform == 'darwin' else 1024),
               fixed=fixed_signals(g), rows=rows)
    output.mkdir(exist_ok=True, parents=True)
    stem = output / f"{arm}-{seed}"
    np.savez_compressed(stem.with_suffix('.npz'), steps=list(snapshots),
                        **{f'param{i}': torch.stack([v[i] for v in snapshots.values()]).numpy()
                           for i in range(len(params))})
    stem.with_suffix('.json').write_text(json.dumps(doc, indent=2, allow_nan=False)+'\n')
    print(arm, seed, rows[-1], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('arm', choices=['joint', 'riccati'])
    parser.add_argument('seed', type=int)
    parser.add_argument('output', type=Path)
    parser.add_argument('--updates', type=int, default=2000)
    parser.add_argument('--seconds', type=float, default=20.)
    parser.add_argument('--lr', type=float, default=0.03)
    train(**vars(parser.parse_args()))
