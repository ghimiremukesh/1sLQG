"""Conditional paths and changes in belief in the ten-move landing game."""

from dataclasses import dataclass

import numpy as np
import torch

from oslqg_bench.lq.primal_response import _encoded_offsets, fixed_tree

from .drone_landing import DroneLanding
from .landing_match import ordered_controls
from .p1_homing import probabilities


@dataclass(frozen=True)
class LandingOpenings:
    """The physical opening order is down, then right, regardless of tree labels."""

    probability: np.ndarray  # [site, opening]
    paths: np.ndarray  # conditional mean P1 state [site, opening, time, coordinate]
    reduction: np.ndarray  # fraction of prior variance removed [opening, time]


@torch.no_grad()
def landing_openings(logits):
    """Average over all continuations of each possible first acceleration.

    The two opening groups start with the same reference variance (1/4).
    For paths we additionally condition on the true site. For beliefs we
    retain the joint mass of both sites at every public history.
    """
    game = DroneLanding()
    x, prior = game.default_initial_state(), game.default_prior()
    steps = game.cfg.K
    alpha = probabilities(logits, steps)
    _, _, solution = fixed_tree(game, alpha, prior)
    solution.kappa_u[:] = _encoded_offsets(game, solution, x, 1e-3)
    actions = ordered_controls(game, solution)[:, :, :3]
    if not torch.all((actions[:, 0] - actions[:, 1]).norm(dim=-1) > 1e-3):
        raise ValueError("An observed action must identify its branch")

    # A seed may swap the two root labels. Name them by the dominant
    # horizontal acceleration in the top view, never by the hidden site.
    first = actions[0, :, :2]
    order = first[:, 0].argsort()
    down, right = first[order]
    if not (-down[1] > down[0].abs() and right[0] > right[1].abs()):
        raise ValueError("Expected downward and rightward openings")
    probability = alpha[0, 0][:, order]

    # The drones have independent dynamics. The feedback law for P1 in
    # this game is independent of P2's state, so the same P1 paths apply
    # under either observation rule.
    if any(gain[..., 6:].count_nonzero() for gain in solution.K_u):
        raise ValueError("P1's path depends on the opponent")
    states = x[None, :6]
    joint = prior[None]
    paths = [states.expand(2, 2, -1)]
    reduction = [x.new_zeros(2)]
    for k in range(steps):
        n = len(states)
        u = actions[n - 1 : 2 * n - 1].flatten(0, 1)
        states = (states @ game.A[:6, :6].T).repeat_interleave(2, 0) + u @ game.B1[:6].T
        joint = (joint[:, :, None] * alpha[k, :n]).transpose(1, 2).flatten(0, 1)

        # Breadth-first ordering puts each root child's descendants in
        # one contiguous half of the level. Each row still retains both sites.
        mass = joint.reshape(2, n, 2)[order]
        points = states.reshape(2, n, 6)[order]
        totals = mass.sum(1)
        torch.testing.assert_close(totals, probability.T * prior, rtol=0, atol=1e-12)
        if torch.any(totals <= 0):
            raise ValueError("A missing site and opening pair has no conditional mean")
        paths.append(torch.einsum("ohi,ohd->iod", mass / totals[:, None], points))

        public = mass.sum(2)
        if torch.any(public <= 0):
            raise ValueError("Expected positive history mass in the learned tree")
        # At a history of mass m, m Var(1_B | history) = mass_A mass_B / m.
        variance = (mass.prod(2) / public).sum(1) / public.sum(1)
        reduction.append(1 - variance / prior.prod())

    return LandingOpenings(
        probability.numpy(),
        torch.stack(paths, dim=2).numpy(),
        torch.stack(reduction, dim=1).numpy(),
    )
