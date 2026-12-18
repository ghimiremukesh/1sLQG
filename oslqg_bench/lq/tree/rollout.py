# tree/rollout.py
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

import torch

from oslqg_bench.lq.core.types import Tensor
from oslqg_bench.lq.core.action_spaces import BoxActionSpace
from oslqg_bench.lq.games.base_lq_game import BaseLQGame
from oslqg_bench.lq.tree.belief_tree import BeliefTree
from oslqg_bench.lq.tree.indexing import FullIaryTreeIndexer
from oslqg_bench.lq.tree.riccati_tree import RiccatiSolution


@dataclass
class RolloutResult:
    """
    Container for a single simulated trajectory on the tree.

    Attributes
    ----------
    x_traj:
        Tensor of shape (K+1, dx) with states x_0, ..., x_K.
    u_traj:
        Tensor of shape (K, du) with P1 controls.
    v_traj:
        Tensor of shape (K, dv) with P2 controls.
    belief_traj:
        Tensor of shape (K+1, I) with public beliefs p_0, ..., p_K.
    proto_indices:
        Long tensor of shape (K,) with the chosen prototype index a_k
        at each depth k.
    """

    x_traj: Tensor
    u_traj: Tensor
    v_traj: Tensor
    belief_traj: Tensor
    proto_indices: torch.LongTensor


class PublicTreeHistory:
    """Pool tree nodes consistent with the controls P2 has actually observed."""

    def __init__(self, tree: BeliefTree):
        prior = tree.beliefs[0][0]
        self.tree = tree
        self.nodes = torch.zeros(1, dtype=torch.long, device=prior.device)
        self.weights = prior.new_ones(1)

    def controls(self, k, state, solution, action_space=None):
        """Compute a public P2 control before selecting P1's private branch.

        This benchmark opponent averages the primal branch replies using
        their predictive probabilities. It is a feasible simultaneous policy.
        """
        nodes = self.nodes
        self.mass = self.weights[:, None] * self.tree.lambda_edge[k][nodes]
        self.commands = solution.K_u[k][nodes] @ state + solution.kappa_u[k][nodes]
        replies = solution.K_v[k][nodes] @ state + solution.kappa_v[k][nodes]
        if action_space is not None:
            self.commands = action_space.clip_u(self.commands)
            replies = action_space.clip_v(replies)
        return (self.mass[..., None] * replies).sum(dim=(0, 1)) / self.mass.sum()

    def observe(self, k, node, action):
        """Publish the executed control, marginalizing coincident branches."""
        actual = (self.nodes == node).nonzero().item()
        command = self.commands[actual, action]
        matches = (self.commands == command).all(dim=-1) & (self.mass > 0)
        parent, branch = matches.nonzero(as_tuple=True)
        self.weights = self.mass[parent, branch]
        self.weights = self.weights / self.weights.sum()
        self.nodes = self.nodes[parent] * self.tree.indexer.I + branch
        belief = self.weights @ self.tree.beliefs[k + 1][self.nodes]
        return command, belief


def rollout_trajectory(
    game: BaseLQGame,
    indexer: FullIaryTreeIndexer,
    belief_tree: BeliefTree,
    riccati_sol: RiccatiSolution,
    alpha: Tensor,
    x0: Tensor,
    type_index: int,
    action_space: Optional[BoxActionSpace] = None,
    sample_actions: bool = False,
    generator: Optional[torch.Generator] = None,
) -> RolloutResult:
    """
    Roll out a single trajectory under the current α and feedback prototypes.

    Parameters
    ----------
    game:
        LQ game instance.
    indexer:
        Tree indexer (should match the one used for belief_tree / α).
    belief_tree:
        BeliefTree containing p_{k,ω}. The rollout path follows the
        same indexing, i.e., node (k, node_idx) and its children.
    riccati_sol:
        RiccatiSolution providing feedback gains K_u, kappa_u, K_v,
        kappa_v on each edge.
    alpha:
        Tensor of shape (K, max_nodes, I, width) with belief-splitting
        parameters α_{k,ω,i}^a (already softmax-normalized in the
        α-parameter module).
    x0:
        Initial state x0 ∈ R^{dx}.
    type_index:
        Realized payoff type i ∈ {0, ..., I-1} for P1.
    action_space:
        Optional BoxActionSpace; if provided, controls are clipped
        into the feasible box before applying the dynamics.
    sample_actions:
        If True, sample P1's prototype a_k at each node according to
        α_{k,ω,type}^·. If False, use argmax for a deterministic path.
    generator:
        Optional torch.Generator used for sampling.

    Returns
    -------
    RolloutResult
        State, control, belief, and prototype index trajectories.
    """
    K = indexer.K
    I = game.I
    width = indexer.I

    dx = game.dx
    du = game.du
    dv = game.dv

    device = game.device_resolved
    dtype = game.dtype

    if x0.shape != (dx,):
        raise ValueError(f"rollout_trajectory: x0 must have shape ({dx},), got {tuple(x0.shape)}")
    if not (0 <= type_index < I):
        raise ValueError(f"rollout_trajectory: type_index={type_index} out of range [0, {I})")

    max_nodes = indexer.max_nodes_per_depth
    if alpha.shape != (K, max_nodes, I, width):
        raise ValueError(
            "rollout_trajectory: alpha shape mismatch, expected "
            f"({K}, {max_nodes}, {I}, {width}), got {tuple(alpha.shape)}"
        )

    x_traj = torch.empty(K + 1, dx, device=device, dtype=dtype)
    u_traj = torch.empty(K, du, device=device, dtype=dtype)
    v_traj = torch.empty(K, dv, device=device, dtype=dtype)
    belief_traj = torch.empty(K + 1, I, device=device, dtype=dtype)
    proto_indices = torch.empty(K, dtype=torch.long, device=device)

    # Initial conditions at root
    x = x0.to(device=device, dtype=dtype)
    node_idx = 0  # root at depth 0
    belief = belief_tree.beliefs[0][node_idx]

    public = PublicTreeHistory(belief_tree)
    x_traj[0] = x
    belief_traj[0] = belief

    for k in range(K):
        num_nodes_k = indexer.node_count(k)
        if node_idx >= num_nodes_k:
            raise RuntimeError(
                f"rollout_trajectory: node_idx={node_idx} out of range at depth {k} "
                f"(num_nodes_k={num_nodes_k})"
            )

        v = public.controls(k, x, riccati_sol, action_space)

        # P1 prototype selection for this type
        alpha_row = alpha[k, node_idx, type_index]  # (width,)
        if sample_actions:
            # Sample according to α_{k,ω,type}^a
            a = torch.multinomial(alpha_row, 1, generator=generator).squeeze(0)
        else:
            # Deterministic choice: argmax over prototypes
            a = torch.argmax(alpha_row)

        a_int = int(a.item())
        proto_indices[k] = a

        u, belief = public.observe(k, node_idx, a_int)

        u_traj[k] = u
        v_traj[k] = v

        # State update
        x = game.step_dynamics(x, u, v)
        x_traj[k + 1] = x

        # P1 retains its private branch. P2 observes the applied control.
        child_idx = indexer.child_index(k, node_idx, a_int)
        belief_traj[k + 1] = belief

        # Move to next node
        node_idx = child_idx

    return RolloutResult(
        x_traj=x_traj,
        u_traj=u_traj,
        v_traj=v_traj,
        belief_traj=belief_traj,
        proto_indices=proto_indices,
    )