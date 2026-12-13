"""Finite public trees for the Riccati policy and two numerical comparators."""

from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn

from oslqg_bench.lq.outer_opt.amortized_alpha import (
    AmortizedAlphaConfig,
    AmortizedAlphaParam,
    primal_objective_from_alpha,
)
from oslqg_bench.lq.tree.averaged_costs import compute_averaged_costs
from oslqg_bench.lq.tree.belief_tree import build_belief_tree
from oslqg_bench.lq.tree.indexing import FullIaryTreeIndexer

from .tasks import PlanningGame


def column(x):
    return x.unsqueeze(-1)


def batched_tree(game, alpha, idx, x, prior, iterations):
    """Same fixed tree, replacing each linear saddle solve by extragradient iterations."""
    bt = build_belief_tree(alpha, prior, idx)
    av = compute_averaged_costs(game, bt)
    P, r, c = av.P_leaf, av.r_leaf, av.c_leaf
    A = game.A
    B = torch.cat((game.B1, game.B2), dim=1)
    d = game.du
    signs = torch.cat((x.new_ones(d), -x.new_ones(d)))[:, None]
    gains = [None] * idx.K
    biases = [None] * idx.K
    for k in reversed(range(idx.K)):
        H = B.T @ P @ B
        H = H.clone()
        H[:, :d, :d] += game.cfg.tau * av.R_bar[k].flatten(0, 1)
        H[:, d:, d:] -= game.cfg.tau * av.S_bar[k].flatten(0, 1)
        F = B.T @ P @ A
        f = B.T @ column(r)
        rhs = torch.cat((F, f), -1)
        # Precondition rows by their diagonal magnitudes. The saddle operator changes
        # sign for P2, so extragradient descends for P1 and ascends for P2.
        scale = H.diagonal(dim1=-2, dim2=-1).abs().clamp_min(1e-6).unsqueeze(-1)
        op = signs * H / scale
        bias = signs * rhs / scale
        step = (
            0.85
            / torch.linalg.matrix_norm(op, ord="fro").clamp_min(1e-6)[:, None, None]
        )
        z = torch.zeros_like(rhs)
        for _ in range(iterations):
            mid = z - step * (op @ z + bias)
            z = z - step * (op @ mid + bias)
        G = z[:, :, :-1]
        b = z[:, :, -1:]
        Gt = G.transpose(-1, -2)
        Ft = F.transpose(-1, -2)
        local_P = A.T @ P @ A + Ft @ G + Gt @ F + Gt @ H @ G
        local_r = A.T @ column(r) + Ft @ b + Gt @ f + Gt @ H @ b
        local_c = (
            c + (f.transpose(-1, -2) @ b + 0.5 * b.transpose(-1, -2) @ H @ b).flatten()
        )
        weight = bt.lambda_edge[k]
        n = weight.shape[0]
        P = (weight[:, :, None, None] * local_P.reshape(n, 2, game.dx, game.dx)).sum(1)
        r = (weight[:, :, None] * local_r.reshape(n, 2, game.dx)).sum(1)
        c = (weight * local_c.reshape(n, 2)).sum(1)
        gains[k] = G[:, :d].reshape(n, 2, d, game.dx)
        biases[k] = b[:, :d, 0].reshape(n, 2, d)
    return (
        0.5 * x @ P[0] @ x + r[0] @ x + c[0],
        SimpleNamespace(K_u=gains, kappa_u=biases),
    )


def direct_game(game, idx, x, p, logits, u, v):
    """Expected finite-tree cost for joint optimization of all three decisions."""
    alpha = logits.softmax(-1)
    bt = build_belief_tree(alpha, p, idx)
    av = compute_averaged_costs(game, bt)
    states = x[None]
    cost = x.new_zeros(())
    for k in range(idx.K):
        n = len(states)
        uk = u[k, :n].tanh()
        vk = v[k, :n].tanh()
        stage = (
            (uk.unsqueeze(-2) @ av.R_bar[k] @ column(uk))
            - (vk.unsqueeze(-2) @ av.S_bar[k] @ column(vk))
        ).reshape(n, 2)
        cost = (
            cost + 0.5 * game.cfg.tau * (bt.lambda_node[k + 1].view(n, 2) * stage).sum()
        )
        states = (
            states[:, None, :] @ game.A.T + uk @ game.B1.T + vk @ game.B2.T
        ).flatten(0, 1)
    terminal = (
        (0.5 * states.unsqueeze(1) @ av.P_leaf @ column(states)).flatten()
        + (states * av.r_leaf).sum(-1)
        + av.c_leaf
    )
    return cost + (bt.lambda_node[-1] * terminal).sum()


@dataclass
class Plan:
    alpha: torch.Tensor
    gains: list | None
    offsets: list

    def choices(self, k, node, x):
        controls = self.offsets[k][node]
        if self.gains is not None:
            controls = controls + self.gains[k][node] @ x
        return controls.detach().cpu().numpy(), self.alpha[
            k, node
        ].detach().cpu().numpy()


def revelation_trees(reference):
    """Reveal at each possible level, then include full pooling as the last case."""
    for move in range(len(reference) + 1):
        alpha = torch.zeros_like(reference)
        alpha[..., 0] = 1
        if move < len(reference):
            alpha[move] = torch.eye(2, device=alpha.device, dtype=alpha.dtype)
        yield alpha


class StateDirection(nn.Module):
    """Normalize state features only, preserving the public prior."""

    def forward(self, state):
        return nn.functional.normalize(state, dim=-1)


class TreePlanner(nn.Module):
    def __init__(
        self,
        task,
        method,
        depth,
        width,
        device,
        inner,
        *,
        unit_state=False,
        align_horizon=False,
    ):
        super().__init__()
        if unit_state and (
            task.name != "cartpole" or method not in ("riccati", "extragradient")
        ):
            raise ValueError("Unit-state training requires a CartPole LQ planner.")
        self.align_horizon = align_horizon
        self.unit_state = unit_state
        self.state_features = StateDirection() if unit_state else nn.Identity()
        self.task = task
        self.method = method
        self.depth = depth
        self.inner = inner
        self.game = PlanningGame(task, depth, device)
        self.index = FullIaryTreeIndexer(2, depth)
        self.net = AmortizedAlphaParam(
            self.index, task.nx, 2, AmortizedAlphaConfig((width, width)), device=device
        )
        if method == "cams":
            size = depth * (2**depth) * 2 * task.nu

            def head():
                return nn.Sequential(
                    nn.Linear(task.nx + 2, width), nn.Tanh(), nn.Linear(width, size)
                ).to(device)

            self.min_controls = head()
            self.max_controls = head()

    def control_tree(self, x, p, depth):
        shape = (self.depth, 2**self.depth, 2, self.task.nu)
        context = torch.cat((x, p))
        return tuple(
            head(context).reshape(shape)[:depth, : 2**depth]
            for head in (self.min_controls, self.max_controls)
        )

    def objective(
        self,
        state,
        prior,
        depth,
        mode="learned",
        want_plan=False,
        online=0,
        *,
        train_levels=None,
    ):
        if mode == "guarded" and self.method != "riccati":
            raise ValueError("Revelation comparisons require a Riccati policy.")
        game = self.game
        x = torch.as_tensor(state, device=game.A.device, dtype=game.dtype)
        p = torch.as_tensor(prior, device=x.device, dtype=x.dtype)
        idx = FullIaryTreeIndexer(2, depth)
        n = idx.max_nodes_per_depth
        # With zero affine terms each fixed tree has V(cx,p) = c^2 V(x,p).
        # Only the signaling network sees direction at deployment. Both the
        # saddle value and the feedback controls must retain the physical scale.
        direction = self.state_features(x) if self.unit_state else x
        # With aligned heads, nodes with h moves left always use output
        # level self.depth - h, including during the final shorter solves.
        start = self.depth - depth if self.align_horizon else 0
        logits = self.net.forward_logits(direction, p)[0, start : start + depth, :n]
        if train_levels is not None and train_levels < depth:
            # Untrained levels do not convey information. Keep the full
            # planning problem and backpropagate through the active suffix.
            prefix = depth - train_levels
            logits = torch.cat((torch.zeros_like(logits[:prefix]), logits[prefix:]))
        alpha = logits.softmax(-1)
        if mode == "immediate":
            alpha = alpha.clone()
            alpha[0, 0] = torch.eye(2, device=x.device)
        elif mode == "nonrevealing":
            alpha = alpha.mean(dim=2, keepdim=True).expand_as(alpha)
        if self.method == "cams":
            u, v = self.control_tree(x, p, depth)
            if online:
                # Independent public optimization per decision, initialized by the amortized policy.
                z, u, v = [a.detach().requires_grad_() for a in (logits, u, v)]
                anchors = [a.detach().clone() for a in (z, u, v)]
                with torch.enable_grad():
                    for _ in range(online):
                        loss = direct_game(game, idx, x, p, z, u, v)
                        gradients = torch.autograd.grad(loss, (z, u, v))
                        updated = []
                        for j, (a, g, sign) in enumerate(
                            zip((z, u, v), gradients, (1, 1, -1))
                        ):
                            new = (
                                a - 0.05 * (sign * g + 0.1 * (a - anchors[j]))
                            ).detach()
                            anchors[j].lerp_(new, 0.1)
                            updated.append(new.requires_grad_())
                        z, u, v = updated
                logits = z
                alpha = z.softmax(-1)
            loss = direct_game(game, idx, x, p, logits, u, v)
            return (loss, Plan(alpha, None, list(u.tanh()))) if want_plan else loss
        if online and mode not in ("immediate", "nonrevealing"):
            z = logits.detach().requires_grad_()
            with torch.enable_grad():
                for _ in range(online):
                    obj = self._inner(z.softmax(-1), idx, x, p, False)
                    (g,) = torch.autograd.grad(obj, z)
                    z = (z - 0.05 * g).detach().requires_grad_()
            alpha = z.softmax(-1)
        if mode == "guarded":
            # All candidates use the same public state and prior, before either
            # player acts. The guarantee is local to this unconstrained tree.
            with torch.no_grad():
                best, sol = self._inner(alpha, idx, x, p, True)
                for candidate in revelation_trees(alpha):
                    value, other = self._inner(candidate, idx, x, p, True)
                    if value < best:
                        best, sol, alpha = value, other, candidate
            return (best, Plan(alpha, sol.K_u, sol.kappa_u)) if want_plan else best
        result = self._inner(alpha, idx, x, p, want_plan)
        if not want_plan:
            return result
        loss, sol = result
        return loss, Plan(alpha, sol.K_u, sol.kappa_u)

    def _inner(self, alpha, idx, x, p, details):
        if self.method == "extragradient":
            loss, sol = batched_tree(self.game, alpha, idx, x, p, self.inner)
            return (loss, sol) if details else loss
        out = primal_objective_from_alpha(
            self.game, alpha, idx, x, p, return_details=details
        )
        return (out[0], out[1]["riccati_solution"]) if details else out

    def train_objective(
        self, state, prior, depth, mode="learned", *, train_levels=None
    ):
        if self.unit_state:
            # Evaluate the quadratic on the unit sphere to weight directions
            # equally. The zero state has zero value for every signaling tree.
            state = self.state_features(
                torch.as_tensor(state, device=self.game.A.device, dtype=self.game.dtype)
            )
        if self.method != "cams":
            return self.objective(state, prior, depth, mode, train_levels=train_levels)
        # Reverse only the ascent player's output gradient before backpropagating
        # through the maximizer network. The two controls have separate parameters.
        x = self.game.A.new_tensor(state)
        p = x.new_tensor(prior)
        idx = FullIaryTreeIndexer(2, depth)
        z = self.net.forward_logits(x, p)[0, :depth, : 2**depth]
        u, v = self.control_tree(x, p, depth)
        v.register_hook(lambda grad: -grad)
        return direct_game(self.game, idx, x, p, z, u, v)


def observable_actions(actions, force_distinct=True):
    """Encode two bounded public commands, including collisions after actuator clipping."""
    a = np.clip(actions, -1, 1).astype(np.float64)
    if force_distinct and np.max(np.abs(a[1] - a[0])) < 0.002:
        a[1, 0] = a[0, 0] + (0.004 if a[0, 0] <= 0 else -0.004)
    return a


def update_belief(prior, log_likelihood):
    prior = np.asarray(prior, dtype=float)
    ll = np.asarray(log_likelihood, dtype=float)
    with np.errstate(divide="ignore"):
        logp = np.log(prior) + ll
    if not np.isfinite(logp).any():
        raise ValueError(
            "Observed action has zero probability under the public policy."
        )
    post = np.exp(logp - logp.max())
    return post / post.sum()


def public_reply(task, opponent, state, belief, forecast_u, rng):
    if opponent == "passive":
        return np.zeros(task.nu)
    if opponent == "random":
        return rng.uniform(-1, 1, task.nu)
    if opponent != "myopic":
        raise ValueError(opponent)
    Q = np.einsum("i,ijk->jk", belief, task.Q)
    q = belief @ task.q
    S = np.einsum("i,ijk->jk", belief, task.S)
    # Hold the two commands for two ticks. In MPE a force affects position only on the next tick.
    propagation = np.eye(task.nx) + task.A
    base = task.A @ task.A @ state + propagation @ task.B1 @ forecast_u
    response = propagation @ task.B2
    v = np.zeros(task.nu)
    H = response.T @ Q @ response - 2 * task.dt * S
    b = response.T @ (Q @ base + q)
    for _ in range(6):
        v = np.clip(v + (H @ v + b) / (np.linalg.norm(H, 2) + 1e-8), -1, 1)
    return v
