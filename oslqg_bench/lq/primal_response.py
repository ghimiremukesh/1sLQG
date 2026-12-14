"""Continuous simultaneous best response to a frozen, encoded primal tree.

The edge saddle in the primal relaxation sees the current draw. In the
simultaneous game P2 maximizes the conditional *average* with one v per
parent. P1's feedback, including how it reacts to earlier v, is held fixed.
"""

from dataclasses import dataclass

import torch

from .tree.averaged_costs import compute_averaged_costs
from .tree.belief_tree import build_belief_tree
from .tree.indexing import FullIaryTreeIndexer
from .tree.riccati_tree import riccati_backward


def fixed_tree(game, alpha, prior):
    """Use exact Bayes updates for positive normal probabilities, including tiny ones."""
    idx = FullIaryTreeIndexer(game.I, game.cfg.K)
    eps = torch.finfo(alpha.dtype).tiny
    for p in [prior, *(alpha[k, : game.I**k] for k in range(idx.K))]:
        if not (p >= 0).all() or not torch.allclose(
            p.sum(-1), torch.ones_like(p[..., 0]), atol=1e-12, rtol=0
        ):
            raise ValueError("Expected normalized nonnegative probabilities")
    tree = build_belief_tree(alpha, prior, idx, eps=eps)
    for w in tree.lambda_edge:
        if ((w > 0) & (w <= eps)).any():
            raise ArithmeticError("Edge probability underflow")
    costs = compute_averaged_costs(game, tree)
    solution = riccati_backward(game, tree, costs)
    with torch.no_grad():
        for j, P in enumerate(solution.P_nodes[1:]):
            for B, H, sign in (
                (game.B1, costs.R_bar[j], 1),
                (game.B2, costs.S_bar[j], -1),
            ):
                block = game.cfg.tau * H.flatten(0, 1) + sign * (B.T @ P @ B)
                torch.linalg.cholesky(block)
    return tree, costs, solution


def _encoded_offsets(game, solution, x, delta):
    """Propagate x = base + D @ v_past to check the encoder for *all* responses.

    If sibling differences depend on past v, the first-coordinate encoder
    may switch between regions. Reject rather than optimize a single region.
    """
    if not 0 < delta < float("inf"):
        raise ValueError("Expected a finite positive separation")
    base = x[None]
    D = x.new_empty(1, game.dx, 0)
    offsets = []
    for gain, offset in zip(solution.K_u, solution.kappa_u, strict=True):
        if torch.count_nonzero((gain - gain[:, :1]) @ D[:, None]):
            raise ValueError("Encoder depends on past P2 actions")
        raw = (gain @ base[:, None, :, None]).squeeze(-1) + offset
        shift = torch.zeros_like(offset)
        encoded = [raw[:, 0]]
        for j in range(1, game.I):
            earlier = torch.stack(encoded, dim=1)
            trial = raw[:, j].clone()
            for _ in range(j):
                near = (trial[:, None] - earlier).norm(dim=-1).amin(1) <= delta
                shift[near, j, 0] += 3 * delta
                trial = raw[:, j] + shift[:, j]
            if not ((trial[:, None] - earlier).norm(dim=-1) > delta).all():
                raise ArithmeticError("Failed to separate actions")
            encoded.append(trial)
        offsets.append(offset + shift)
        F = game.A + game.B1 @ gain
        base = (base @ game.A.T)[:, None] + torch.stack(encoded, 1) @ game.B1.T
        base = base.flatten(0, 1)
        D = torch.cat(
            [(F @ D[:, None]).flatten(0, 1), game.B2.expand(len(base), -1, -1)], -1
        )
    return offsets


@dataclass
class Response:
    primal: float
    value: float
    # Each row acts on [x, 1]. P2 rows are indexed by completed prefixes only.
    informed: list[torch.Tensor]
    opponent: list[torch.Tensor]


@torch.no_grad()
def best_response(game, alpha, x, prior, delta=1e-3):
    """Solve the unconstrained LQ response by conditional quadratic elimination.

    The caller supplies an initial state, prior, and the entire type-conditioned
    probability tree. No optimization over P1 or over possible reveal times.
    """
    tree, costs, sol = fixed_tree(game, alpha, prior)
    if game.I == 2 and all(torch.equal(M[0], M[1]) for M in (game.Q, game.R, game.S)):
        # Analytically common gains can differ at roundoff in a dense tree.
        # Use their exact shared form so encoder shifts cannot depend on past v.
        from ..full_horizon import coefficients

        gains = coefficients(game, game.cfg.K)[3]
        for j, gain in enumerate(gains.flip(0)):
            shared = gain.expand_as(sol.K_u[j])
            torch.testing.assert_close(sol.K_u[j], shared, atol=1e-11, rtol=1e-11)
            sol.K_u[j] = shared
    offsets = _encoded_offsets(game, sol, x, delta)
    return _affine_response(game, x, tree, costs, sol, offsets)


def _affine_response(game, x, tree, costs, sol, offsets):
    informed = [
        torch.cat([K, b.unsqueeze(-1)], -1)
        for K, b in zip(sol.K_u, offsets, strict=True)
    ]
    n, m = game.dx, game.I
    # Homogeneous state z=[x,1], payoff z' P z / 2.
    P = x.new_zeros(len(costs.c_leaf), n + 1, n + 1)
    P[:, :n, :n] = costs.P_leaf
    P[:, n, :n] = P[:, :n, n] = costs.r_leaf
    P[:, n, n] = 2 * costs.c_leaf
    B = torch.nn.functional.pad(game.B2, (0, 0, 0, 1))
    eye = torch.eye(n + 1, device=x.device, dtype=x.dtype)
    A = torch.cat([game.A @ eye[:n], eye[n:]])
    gains = []
    for k in reversed(range(tree.K)):
        P = P.unflatten(0, (-1, m))
        w = tree.lambda_edge[k][..., None, None]
        U = informed[k]
        F = A + eye[:, :n] @ game.B1 @ U
        tau = game.cfg.tau
        Q = (w * (F.mT @ P @ F + tau * U.mT @ costs.R_bar[k] @ U)).sum(1)
        C = (w * (B.T @ P @ F)).sum(1)
        H = (w * (B.T @ P @ B - tau * costs.S_bar[k])).sum(1)
        # A strict maximum is required for the unconstrained response.
        L = torch.linalg.cholesky(-(H + H.mT) / 2)
        V = torch.cholesky_solve(C, L)
        gains.append(V)
        P = Q + C.mT @ V
        P = (P + P.mT) / 2
    z = torch.cat([x, x.new_ones(1)])
    value = z @ P[0] @ z / 2
    if not torch.isfinite(value):
        raise ArithmeticError("Nonfinite response")
    return Response(sol.value_at_root(x).item(), value.item(), informed, gains[::-1])


@torch.no_grad()
def common_response(game, strengths, x, prior, delta=1e-3, *, data=None, stages=None):
    """Exact simultaneous BR for the binary common-curvature full-horizon model.

    Work in z=[x,p]. The public signal a has probability p[a]. Both the
    encoded control and the updated belief are affine in (z, e_a). For any
    quadratic in these variables, averaging over a evaluates the quadratic
    at (z, p) plus p[0] p[1] times its curvature along e_1-e_0. Thus even
    with the unbounded first-coordinate encoder, every backup is quadratic.
    """
    from ..full_horizon import coefficients

    k, n = game.cfg.K, game.dx
    if game.I != 2 or strengths.shape != (k,) or not (0 < delta < float("inf")):
        raise ValueError("Expected two types, a full horizon and positive separation")
    if not ((strengths >= 0) & (strengths <= 1)).all():
        raise ValueError("Invalid signaling strength")
    if not (prior >= 0).all() or not torch.isclose(prior.sum(), prior.new_ones(())):
        raise ValueError("Invalid prior")
    if data is None:
        data = coefficients(game, k)
    _, _, _, gains, offsets, _ = data
    P = x.new_zeros(n + 2, n + 2)
    P[:n, :n] = game.Q[0]
    P[:n, n:] = game.q.T
    P[n:, :n] = game.q
    P[n:, n:] = game.c[:, None] + game.c[None, :]
    B = torch.nn.functional.pad(game.B2, (0, 0, 0, 2))
    tau = game.cfg.tau
    A = torch.block_diag(game.A, torch.eye(2, dtype=x.dtype, device=x.device))
    d = x.new_tensor([-1.0, 1.0])
    spread = torch.zeros_like(P)
    spread[n, n + 1] = spread[n + 1, n] = 0.5
    for h, s in enumerate(strengths):
        # The shift applies to the second branch only and its mean is p[1] times the shift.
        shift = x.new_zeros(game.du)
        du = s * (offsets[h, 1] - offsets[h, 0])
        if du.norm() <= delta:
            shift[0] = 3 * delta
        du = du + shift
        mean = torch.cat([gains[h], offsets[h].T], 1)
        mean[:, -1] += shift
        F = A.clone()
        F[:n] += game.B1 @ mean
        dz = torch.cat([game.B1 @ du, s * d])
        variance = dz @ P @ dz + tau * du @ game.R[0] @ du
        C = B.T @ P @ F
        L = torch.linalg.cholesky(tau * game.S[0] - B.T @ P @ B)
        if stages is not None:
            stages.append((mean, du, torch.cholesky_solve(C, L), L))
        P = (
            F.T @ P @ F
            + tau * mean.T @ game.R[0] @ mean
            + variance * spread
            + C.T @ torch.cholesky_solve(C, L)
        )
        P = (P + P.T) / 2
    z = torch.cat([x, prior])
    return (z @ P @ z / 2).item()


@torch.no_grad()
def response_interval(game, alpha, x, prior, delta=1e-3):
    """Bracket the true continuous response if encoding depends on the state.

    Compute the exact response in the auxiliary game with completed branch
    labels and unencoded controls. Play its causal feedback against the
    encoded strategy to get a feasible cost. Independently bound the supremum
    by disclosing the current action and charging the Schur encoding allowance.
    """
    if game.I != 2 or not 0 < delta < float("inf"):
        raise ValueError("Expected binary signaling and a finite positive separation")
    tree, costs, sol = fixed_tree(game, alpha, prior)
    raw = _affine_response(game, x, tree, costs, sol, sol.kappa_u)
    tau, U, V = game.cfg.tau, game.B1, game.B2
    state = x[None]
    cost = x.new_zeros(())
    allowance = x.new_zeros(())
    max_control = 0.0
    for k, (u_law, v_law) in enumerate(zip(raw.informed, raw.opponent, strict=True)):
        z = torch.cat([state, x.new_ones(len(state), 1)], -1)
        u = (u_law @ z[:, None, :, None]).squeeze(-1)
        v = (v_law @ z[..., None]).squeeze(-1)
        near = (u[:, 0] - u[:, 1]).norm(dim=-1) <= delta
        u[near, 1, 0] += 3 * delta
        if not ((u[:, 0] - u[:, 1]).norm(dim=-1) > delta).all():
            raise ArithmeticError("Undecodable control")
        max_control = max(max_control, float(u.abs().max()), float(v.abs().max()))
        P = sol.P_nodes[k + 1][1::2]
        Huu = tau * costs.R_bar[k][:, 1] + U.T @ P @ U
        Huv = U.T @ P @ V
        negative_Hvv = tau * costs.S_bar[k][:, 1] - V.T @ P @ V
        schur = Huu + Huv @ torch.linalg.solve(negative_Hvv, Huv.mT)
        # The offset is always parallel to the first control axis.
        allowance += (
            0.5 * (3 * delta) ** 2 * (tree.lambda_node[k + 1][1::2] @ schur[:, 0, 0])
        )
        stage = ((costs.R_bar[k] @ u[..., None]).squeeze(-1) * u).sum(-1)
        stage -= ((costs.S_bar[k] @ v[:, None, :, None]).squeeze(-1) * v[:, None]).sum(
            -1
        )
        cost += 0.5 * tau * (tree.lambda_node[k + 1] @ stage.flatten())
        state = ((state @ game.A.T + v @ V.T)[:, None] + u @ U.T).flatten(0, 1)
    terminal = (
        0.5 * ((costs.P_leaf @ state[..., None]).squeeze(-1) * state).sum(-1)
        + (costs.r_leaf * state).sum(-1)
        + costs.c_leaf
    )
    cost += tree.lambda_node[-1] @ terminal
    upper = raw.primal + allowance
    if not torch.isfinite(cost + upper) or cost > upper + 1e-10:
        raise ArithmeticError("Invalid response bracket")
    return {
        "feasible": cost.item(),
        "upper": upper.item(),
        "primal": raw.primal,
        "unencoded_labeled": raw.value,
        "allowance": allowance.item(),
        "max_abs_control": max_control,
    }
