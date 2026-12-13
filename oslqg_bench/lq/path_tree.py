"""Exact evaluation of the primal tree from *joint* signal-path and type masses.

No tree-width budget or choice of disclosure dates enters evaluation. Equal
prefixes share the same branch controls. Work scales with the actual support.
Prices apply to the unencoded primal objective, not simultaneous security.
"""

from dataclasses import dataclass

import torch

from .tree.riccati_tree import _local_lq_saddle_batched


@dataclass
class TreeEvaluation:
    value: torch.Tensor
    # Each list is in increasing depth, each tensor in sorted prefix order.
    prefixes: list[torch.Tensor]
    parents: list[torch.Tensor]
    joint: list[torch.Tensor]
    feedback: list[tuple[torch.Tensor, ...]]


def _sum_by(index, values, size):
    return values.new_zeros((size, *values.shape[1:])).index_add(0, index, values)


def _mix(p, values):
    return (p @ values.flatten(1)).reshape(len(p), *values.shape[1:])


def _edge(g, P, r, c, R, S):
    tau = g.cfg.tau
    with torch.no_grad():
        torch.linalg.cholesky(tau * R + g.B1.T @ P @ g.B1)
        torch.linalg.cholesky(tau * S - g.B2.T @ P @ g.B2)
    return _local_lq_saddle_batched(g.A, g.B1, g.B2, tau, R, S, P, r, c)


def evaluate(g, x, prior, paths, masses):
    """Full-horizon Bellman cost, differentiable on a fixed positive support.

    paths[j,k] is a label in 0,...,I-1. masses[j,i] = Pr(path j, type i).
    Duplicate rows are coalesced before the Bayes pass. Missing branches
    have zero probability, and zero rows must be removed by the caller.
    """
    K = g.cfg.K
    if (
        paths.dtype != torch.long
        or paths.ndim != 2
        or paths.shape[1] != K
        or not len(paths)
    ):
        raise ValueError("Expected full-length integer signal paths")
    if (paths < 0).any() or (paths >= g.I).any():
        raise ValueError("Invalid label")
    if masses.shape != (len(paths), g.I) or prior.shape != (g.I,):
        raise ValueError("Incompatible mass or prior shape")
    if (masses < 0).any() or not (masses.sum(1) > 0).all():
        raise ValueError("Only positive-mass paths can be stored")
    if not torch.allclose(
        masses.sum(0), prior, atol=1e-12, rtol=0
    ) or not torch.isclose(prior.sum(), prior.new_ones(()), atol=1e-12, rtol=0):
        raise ValueError("Joint masses do not preserve the prior")
    # Group labels once. Each next group has a unique parent.
    prefixes = [paths.new_empty(1, 0)]
    parents = []
    inverse = paths.new_zeros(len(paths))
    for k in range(K):
        key = inverse * g.I + paths[:, k]
        unique, inverse = torch.unique(key, sorted=True, return_inverse=True)
        parent = unique // g.I
        parents.append(parent)
        prefixes.append(torch.cat([prefixes[-1][parent], (unique % g.I)[:, None]], 1))
    joint = [_sum_by(inverse, masses, len(prefixes[-1]))]
    for k in reversed(range(K)):
        joint.append(_sum_by(parents[k], joint[-1], len(prefixes[k])))
    joint.reverse()
    q = joint[-1] / joint[-1].sum(1, keepdim=True)
    P, r, c = _mix(q, g.Q), q @ g.q, q @ g.c
    feedback = []
    for k in reversed(range(K)):
        parent = parents[k]
        mass = joint[k + 1].sum(1)
        w = mass / joint[k].sum(1)[parent]
        b = joint[k + 1] / mass[:, None]
        Pe, re, ce, *controls = _edge(g, P, r, c, _mix(b, g.R), _mix(b, g.S))
        feedback.append(tuple(controls))
        size = len(prefixes[k])
        P = _sum_by(parent, w[:, None, None] * Pe, size)
        r = _sum_by(parent, w[:, None] * re, size)
        c = _sum_by(parent, w * ce, size)
    value = 0.5 * x @ P[0] @ x + r[0] @ x + c[0]
    if not torch.isfinite(value):
        raise ArithmeticError("Invalid primal cost")
    return TreeEvaluation(value, prefixes, parents, joint, feedback[::-1])


@torch.no_grad()
def prefix_costs(g, x, tree):
    """Counterfactual states and accrued costs for every type at each prefix."""
    states = [x[None]]
    accrued = [x.new_zeros(1, g.I)]
    for parent, (Ku, bu, Kv, bv) in zip(tree.parents, tree.feedback, strict=True):
        current = states[-1][parent]
        u = (Ku @ current[..., None]).squeeze(-1) + bu
        v = (Kv @ current[..., None]).squeeze(-1) + bv
        loss = torch.einsum("na,iab,nb->ni", u, g.R, u) - torch.einsum(
            "na,iab,nb->ni", v, g.S, v
        )
        accrued.append(accrued[-1][parent] + g.cfg.tau * 0.5 * loss)
        states.append(current @ g.A.T + u @ g.B1.T + v @ g.B2.T)
    return states, accrued


@torch.no_grad()
def insertion_prices(g, x, tree):
    """One-sided marginal costs of assigning mass of a single type to a path.

    At an existing leaf use its realized cost. At a missing edge the new
    branch reveals that type, so all choices of subsequent labels give the
    same complete-information value. Subtract the donor leaf's realized cost
    for the directional derivative of a mass transfer. These directions alone
    cannot certify stationarity against simultaneous *mixed-type* insertions.
    """
    states, accrued = prefix_costs(g, x, tree)
    P, r, c = g.Q, g.q, g.c

    def terminal(z, P, r, c):
        return 0.5 * torch.einsum("na,iab,nb->ni", z, P, z) + z @ r.T + c

    existing = accrued[-1] + terminal(states[-1], P, r, c)
    missing = []
    for k in reversed(range(g.cfg.K)):
        P, r, c = _edge(g, P, r, c, g.R, g.S)[:3]
        available = (
            torch.bincount(tree.parents[k], minlength=len(tree.prefixes[k])) < g.I
        )
        z = states[k][available]
        values = (
            accrued[k][available] + terminal(z, P, r, c)
            if len(z)
            else accrued[k][available]
        )
        missing.append((tree.prefixes[k][available], values))
    return existing, missing[::-1]


@torch.no_grad()
def response_bounds(g, x, tree, delta=1e-3):
    """Bound the P2 response to the frozen binary P1 at its initial state.

    Check whether encoder shifts are independent of every P2 deviation.
    When they are, backward elimination gives the exact response. Otherwise
    the response to raw labeled controls is played against encoded P1 to
    give a feasible value. Only children with positive mass need encoding.
    """
    if g.I != 2 or not (0 < delta < float("inf")):
        raise ValueError("Expected a binary strategy and positive separation")
    K, n, tau = g.cfg.K, g.dx, g.cfg.tau
    if len(tree.parents) != K:
        raise ValueError("Horizon mismatch")

    # Children of each parent are contiguous and in label order.
    def separate(u, index):
        later = torch.where(index[1:] == index[:-1])[0] + 1
        offset = torch.zeros_like(u)
        near = (u[later] - u[later - 1]).norm(dim=1) <= delta
        offset[later[near], 0] = 3 * delta
        y = u + offset
        if not ((y[later] - y[later - 1]).norm(dim=1) > delta).all():
            raise ArithmeticError("Indistinguishable signals")
        return offset, later

    base = x[None]
    D = x.new_empty(1, n, 0)
    offsets = []
    exact = True
    for parent, (K1, b1, _, _) in zip(tree.parents, tree.feedback, strict=True):
        raw = (K1 @ base[parent, :, None]).squeeze(-1) + b1
        shift, later = separate(raw, parent)
        if torch.count_nonzero((K1[later] - K1[later - 1]) @ D[parent[later]]):
            exact = False
            break
        offsets.append(b1 + shift)
        base = base[parent] @ g.A.T + (raw + shift) @ g.B1.T
        D = torch.cat(
            [(g.A + g.B1 @ K1) @ D[parent], g.B2.expand(len(raw), -1, -1)], -1
        )
    if not exact:
        offsets = [b for _, b, _, _ in tree.feedback]

    b = tree.joint[-1] / tree.joint[-1].sum(1, keepdim=True)
    P = x.new_zeros(len(b), n + 1, n + 1)
    P[:, :n, :n] = _mix(b, g.Q)
    P[:, n, :n] = P[:, :n, n] = b @ g.q
    P[:, n, n] = 2 * (b @ g.c)
    primal_P = P[:, :n, :n]
    A = torch.nn.functional.pad(g.A, (0, 1, 0, 1))
    A[-1, -1] = 1
    U, V = [torch.nn.functional.pad(B, (0, 0, 0, 1)) for B in (g.B1, g.B2)]
    opponent = []
    allowance = x.new_zeros(())
    for k in reversed(range(K)):
        parent = tree.parents[k]
        mass = tree.joint[k + 1].sum(1)
        w = mass / tree.joint[k].sum(1)[parent]
        q = tree.joint[k + 1] / mass[:, None]
        R, S = _mix(q, g.R), _mix(q, g.S)
        count = len(tree.joint[k])

        def avg(Y, parent=parent, w=w, count=count):
            return _sum_by(parent, Y * w[:, None, None], count)

        K1, _, K2, _ = tree.feedback[k]
        F = torch.cat([K1, offsets[k][..., None]], 2)
        G = A + U @ F
        Q = avg(G.mT @ P @ G + tau * F.mT @ R @ F)
        C = avg(V.T @ P @ G)
        H = avg(tau * S - V.T @ P @ V)
        W = torch.cholesky_solve(C, torch.linalg.cholesky((H + H.mT) / 2))
        opponent.append(W)
        P = Q + C.mT @ W
        P = (P + P.mT) / 2
        # Reconstruct the primal Hessian using the *primal* saddle gains.
        latter = torch.where(parent[1:] == parent[:-1])[0] + 1
        h = primal_P[latter]
        cross = g.B1.T @ h @ g.B2
        schur = (
            tau * R[latter]
            + g.B1.T @ h @ g.B1
            + cross @ torch.linalg.solve(tau * S[latter] - g.B2.T @ h @ g.B2, cross.mT)
        )
        allowance += 0.5 * (3 * delta) ** 2 * (mass[latter] @ schur[:, 0, 0])
        closed = g.A + g.B1 @ K1 + g.B2 @ K2
        primal_P = avg(
            closed.mT @ primal_P @ closed + tau * (K1.mT @ R @ K1 - K2.mT @ S @ K2)
        )
        primal_P = (primal_P + primal_P.mT) / 2

    z = torch.cat([x, x.new_ones(1)])
    labeled = 0.5 * z @ P[0] @ z
    state = x[None]
    realized = x.new_zeros(())
    for k, (parent, W) in enumerate(zip(tree.parents, reversed(opponent), strict=True)):
        v = (W[:, :, :n] @ state[..., None]).squeeze(-1) + W[:, :, n]
        gain, bias, _, _ = tree.feedback[k]
        u = (gain @ state[parent, :, None]).squeeze(-1) + bias
        u += separate(u, parent)[0]

        def stage(a, H, joint):
            return torch.einsum("ni,nj,ijk,nk->", joint, a, H, a)

        realized += (
            0.5
            * tau
            * (stage(u, g.R, tree.joint[k + 1]) - stage(v, g.S, tree.joint[k]))
        )
        state = (state @ g.A.T + v @ g.B2.T)[parent] + u @ g.B1.T
    final = 0.5 * torch.einsum("na,iab,nb->ni", state, g.Q, state) + state @ g.q.T + g.c
    realized += (tree.joint[-1] * final).sum()
    upper = tree.value + allowance
    if not torch.isfinite(realized + upper + labeled) or realized > upper + 1e-9:
        raise ArithmeticError("Response bound failed")
    if exact:
        torch.testing.assert_close(labeled, realized, atol=1e-9, rtol=1e-9)
    return {
        "exact": exact,
        "feasible": realized.item(),
        "upper": labeled.item() if exact else upper.item(),
        "primal": tree.value.item(),
        "allowance": allowance.item(),
    }
