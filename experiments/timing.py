"""Public-branch LQ diagnostics. P2 chooses one action per parent under simultaneous timing."""

import torch

from oslqg_bench.full_horizon import coefficients
from oslqg_bench.lq.tree.belief_tree import build_belief_tree
from oslqg_bench.lq.tree.indexing import FullIaryTreeIndexer


def terms(game):
    """Return the complete-information data and the correction at full revelation."""
    P, r, c, gain, offset, d = coefficients(game, game.cfg.K)
    prev_P = torch.cat((game.Q[:1], P[:-1]))
    prev_r = torch.cat((game.q[None], r[:-1]))
    hu = game.cfg.tau * game.R[0] + game.B1.T @ prev_P @ game.B1
    f = (prev_r[:, 1] - prev_r[:, 0]) @ game.B1
    # When v must be shared, only the difference in u responds to the signal.
    du = 0.5 * (f * torch.linalg.solve(hu, f.unsqueeze(-1)).squeeze(-1)).sum(-1)
    return (P, r, c, gain, offset, d), d - du


def corrections(fraction, d, reveal):
    """Ordered by moves remaining. fraction = squared split strength."""
    old = d.new_zeros(())
    rows = []
    for a, b, t in zip(d, reveal, fraction, strict=True):
        old = (1 - t) * (old + a) + t * b
        rows.append(old)
    return torch.stack(rows)


def bound(d, reveal):
    """Independent evaluation only. Optimize the conditional variance at each step."""
    value = d.new_zeros(())
    for a, b in zip(d, reveal, strict=True):
        value = torch.minimum(value + a, b)
    return value


def simultaneous(game, alpha, x, p):
    """Dense two-type reference. Jointly solve (u_left, u_right, v_parent).

    Assumes positive edge weights, state-independent signal laws, and public
    branches after each move. Does not encode colliding continuous actions.
    """
    n = game.cfg.K
    tree = build_belief_tree(alpha, p, FullIaryTreeIndexer(2, n), eps=0.0)
    A, U, V = game.A, game.B1, game.B2
    tau = game.cfg.tau
    zeros = torch.zeros_like(U)
    B = torch.stack([torch.cat([U, zeros, V], 1), torch.cat([zeros, U, V], 1)])

    def mix(belief, mat):
        return torch.einsum("ni,ijk->njk", belief, mat)

    b = tree.beliefs[-1]
    P, r, c = mix(b, game.Q), b @ game.q, b @ game.c
    m = U.shape[1]
    for k in range(n - 1, -1, -1):
        w = tree.lambda_edge[k]
        if not (w > 0).all():
            raise ValueError("Reference requires positive branch probabilities")
        b = tree.beliefs[k + 1]
        R = mix(b, game.R).unflatten(0, (-1, 2))
        S = mix(tree.beliefs[k], game.S)
        P = P.unflatten(0, (-1, 2))
        r = r.unflatten(0, (-1, 2))

        def avg(y, w=w):
            return torch.einsum("ij,ij...->i...", w, y)

        H = avg(B.mT @ P @ B)
        H[:, :m, :m] += tau * w[:, 0, None, None] * R[:, 0]
        H[:, m : 2 * m, m : 2 * m] += tau * w[:, 1, None, None] * R[:, 1]
        H[:, 2 * m :, 2 * m :] -= tau * S
        torch.linalg.cholesky(H[:, : 2 * m, : 2 * m])
        torch.linalg.cholesky(-H[:, 2 * m :, 2 * m :])
        F = avg(B.mT @ P @ A)
        f = avg(B.mT @ r.unsqueeze(-1))
        coeff = -torch.linalg.solve(H, torch.cat([F, f], -1))
        gain, offset = coeff[:, :, :-1], coeff[:, :, -1:]
        P = A.T @ avg(P) @ A + F.mT @ gain
        r = avg(r) @ A + (F.mT @ offset).squeeze(-1)
        c = avg(c.reshape(-1, 2)) + 0.5 * (f.mT @ offset).flatten()
    return 0.5 * x @ P[0] @ x + r[0] @ x + c[0], gain[0] @ x + offset[0, :, 0]


def all_branches(logits, prior, d, reveal):
    """Full binary policy, one log odds per internal node and type.

    Propagate joint masses (history, type). No sampling or sharing of logits.
    Returns the correction to the prior average of complete-information values.
    """
    K = len(d)
    if logits.shape != (2**K - 1, 2):
        raise ValueError("Expected one pair of log odds per internal history")
    mass = prior.unsqueeze(0)
    old = prior.prod()
    loss = prior.new_zeros(())
    levels = logits.sigmoid().split([2**i for i in range(K)])
    for f, a, b in zip(levels, d.flip(0), reveal.flip(0), strict=True):
        mass = torch.stack([mass * f, mass * (1 - f)], dim=1).reshape(-1, 2)
        denom = mass.sum(1)
        # For zero-mass histories the numerator and contribution are zero.
        new = (mass[:, 0] * (mass[:, 1] / torch.where(denom > 0, denom, 1.0))).sum()
        loss = loss + new * a + (old - new) * b
        old = new
    return loss


def commands(game, data, x, p, k, strength):
    """Simultaneous compact feedback at k (zero based), before observing the branch."""
    from oslqg_bench.full_horizon import split

    P, r, _, _, _, _ = data
    j = game.cfg.K - k - 1
    if not 0 <= j < game.cfg.K:
        raise ValueError("Invalid decision index")
    Pn, rn = (P[j - 1], r[j - 1]) if j else (game.Q[0], game.q)
    U, V = game.B1, game.B2
    B = torch.cat([U, V], 1)
    H = game.cfg.tau * torch.block_diag(game.R[0], -game.S[0]) + B.T @ Pn @ B
    avg = -torch.linalg.solve(H, B.T @ (Pn @ game.A @ x + p @ rn))
    alpha = split(p, strength)
    u = (
        avg[: game.du]
        - torch.linalg.solve(H[: game.du, : game.du], U.T @ rn.T @ (alpha - p).T).T
    )
    return u, avg[game.du :], alpha


def projected_splits(initial, d, reveal):
    """Optimize explained variance directly. No reference values or switch times.

    Partial derivatives of mean(C) have the sign of the corresponding
    single-stage derivative. The first h entries attain optimal subgame
    values after h iterations. A tie leaves the current fraction unchanged.
    """
    t = initial.detach().clone()
    if t.shape != d.shape or not ((0 <= t) & (t <= 1)).all():
        raise ValueError("Expected one variance fraction in [0,1] per move")
    for i in range(1, len(t) + 1):
        loss = corrections(t.requires_grad_(), d, reveal).mean()
        (grad,) = torch.autograd.grad(loss, t)
        candidate = (t.detach() - grad.sign()).clamp(0, 1)
        if torch.equal(candidate, t):
            return candidate, i
        t = candidate
    return t, len(t)
