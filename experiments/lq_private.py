"""Single-state full-duration primal diagnostics for private curvature.

One history remains unresolved at each move. A separating branch reveals
one type. Its entire remaining Riccati solution is cached. Alternating which
type can separate is a restriction on the policy, never a horizon cutoff.
"""

import json

import torch

from oslqg_bench.lq.tree.riccati_tree import _local_lq_saddle_batched
from oslqg_bench.tasks import PlanningGame, make_task

from .lq_audit import DT

# Recorded validation scenario 900001. No simulator installation is required.
INITIAL = {
    "cartpole": [
        -0.04238381408640201,
        -0.014501492463910415,
        -0.02145446548668163,
        -0.03677244598373706,
    ],
    "flight-landing": [
        -0.3539070512691216,
        -0.5616011939711284,
        0.7328364276106547,
        0,
        0,
        0,
        0.29058204321301034,
        -0.5253996665448546,
        0.7240890705566695,
        0,
        0,
        0,
    ],
}


def setup(name):
    task = make_task(name)
    g = PlanningGame(task, task.steps, "cpu").double()
    g.dtype = DT
    for attr in ("A", "B1", "B2", "Q", "R", "S", "q", "c"):
        getattr(g, attr).copy_(torch.tensor(getattr(task, attr), dtype=DT))
    return g, g.A.new_tensor(INITIAL[name]), g.default_prior()


def step(g, P, r, c, R, S):
    torch.linalg.cholesky(g.cfg.tau * R + g.B1.T @ P @ g.B1)
    torch.linalg.cholesky(g.cfg.tau * S - g.B2.T @ P @ g.B2)
    return _local_lq_saddle_batched(g.A, g.B1, g.B2, g.cfg.tau, R, S, P, r, c)[:3]


def informed(g):
    z = g.Q, g.q, g.c
    out = []
    for _ in range(g.cfg.K):
        z = step(g, *z, g.R, g.S)
        out.append(z)
    return out


def objective(g, x, p, cache, hazard, types):
    # Batch independent initializations. Arrival masses are conditioned
    # on no separation to date. The other type always continues.
    choices = torch.nn.functional.one_hot(types, 2).to(x)
    keep = 1 - choices * hazard[..., None]
    joint = p * keep.cumprod(0)
    mass = joint.sum(-1)
    old = torch.cat([torch.ones_like(mass[:1]), mass[:-1]])
    weight = mass / old
    post = joint / mass[..., None]

    def mix(b, t):
        return (b @ t.flatten(1)).reshape(*b.shape[:-1], *t.shape[1:])

    R, S = mix(post, g.R), mix(post, g.S)
    z = tuple(mix(post[-1], a) for a in (g.Q, g.q, g.c[:, None]))
    z = z[0], z[1], z[2].flatten()
    for j, known in enumerate(cache):
        k = g.cfg.K - 1 - j
        cont = step(g, *z, R[k], S[k])
        z = tuple(
            torch.lerp(a[types[k]], b, weight[k].view(-1, *([1] * (b.ndim - 1))))
            for a, b in zip(known, cont, strict=True)
        )
    P, r, c = z
    return 0.5 * (P @ x) @ x + r @ x + c


def lower(g, x, p):
    """Optimize a common open-loop P2 sequence, then re-evaluate it by backward LQR."""
    K = g.cfg.K
    powers = torch.stack(
        [torch.linalg.matrix_power(g.A, j) for j in reversed(range(K))]
    )
    U, V = [(powers @ B).transpose(0, 1).flatten(1) for B in (g.B1, g.B2)]
    y = torch.linalg.matrix_power(g.A, K) @ x
    H = f = 0.0
    for w, Q, q, R, S in zip(p, g.Q, g.q, g.R, g.S, strict=True):
        eye = torch.eye(K, dtype=DT)
        A = g.cfg.tau * torch.kron(eye, R) + U.T @ Q @ U
        torch.linalg.cholesky(A)
        B = U.T @ Q @ V
        D = V.T @ Q @ V - g.cfg.tau * torch.kron(eye, S)
        G = V.T - B.T @ torch.linalg.solve(A, U.T)
        H = H + w * (D - B.T @ torch.linalg.solve(A, B))
        f = f + w * G @ (Q @ y + q)
    H = 0.5 * (H + H.T)
    torch.linalg.cholesky(-H)
    v = -torch.linalg.solve(H, f).reshape(K, -1)
    P, r, c = g.Q, g.q, g.c
    for a in reversed(v):
        t = g.B2 @ a
        c = c + 0.5 * (P @ t) @ t + r @ t - 0.5 * g.cfg.tau * (g.S @ a) @ a
        r = r + P @ t
        M = g.cfg.tau * g.R + g.B1.T @ P @ g.B1
        torch.linalg.cholesky(M)
        F = g.B1.T @ P @ g.A
        b = r @ g.B1
        u = -torch.linalg.solve(M, b.unsqueeze(-1)).squeeze(-1)
        c = c + 0.5 * (b * u).sum(-1)
        r = r @ g.A + (F.mT @ u.unsqueeze(-1)).squeeze(-1)
        P = g.A.T @ P @ g.A - F.mT @ torch.linalg.solve(M, F)
        P = 0.5 * (P + P.mT)
    return p @ (0.5 * (P @ x) @ x + r @ x + c)


def run(name, updates=300):
    g, x, p = setup(name)
    k = g.cfg.K
    cache = informed(g)
    P, r, c = cache[-1]
    immediate = p @ (0.5 * (P @ x) @ x + r @ x + c)
    types = (torch.arange(k)[:, None] + torch.arange(2)) % 2
    z = torch.nn.Parameter(
        0.1 * torch.randn(k, 2, dtype=DT, generator=torch.Generator().manual_seed(0))
        - 3.0
    )
    opt = torch.optim.Adam([z], lr=0.1)
    trace = {}
    for i in range(updates + 1):
        opt.zero_grad()
        v = objective(g, x, p, cache, z.sigmoid(), types)
        if i in (0, 100, updates):
            trace[i] = v.tolist()
        if i < updates:
            v.sum().backward()
            opt.step()
    return {
        "name": name,
        "k": k,
        "lower": lower(g, x, p).item(),
        "immediate": immediate.item(),
        "pooled": objective(g, x, p, cache, torch.zeros_like(z), types)[0].item(),
        "values": trace,
        "hazards": z.sigmoid().T.tolist(),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    for name in INITIAL:
        print(json.dumps(run(name)), flush=True)
