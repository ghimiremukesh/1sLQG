"""Prepare unrestricted model inputs for the standalone JAX solver."""

import sys
from pathlib import Path

import numpy as np

from .joint import DualHeads, problem


def export(name, out):
    g, x, p = problem(name)
    a = DualHeads(g, x, p)
    # Initial stabilizing linear skip. Track the mean target on separate vehicles.
    if name == "cartpole":
        heads = np.zeros(a.shape)
    else:
        P = np.tensordot(p, a.P, axes=1)
        heads = []
        for _ in range(a.K):
            F = np.linalg.solve(a.S[0] - a.C.T @ P @ a.C, a.C.T @ P @ a.A)
            heads.append(F)
            P = a.A.T @ P @ (a.A + a.C @ F)
            P = (P + P.T) * 0.5
        heads = np.stack(heads[::-1])
    # Causal bijection between unconstrained P1 sequences and innovations.
    P = a.P
    gains, inv = [], []
    for F in heads[::-1]:
        T = a.A + a.C @ F
        H = a.R + a.B.T @ P @ a.B
        inv.append(np.linalg.inv(np.linalg.cholesky(H).transpose(0, 2, 1)))
        U = -np.linalg.solve(H, a.B.T @ P @ T)
        gains.append(U)
        P = T.T @ P @ (T + a.B @ U) - F.T @ a.S @ F
        P = (P + P.transpose(0, 2, 1)) / 2
    gains = np.stack(gains[::-1])
    W = np.stack(inv[::-1])
    X = np.broadcast_to(a.x, (2, len(a.x)))
    traj = []
    u = []
    v = []
    for F, G in zip(heads, gains, strict=True):
        traj.append(X[:, :-1])
        u.append((G @ X[:, :, None])[:, :, 0])
        v.append(X @ F.T)
        X = X @ a.A.T + u[-1] @ a.B.T + v[-1] @ a.C.T
    np.testing.assert_allclose(
        a.seq.best_response(a.history(heads))[1], np.stack(u, 1), rtol=0, atol=1e-7
    )
    np.savez(
        out / f"{name}.npz",
        x=x,
        p=p,
        A=a.A[:-1, :-1],
        B=a.B[:-1],
        C=a.C[:-1],
        R=a.R,
        S=a.S,
        P=a.P,
        base=heads,
        u=np.stack(u, 1),
        v=np.stack(v, 1),
        points=traj,
        W=W,
        gains=gains,
    )


if __name__ == "__main__":
    for name in sys.argv[2:]:
        export(name, Path(sys.argv[1]))
