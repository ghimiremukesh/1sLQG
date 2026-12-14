"""Held-out deviation search and physical-path replay. Run in JAX environment."""

import sys
from pathlib import Path

import numpy as np

from .one_dual import Neural
from .one_policy import command


def physical(a, w, r):
    """Replay the triangular transformation in NumPy and retain physical paths."""
    x = np.tile(a.x, (2, 1))
    z = np.zeros((2, 2))
    us = []
    vs = []
    for t, e in enumerate(r.reshape(a.u.shape).transpose(1, 0, 2)):
        v = command(a, w, t, x, z)
        u = np.array(
            [a.gains[t, i] @ np.r_[x[i], 1] + a.W[t, i] @ e[i] for i in range(2)]
        )
        us.append(u)
        vs.append(v)
        for i in range(2):
            z[:, i] -= ((u @ a.R[i] * u).sum(1) - (v @ a.S[i] * v).sum(1)) / 2
        x = x @ a.A.T + u @ a.B.T + v @ a.C.T
    y = np.c_[x, np.ones(2)]
    return (
        np.array([xi @ M @ xi / 2 for xi, M in zip(y, a.P, strict=True)])
        - z.diagonal(),
        np.stack(us, 1),
        np.stack(vs, 1),
    )


def encode(a, w, u):
    x = np.tile(a.x, (2, 1))
    z = np.zeros((2, 2))
    r = []
    for t, b in enumerate(u.transpose(1, 0, 2)):
        v = command(a, w, t, x, z)
        r.append(
            [
                np.linalg.solve(a.W[t, i], b[i] - a.gains[t, i] @ np.r_[x[i], 1])
                for i in range(2)
            ]
        )
        for i in range(2):
            z[:, i] -= ((b @ a.R[i] * b).sum(1) - (v @ a.S[i] * v).sum(1)) / 2
        x = x @ a.A.T + b @ a.B.T + v @ a.C.T
    return np.stack(r, 1).reshape(2, -1)


def audit(folder, name):
    a = Neural(np.load(folder / f"{name}.npz"))
    d = np.load(folder / f"{name}-net.npz")
    saved = []
    ref = np.load(f"results/simultaneous/security/{name}.npz")
    plans = np.stack([ref["plans"][ref["types"] == i] for i in range(2)], 1)

    prev = None
    for step, w in zip(d["steps"], d["w"], strict=True):
        r = a.starts(16, 30271 + int(step))
        if prev is not None:
            r[:, 1] = prev
        for index, path in enumerate(plans):
            r[:, index + 2] = encode(a, w, path)
        c, y = a.attack(w, r, 180)
        ids = c.argmin(1)
        best = y[np.arange(2), ids]
        # Individual optimization to avoid a shared stopping condition across starts.
        cp, yp = a.attack(w, best[:, None], 350)
        prev = yp[:, 0]
        levels, u, v = physical(a, w, prev)
        np.testing.assert_allclose(levels, cp[:, 0], atol=1e-10, rtol=1e-9)
        (_, _), g = a.value_grad(w, yp)
        saved.append((levels, u, v, np.max(abs(np.asarray(g)), axis=(1, 2))))
        print(name, step, a.p @ levels, saved[-1][-1], flush=True)
    l, u, v, g = map(np.stack, zip(*saved, strict=True))
    np.savez_compressed(
        folder / f"{name}-audit.npz",
        steps=d["steps"],
        levels=l,
        u=u,
        v=v,
        gradient=g,
        scale=a.scale,
        center=a.center,
        money=a.money,
        vscale=a.vscale,
    )


if __name__ == "__main__":
    for name in sys.argv[2:]:
        audit(Path(sys.argv[1]), name)
