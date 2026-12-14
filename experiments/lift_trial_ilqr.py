"""Full ordered lift tree. Compare a local iLQR step to native directional derivatives."""

from contextlib import closing
from pathlib import Path

import numpy as np

from oslqg_bench.engines import make_engine
from oslqg_bench.lq.tree_ilqr import Tree
from oslqg_bench.rollout import scenario
from oslqg_bench.tasks import make_task

from .lift_ilqr import Local


def model(tree, task, a, A, B, X):
    n = A.shape[1]
    D = task.dt * np.r_[task.R[0].diagonal(), -task.S[0].diagonal()]
    R = np.diag(np.r_[np.zeros(n), D])
    zero = np.zeros((n, n))

    def edge(e):
        t = tree.depth[e]
        i = t if len(A) == task.steps else e
        z = np.zeros(n)
        Z = zero
        if t == task.steps - 1:
            Z = zero.copy()
            Z[-6:, -6:] = task.Q[0, :6, :6]
            z[-6:] = Z[-6:, -6:] @ X[i, -6:] + tree.post[e] @ task.q[:, :6]
        return np.column_stack([A[i], B[i]]), np.r_[np.zeros(n), D * a[e]], R, z, Z

    return edge, abs(D)


def setup(folder):
    task = make_task("manipulation")
    data = np.load("results/diagnostics/lift-rejected.npz")
    tree = Tree(data["idx"], data["m"], 4)
    d = [np.load(folder / f"zero-{eps}.npz") for eps in (1e-7, 1e-9, 1e-10)]
    A = d[2]["A"]
    A[:, :, 24:48] = d[1]["A"][:, :, 24:48]
    A[:, :, 48:72] = d[0]["A"][:, :, 48:72]
    B = d[0]["B"]
    X = d[0]["X"]
    for a in d[1:]:
        np.testing.assert_array_equal(X, a["X"])
    return task, tree, A, B, X


def rollout(local, root, tree, X, a, step, alpha):
    history = local.h
    snaps = {-1: root}
    Y = np.zeros((tree.n, X.shape[1]))
    controls = a.copy()
    for e, j in enumerate(tree.parent):
        history.restore(snaps[j])
        i = tree.depth[j] if len(X) == tree.idx.shape[1] else j
        dx = local.diff(Y[j], X[i]) if j >= 0 else np.zeros(step.gain.shape[-1])
        controls[e] = tree.command(e, step, a, dx, alpha)
        Y[e] = local.advance(controls[e])
        snaps[e] = history.save()
    return controls, Y


def initial_step(folder):
    task, tree, A, B, X = setup(folder)
    a = np.zeros((tree.n, 8))
    m, scale = model(tree, task, a, A, B, X)
    for damping in (0.0, 0.01, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0):
        try:
            step = tree.backward(a, m, damping, scale)
        except ArithmeticError as exc:
            print(damping, exc)
            continue
        print(
            "damping, residual, margin, peak offset",
            damping,
            step.residual,
            step.margin,
            abs(step.offset).max(),
        )
        if abs(step.offset).max() < 0.5:
            break
    else:
        raise ArithmeticError("No stable step")
    return task, tree, X, a, step, scale


if __name__ == "__main__":
    folder = Path("runs/ilqr")
    task, tree, X, a, step, scale = initial_step(folder)
    with closing(make_engine(task)) as env:
        env.reset(scenario(940001)[0], 0)
        local = Local(env)
        root = local.h.save()
        for alpha in (1.0, 0.25, 0.0625):
            controls, Y = rollout(local, root, tree, X, a, step, alpha)
            print(
                alpha,
                "peak control",
                abs(controls).max(),
                "terminal delta",
                abs(Y[tree.idx[:, -1], -6:] - X[-1, -6:]).max(),
                flush=True,
            )
            np.savez(
                folder / f"trial-{alpha}.npz",
                a=controls,
                X=Y,
                grad=step.gradient,
                scale=scale,
            )
