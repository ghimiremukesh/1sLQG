"""Verify the worst native candidate command directly using its unique leaf."""

from contextlib import closing
from pathlib import Path

import numpy as np

from .lift_trial_ilqr import Local, make_engine, model, scenario, setup


def check(folder):
    task, tree, *_ = setup(folder)
    with np.load(folder / "local-0.0625.npz") as data:
        a, A, B, X = [data[k] for k in ("a", "A", "B", "X")]
    edge, scale = model(tree, task, a, A, B, X)
    s = tree.backward(a, edge, scale=scale)
    err = a - np.clip(
        a - s.gradient / scale * np.r_[np.ones(4), -np.ones(4)], -1.0, 1.0
    )
    e, j = np.unravel_index(abs(err).argmax(), err.shape)
    ((leaf, k),) = np.argwhere(tree.idx == e)
    if j >= 4:
        raise ArithmeticError("Expected a P1 coordinate")
    path = tree.idx[leaf]
    # Open-loop partial with all other commands fixed, including later ones.
    tangent = B[e, :, j]
    for child in path[k + 1 :]:
        tangent = A[child] @ tangent
    gn = scale[j] + tangent[-6:] @ task.Q[0, :6, :6] @ tangent[-6:]
    print("fixed-command iLQR curvature", gn)
    with closing(make_engine(task)) as env:
        env.reset(scenario(940001)[0], 0)
        local = Local(env)
        for u in a[path[:k]]:
            local.advance(u)
        snap = local.h.save()

        def cost(delta):
            local.h.restore(snap)
            seq = a[path[k:]]
            seq[0, j] += delta
            assert abs(seq).max() < 1
            total = np.zeros(2)
            for t, u in enumerate(seq, k):
                y, done, _ = env.advance(u[:4], u[4:])
                assert not done
                total += [
                    task.cost(y, u[:4], u[4:], i, t + 1 == task.steps) for i in range(2)
                ]
            if delta == 0:
                np.testing.assert_allclose(y[:6], X[path[-1], -6:], atol=1e-12, rtol=0)
            return total @ tree.post[path[-1]]

        v = cost(0.0)
        print(
            "leaf, move, component, reach, command, prediction",
            leaf,
            k + 1,
            j + 1,
            tree.reach[e],
            a[e, j],
            s.gradient[e, j],
        )
        for eps in (1.0e-6, 1.0e-7, 2.0e-8):
            right = (cost(eps) - v) / eps
            left = (v - cost(-eps)) / eps
            print(eps, right, left, "second difference", (right - left) / eps)


if __name__ == "__main__":
    check(Path("runs/ilqr"))
