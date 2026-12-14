"""Trace the first-order chain along one observed counterfactual."""

import json
from contextlib import closing
from pathlib import Path

import numpy as np

from .lift_ilqr import Local
from .lift_trial_ilqr import make_engine, scenario, setup


def trace(folder, leaf, depth, component, h, source="audit-pose-8.npz"):
    task, t, *_ = setup(folder)
    path = t.idx[leaf]
    with np.load(folder / source) as d:
        a, A, B, X = [d[k][path] for k in ("a", "A", "B", "X")]
    z = task.Q[0, :6, :6] @ X[-1, -6:] + t.post[path[-1]] @ task.q[:, :6]
    s = task.dt * np.r_[task.R[0].diagonal(), -task.S[0].diagonal()]
    direct = s[component] * a[depth, component]
    with closing(make_engine(task)) as env:
        env.reset(scenario(940001)[0], 0)
        local = Local(env)
        for u in a[:depth]:
            local.advance(u)
        root = local.h.save()

        def replay(delta):
            local.h.restore(root)
            controls = a[depth:].copy()
            controls[0, component] += delta
            return [local.advance(u) for u in controls]

        plus, minus = replay(h), replay(-h)
        native = [local.diff(x, y) / (2 * h) for x, y in zip(plus, minus, strict=True)]
    adj = np.zeros(A.shape[1])
    adj[-6:] = z
    rows = []
    for k in reversed(range(depth, len(a))):
        predicted = B[k, :, component] if k == depth else A[k] @ native[k - depth - 1]
        actual = native[k - depth]
        rows.append(
            [
                k + 1,
                float(adj @ (predicted - actual)),
                float(np.linalg.norm(predicted - actual)),
                float(np.linalg.norm(actual)),
                float(abs(A[k]).max()),
            ]
        )
        if k > depth:
            adj = adj @ A[k]
    local_slope = float(direct + adj @ B[depth, :, component])
    forward = float(direct + z @ native[-1][-6:])
    np.testing.assert_allclose(
        local_slope - forward, sum(row[1] for row in rows), atol=1e-10
    )
    return {"adjoint": local_slope, "replay": forward, "steps": rows[::-1]}


if __name__ == "__main__":
    print(
        json.dumps(
            [trace(Path("runs/ilqr"), 9, k, j, 1e-7) for k, j in [(14, 0), (15, 5)]],
            indent=2,
        )
    )
