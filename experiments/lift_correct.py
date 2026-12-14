"""Re-linearize changed native suffixes and check the whole ordered tree."""

import json
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
from pathlib import Path

import numpy as np

from .lift_trial_ilqr import Local, make_engine, model, scenario, setup


def suffix(arg):
    folder, leaf, rank, n = arg
    task, t, *_ = setup(folder)
    c = json.loads((folder / f"curvature-{leaf}.json").read_text())
    k = c["move"] - 1
    path = t.idx[leaf]
    with np.load(folder / "local-0.0625.npz") as d:
        a = d["a"]
        X = d["X"]
    assert np.count_nonzero(path[k] == t.idx) == 1
    a[path[k], c["component"]] += c["delta"]
    rows = []
    with closing(make_engine(task)) as env:
        env.reset(scenario(940001)[0], 0)
        local = Local(env)
        for i, e in enumerate(path):
            if i >= k and (i - k) % n == rank:
                A, B, x = local.linearize(a[e], None)
                rows.append((e, a[e], A, B, x))
            else:
                x = local.advance(a[e])
            if i < k:
                np.testing.assert_allclose(x, X[e], rtol=0, atol=1e-12)
    return rows


def metrics(t, task, a, A, B, X):
    edge, scale = model(t, task, a, A, B, X)
    for damping in (0, 1, 10, 100, 1000, 10000):
        try:
            step = t.backward(a, edge, damping, scale)
            break
        except ArithmeticError:
            continue
    else:
        raise ArithmeticError("No regularized backward step")
    r = a - np.clip(a - step.gradient / scale * np.r_[np.ones(4), -np.ones(4)], -1, 1)
    e, j = np.unravel_index(abs(r).argmax(), r.shape)
    return {
        "weighted": float(np.sqrt(t.reach @ (r**2 @ scale))),
        "max": step.residual,
        "p1": float(abs(r[:, :4]).max()),
        "p2": float(abs(r[:, 4:]).max()),
        "edge": int(e),
        "component": int(j),
        "paths": np.argwhere(t.idx == e).tolist(),
        "damping": damping,
    }


if __name__ == "__main__":
    folder = Path("runs/ilqr")
    task, t, *_ = setup(folder)
    with np.load(folder / "local-0.0625.npz") as d:
        data = dict(d)
    with ProcessPoolExecutor(4) as pool:
        for rows in pool.map(
            suffix, [(folder, l, r, 2) for l in (8, 9) for r in range(2)]
        ):
            for e, *row in rows:
                for key, x in zip(("a", "A", "B", "X"), row, strict=True):
                    data[key][e] = x
    print(metrics(t, task, **data))
    np.savez(folder / "corrected.npz", **data)
