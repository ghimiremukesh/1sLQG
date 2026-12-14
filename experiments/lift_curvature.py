"""Native conditional coordinate roots and curvature on unique lift suffixes."""

import json
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

from .lift_trial_ilqr import Local, make_engine, model, scenario, setup


def probe(leaf):
    folder = Path("runs/ilqr")
    task, t, *_ = setup(folder)
    with np.load(folder / "local-0.0625.npz") as d:
        a, A, B, X = [d[k] for k in ("a", "A", "B", "X")]
    fn, scale = model(t, task, a, A, B, X)
    grad = t.backward(a, fn, scale=scale).gradient
    path = t.idx[leaf]
    k, j = np.unravel_index(abs(grad[path] / scale).argmax(), (len(path), 8))
    assert j < 4 and np.count_nonzero(t.idx == path[k]) == 1
    seq = a[path[k:]]
    with closing(make_engine(task)) as env:
        env.reset(scenario(940001)[0], 0)
        local = Local(env)
        for u in a[path[:k]]:
            local.advance(u)
        snap = local.h.save()

        def value(delta):
            local.h.restore(snap)
            controls = seq.copy()
            controls[0] += delta
            assert abs(controls).max() < 1
            for u in controls:
                y, done, _ = env.advance(u[:4], u[4:])
                assert not done
            if not np.any(delta):
                np.testing.assert_allclose(y[:6], X[path[-1], -6:], atol=1e-12, rtol=0)
            return sum(
                t.post[path[-1], i]
                * task.cost(y, controls[-1, :4], controls[-1, 4:], i, True)
                for i in range(2)
            ) + 0.5 * ((controls[0] ** 2) @ (scale * np.r_[np.ones(4), -np.ones(4)]))

        assert len(seq) > 1
        eye = np.eye(8)

        def slopes(z, i, h):
            v = value(z)
            r = (value(z + h * eye[i]) - v) / h
            l = (v - value(z - h * eye[i])) / h
            return (r + l) / 2, (r - l) / h

        def root(d):
            g = slopes(d * eye[j], j, 1e-7)[0]
            print(leaf, d, g, flush=True)
            return g

        g, H = slopes(np.zeros(8), j, 1e-7)
        assert H > 0
        for factor in (1, 2, 4, 8, 16, 32):
            hi = -factor * g / H
            if root(hi) * g <= 0:
                break
        else:
            raise ArithmeticError("No bracket")
        d = brentq(root, 0.0, hi, xtol=1e-11)
        results = {}
        for name, z in [("before", np.zeros(8)), ("after", d * eye[j])]:
            results[name] = [
                [slopes(z, i, h) for i in range(8)] for h in (1e-6, 1e-7, 2e-8)
            ]
        out = dict(
            leaf=leaf,
            move=int(k + 1),
            component=int(j),
            delta=d,
            cost_change=value(d * eye[j]) - value(np.zeros(8)),
            **results,
        )
        (folder / f"curvature-{leaf}.json").write_text(
            json.dumps(out, indent=2, allow_nan=False)
        )
        return out["cost_change"]


if __name__ == "__main__":
    with ProcessPoolExecutor(2) as pool:
        print(list(pool.map(probe, [8, 9])))
