"""Full native replay of feasible changes to the largest residual of each player."""

import json
import sys
from contextlib import closing
from pathlib import Path

import numpy as np

from .lift_correct import metrics
from .lift_trial_ilqr import Local, make_engine, model, scenario, setup


def replay(folder, name):
    task, t, *_ = setup(folder)
    with np.load(folder / name) as load:
        data = dict(load)
    info = metrics(t, task, **data)
    a = data["a"]
    fn, s = model(t, task, **data)
    g = t.backward(a, fn, info["damping"], s).gradient
    r = a - np.clip(a - g / s * np.r_[np.ones(4), -np.ones(4)], -1, 1)
    out = {}
    with closing(make_engine(task)) as env:
        env.reset(scenario(940001)[0], 0)
        local = Local(env)
        initial = local.h.save()
        for player in range(2):
            e, j = np.unravel_index(
                abs(r[:, 4 * player : 4 * player + 4]).argmax(), (t.n, 4)
            )
            j += 4 * player
            paths = np.argwhere(t.idx == e)
            k = paths[0, 1]
            assert np.all(paths[:, 1] == k)
            local.h.restore(initial)
            for u in a[t.idx[paths[0, 0], :k]]:
                local.advance(u)
            snap = local.h.save()

            def cost(delta, paths=paths, snap=snap, k=k, j=j, e=e):
                total = 0.0
                for leaf, _ in paths:
                    local.h.restore(snap)
                    seq = a[t.idx[leaf, k:]]
                    seq[0, j] += delta
                    assert abs(seq).max() <= 1.0
                    last = t.idx[leaf, -1]
                    for l, u in enumerate(seq, k):
                        y, done, _ = env.advance(u[:4], u[4:])
                        assert not done
                        for kind in range(2):
                            total += (
                                t.reach[last]
                                * t.post[last, kind]
                                * task.cost(y, u[:4], u[4:], kind, l == task.steps - 1)
                            )
                    if delta == 0.0:
                        np.testing.assert_allclose(
                            y[:6], data["X"][last, -6:], atol=1e-12, rtol=0
                        )
                return total / t.reach[e]

            v = cost(0.0)
            rows = []
            for h in (1e-4, 1e-5, 1e-6, 1e-7, 2e-8):
                for d in (-h, h):
                    if abs(a[e, j] + d) > 1:
                        continue
                    diff = cost(d) - v
                    rows.append([d, diff / d, (-1 if player == 0 else 1) * diff])
            out[f"P{player + 1}"] = {
                "edge": int(e),
                "move": int(k) + 1,
                "component": int(j) % 4 + 1,
                "reach": t.reach[e],
                "gradient": g[e, j],
                "probes": rows,
                "best_gain": max([0.0] + [row[2] for row in rows]),
            }
    return {"source": name, "metrics": info, "witnesses": out}


if __name__ == "__main__":
    print(json.dumps(replay(Path("runs/ilqr"), sys.argv[1]), indent=2, allow_nan=False))
