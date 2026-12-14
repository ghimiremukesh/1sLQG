"""Full native replay of feasible changes to the largest residual of each player."""

import json
import sys
from contextlib import closing
from pathlib import Path

import numpy as np

from oslqg_bench.lq.tree_ilqr import Tree
from oslqg_bench.tasks import make_task

from .lift_correct import metrics
from .lift_trial_ilqr import Local, make_engine, model, scenario, setup


def extract(folder, name):
    task, t, *_ = setup(folder)
    with np.load(folder / name) as load:
        data = dict(load)
    info = metrics(t, task, **data)
    a = data["a"]
    fn, s = model(t, task, **data)
    g = t.backward(a, fn, info["damping"], s).gradient
    return task, t, a, data["X"][:, -6:], g, s, name, info


def replay(folder, name):
    return verify(*extract(folder, name))


def archive(folder, name, output):
    _, _, a, pose, g, _, _, info = extract(folder, name)
    np.savez_compressed(output, a=a, pose=pose, g=g, metrics=json.dumps(info))


def verify(task, t, a, pose, g, s, name, info):
    assert a.shape == g.shape == (t.n, 8) and abs(a).max() <= 1
    r = a - np.clip(a - g / s * np.r_[np.ones(4), -np.ones(4)], -1, 1)
    np.testing.assert_allclose(
        [abs(r[:, :4]).max(), abs(r[:, 4:]).max(), np.sqrt(t.reach @ (r**2 @ s))],
        [info["p1"], info["p2"], info["weighted"]],
        rtol=1e-12,
    )
    out = {}
    with closing(make_engine(task)) as env:
        env.reset(scenario(940001)[0], 0)
        local = Local(env)
        initial = local.h.save()
        snaps = {-1: initial}
        for edge, parent in enumerate(t.parent):
            local.h.restore(snaps[parent])
            actual = local.advance(a[edge])[-6:]
            np.testing.assert_allclose(actual, pose[edge], atol=1e-12, rtol=0)
            snaps[edge] = local.h.save()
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
                            y[:6], pose[last], atol=1e-12, rtol=0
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


def from_archive(file):
    task = make_task("manipulation")
    with np.load("results/diagnostics/lift-rejected.npz") as src:
        t = Tree(src["idx"], src["m"], 4)
    s = task.dt * np.r_[task.R[0].diagonal(), task.S[0].diagonal()]
    with np.load(file) as d:
        return verify(
            task,
            t,
            d["a"],
            d["pose"],
            d["g"],
            s,
            str(file),
            json.loads(str(d["metrics"])),
        )


if __name__ == "__main__":
    folder = Path("runs/ilqr")
    if sys.argv[1] == "--archive":
        archive(folder, sys.argv[2], sys.argv[3])
        report = from_archive(sys.argv[3])
    elif sys.argv[1] == "--replay":
        report = from_archive(sys.argv[2])
    else:
        report = replay(folder, sys.argv[1])
    print(json.dumps(report, indent=2, allow_nan=False))
