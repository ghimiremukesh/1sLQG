"""Joint native coordinate search with replay and full-tree acceptance."""

import argparse
import json
from contextlib import closing
from pathlib import Path

import numpy as np
from scipy.stats import qmc

from .lift_correct import metrics
from .lift_trial_ilqr import Local, make_engine, model, scenario, setup


def probe(local, root, t, task, base, info):
    e = info["edge"]
    leaves, moves = np.where(t.idx == e)
    k = moves[0]
    assert np.all(moves == k)
    path = t.idx[leaves[0]]
    edges = np.unique(t.idx[leaves, k:])
    last = t.idx[leaves, -1]
    weights = t.reach[last] / t.reach[e]
    np.testing.assert_allclose(weights.sum(), 1.0)
    fn, s = model(t, task, **base)
    g = t.backward(base["a"], fn, info["damping"], s).gradient[e]
    pair = [np.argmax(abs(g[:4])), 4 + np.argmax(abs(g[4:]))]
    local.h.restore(root)
    for u in base["a"][path[:k]]:
        local.advance(u)
    snap = local.h.save()

    sign = np.r_[np.ones(4), -np.ones(4)]
    z = t.post[last] @ task.q[:, :6]

    def loss(d):
        u = base["a"][e].copy()
        u[pair] += d
        if abs(u).max() > 1:
            return np.nan
        snaps = {t.parent[e]: snap}
        poses = {}
        for b in edges:
            local.h.restore(snaps[t.parent[b]])
            poses[b] = local.advance(u if b == e else base["a"][b])[-6:]
            snaps[b] = local.h.save()
        y = np.stack([poses[b] for b in last])
        return 0.5 * (u * u) @ (sign * s) + weights @ np.sum(
            (0.5 * y @ task.Q[0, :6, :6] + z) * y, axis=1
        )

    def slope(d, h):
        return np.array(
            [(loss(d + h * v) - loss(d - h * v)) / (2 * h) for v in np.eye(2)]
        )

    pts = qmc.Sobol(3, scramble=True, seed=100 + e).random_base2(5)
    deltas = (pts[:, :2] * 2 - 1) * 10 ** (-6 + 4 * pts[:, 2, None])
    merit = [np.linalg.norm(slope(d, 1e-7) / s[pair]) for d in deltas]
    for i in np.argsort(merit)[:3]:
        d = deltas[i]
        fine = slope(d, 2e-8)
        if not np.isfinite(fine).all() or np.linalg.norm(
            fine / s[pair]
        ) >= np.linalg.norm(g[pair] / s[pair]):
            continue
        local.h.restore(snap)
        trial = {key: v.copy() for key, v in base.items()}
        trial["a"][e, pair] += d
        snaps = {t.parent[e]: snap}
        for b in edges:
            local.h.restore(snaps[t.parent[b]])
            trial["A"][b], trial["B"][b], trial["X"][b] = local.linearize(
                trial["a"][b], None
            )
            snaps[b] = local.h.save()
        check = metrics(t, task, **trial)
        row = dict(
            edge_before=e,
            pair=list(map(int, pair)),
            shift=d.tolist(),
            probe=fine.tolist(),
            **check,
        )
        print(json.dumps(row), flush=True)
        if check["weighted"] < info["weighted"] and check["max"] < info["max"]:
            return trial, check
    return None, None


def run(folder, start, steps, output):
    task, t, *_ = setup(folder)
    with np.load(folder / start) as data:
        base = dict(data)
    info = metrics(t, task, **base)
    with closing(make_engine(task)) as env:
        env.reset(scenario(940001)[0], 0)
        local = Local(env)
        root = local.h.save()
        for _ in range(steps):
            if info["max"] < 1e-9:
                break
            trial, check = probe(local, root, t, task, base, info)
            if trial is None:
                break
            base, info = trial, check
            np.savez(folder / output, **base)
            print("accepted", info, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--start", default="corrected.npz")
    p.add_argument("--steps", type=int, default=6)
    p.add_argument("--output", default="pair.npz")
    run(Path("runs/ilqr"), **vars(p.parse_args()))
