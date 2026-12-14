"""Evaluate previously unseen last-four-move deviations without opponent information."""

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from . import lift_trust as sim
from .lift_full_probe import load


def perturbations(seed=946531):
    rng = np.random.default_rng(seed)
    z = np.arange(4)[:, None] / 3
    directions = [np.zeros((4, 4))]
    for size in (0.003, 0.015, 0.05):
        for _ in range(2):
            u, v = rng.normal(size=(2, 4)) * size
            d = (1 - z) * u + z * v
            directions.extend((d, -d))
    return np.stack(directions)


def sample(job):
    task, a, prior, reference, seed = job
    sim.local.h.restore(sim.root)
    value = np.zeros(2)
    for u in a[:-4]:
        y, done, _ = sim.local.env.advance(u[:4], u[4:])
        assert not done
        for k in range(2):
            value[k] += task.cost(y, u[:4], u[4:], k, False)
    root = sim.local.h.save()
    out = []
    for player in (0, 1):
        sl = slice(player * 4, 4 * player + 4)
        scores = []
        for d in perturbations(seed):
            sim.local.h.restore(root)
            cmds = a[-4:].copy()
            cmds[:, sl] = np.clip(cmds[:, sl] + d, -1, 1)
            v = value.copy()
            for i, u in enumerate(cmds):
                y, done, _ = sim.local.env.advance(u[:4], u[4:])
                assert not done
                for k in range(2):
                    v[k] += task.cost(y, u[:4], u[4:], k, i == 3)
            if not scores:
                np.testing.assert_allclose(v, reference, atol=1e-12, rtol=0)
            scores.append((2 * player - 1) * (v - reference) @ prior)
        out.append(scores)
    return np.asarray(out)


def run(folder, expanded=False):
    task, t, *_ = load()
    with np.load(folder / "seq-cost.npz") as data:
        controls, raw = data["controls"], data["raw"]
    with np.load(folder / "seq-solution.npz") as data:
        x, y = data["x"], data["y"]
    seed = 946531
    if expanded:
        seed = 181919
        with np.load(folder / "expanded.npz") as data:
            x, y = [
                np.column_stack((data[k][:, :-1], data[k][:, [-1]] * old))
                for k, old in [("x", x), ("y", y)]
            ]
        with np.load(folder / "extra.npz") as data:
            raw, controls = data["raw"], data["controls"]
    jobs = []
    info = []
    groups = np.unique(t.idx[:, -5])
    scores = np.zeros((len(groups), 2, len(perturbations())))
    for l, path in enumerate(t.idx):
        for i, j in np.argwhere(x[l, :, None] * y[l, None, :] > 1e-14):
            u = np.column_stack((controls[i, path, :4], controls[j, path, 4:]))
            jobs.append((task, u, t.mass[path[-1]], raw[l, i, j], seed))
            info.append((np.searchsorted(groups, path[-5]), x[l, i] * y[l, j]))
    with ProcessPoolExecutor(3 if expanded else 7, initializer=sim.initialize) as pool:
        for (k, w), v in zip(info, pool.map(sample, jobs), strict=True):
            scores[k] += w * v
    scores[:, :, 0] = 0
    selected = scores.argmax(2)
    gains = scores.max(2).sum(0)
    print(
        json.dumps(
            {
                "gains": gains.tolist(),
                "groups": groups.tolist(),
                "selected": selected.tolist(),
                "scores": scores.tolist(),
            },
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    import sys

    run(Path("runs/ilqr"), "--expanded" in sys.argv)
