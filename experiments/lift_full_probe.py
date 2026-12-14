"""Direct multiscale replay of full-horizon unilateral gradient rays."""

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from oslqg_bench.lq.tree_ilqr import Tree
from oslqg_bench.tasks import make_task

from . import lift_trust as sim


def load():
    task = make_task("manipulation")
    with np.load("results/diagnostics/lift-rejected.npz") as f:
        t = Tree(f["idx"], f["m"], 4)
    with np.load("results/diagnostics/lift-trust/candidate.npz") as f:
        return task, t, f["a"], f["pose"], f["g"]


def rays(task, g):
    s = task.dt * np.r_[task.R[0].diagonal(), task.S[0].diagonal()]
    dirs = np.zeros((2, *g.shape))
    dirs[0, :, :4] = -g[:, :4] / s[:4]
    dirs[1, :, 4:] = g[:, 4:] / s[4:]
    return dirs / abs(dirs).max(axis=(1, 2), keepdims=True)


def play(job):
    who, h = job
    task, t, a, pose, g = load()
    d = rays(task, g)[who]
    actions = np.clip(a + h * d, -1, 1)
    snaps = {-1: sim.root}
    value = 0.0
    lost = 0.0
    for e, j in enumerate(t.parent):
        sim.local.h.restore(snaps[j])
        u = actions[e]
        x, done, detail = sim.local.env.advance(u[:4], u[4:])
        assert not done
        if not h:
            np.testing.assert_allclose(x[:6], pose[e], atol=1e-12, rtol=0)
        value += sum(
            t.mass[e, i] * task.cost(x, u[:4], u[4:], i, t.depth[e] == 31)
            for i in range(2)
        )
        lost += t.reach[e] * (1 - detail["both_grasped"]) / 32
        snaps[e] = sim.local.h.save()
    return float(value), float(lost)


def run():
    task, t, a, _pose, g = load()
    directions = rays(task, g)
    steps = [1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 0.01, 0.03, 0.1, 0.3, 0.6, 1.0]
    jobs = [(0, 0.0)] + [(i, h) for i in range(2) for x in steps for h in (-x, x)]
    with ProcessPoolExecutor(7, initializer=sim.initialize) as pool:
        scores = dict(zip(jobs, pool.map(play, jobs), strict=True))
    v, lost = scores[0, 0.0]
    result = {"baseline": v, "lost": lost, "players": []}
    best = a.copy()
    gains = []
    for i, d in enumerate(directions):
        slope = float(t.reach @ (g * d).sum(1))
        rows = []
        for x in steps:
            plus, minus = scores[i, x][0], scores[i, -x][0]
            rows.append(
                [
                    x,
                    minus,
                    plus,
                    (plus - minus) / (2 * x),
                    (plus + minus - 2 * v) / x**2,
                ]
            )
        sign = 2 * i - 1
        gain, h = max(
            [(0.0, 0.0)]
            + [(sign * (scores[k, x][0] - v), x) for k, x in jobs if k == i]
        )
        best += np.clip(a + h * d, -1, 1) - a
        gains.append(gain)
        result["players"].append(
            {
                "slope": slope,
                "probes": rows,
                "best_step": h,
                "gain": gain,
                "lost": scores[i, h][1] if h else lost,
            }
        )
    path = Path("runs/ilqr")
    np.savez(path / "rays.npz", a=a, separate=best, history=np.array(gains)[:, None])
    (path / "rays.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    print(result, flush=True)


if __name__ == "__main__":
    run()
