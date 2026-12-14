"""Independent support replay and tree dynamic programming for the finite game."""

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from . import lift_trust as sim
from .lift_cut import cut
from .lift_full_probe import load
from .lift_sequence import DEPTHS


def check(t, raw, x, y, extra=False):
    m = t.mass[t.idx[:, -1]]
    expected = np.einsum("lijk,lk->lij", raw, m)
    for plan in (x, y):
        assert plan.min() >= -1e-10
        np.testing.assert_allclose(plan.sum(1), 1, rtol=0, atol=1e-10)
        if extra:
            np.testing.assert_allclose(plan[:, -1], plan[0, -1], atol=1e-10)
        for k, depth in enumerate(DEPTHS):
            for e in np.unique(t.idx[:, depth]):
                block = plan[t.idx[:, depth] == e, 1 + k * 13 : 1 + (k + 1) * 13]
                np.testing.assert_allclose(block - block[0], 0, atol=1e-10)
    value = float(np.einsum("lij,li,lj", np.nan_to_num(expected), x, y))
    gaps = []
    for p, opponent in enumerate((y, x)):
        mat = expected if p == 0 else expected.transpose(0, 2, 1)
        assert np.isfinite(mat.transpose(0, 2, 1)[opponent > 1e-12]).all()
        vals = np.einsum("lij,lj->li", np.nan_to_num(mat), opponent)
        change = np.zeros((len(DEPTHS), 13, t.n))
        for k, depth in enumerate(DEPTHS):
            for l, path in enumerate(t.idx):
                change[k, :, path[depth]] += (2 * p - 1) * (
                    vals[l, 1 + k * 13 : 1 + (k + 1) * 13] - vals[l, 0]
                )
        improvement, _ = cut(t, change, DEPTHS)
        if extra:
            improvement = max(
                improvement, (2 * p - 1) * (vals[:, -1] - vals[:, 0]).sum()
            )
        gaps.append(float(improvement + (2 * p - 1) * (vals[:, 0].sum() - value)))
    return value, gaps


def replay(job):
    task, commands, expected = job
    sim.local.h.restore(sim.root)
    value = np.zeros(2)
    missed = 0
    for k, u in enumerate(commands):
        y, done, info = sim.local.env.advance(u[:4], u[4:])
        assert not done
        missed += 1 - info["both_grasped"]
        for kind in range(2):
            value[kind] += task.cost(y, u[:4], u[4:], kind, k + 1 == task.steps)
    np.testing.assert_allclose(value, expected, atol=1e-12, rtol=0)
    return float(abs(value - expected).max()), missed / task.steps


def run(folder, sid=940001):
    task, t, *_ = load()
    if sid == 940002:
        from .lift_transfer import setup

        task, t = setup()
    with np.load(folder / "seq-cost.npz") as data:
        assert int(data["sid"]) == sid
        raw, controls = data["raw"], data["controls"]
    with np.load(folder / "seq-solution.npz") as data:
        x, y = data["x"], data["y"]
    value, gaps = check(t, raw, x, y)
    return support(task, t, raw, controls, x, y, value, gaps, sid)


def support(task, t, raw, controls, x, y, value, gaps, sid):
    jobs = []
    mass = []
    for l, path in enumerate(t.idx):
        for i, j in np.argwhere(x[l, :, None] * y[l, None, :] > 1e-14):
            u = np.column_stack((controls[i, path, :4], controls[j, path, 4:]))
            jobs.append((task, u, raw[l, i, j]))
            mass.append(t.reach[path[-1]] * x[l, i] * y[l, j])
    np.testing.assert_allclose(sum(mass), 1, atol=1e-10, rtol=0)
    with ProcessPoolExecutor(6, initializer=sim.initialize, initargs=(sid,)) as pool:
        errors, lost = zip(*pool.map(replay, jobs), strict=True)
    row = {
        "value": value,
        "gaps": gaps,
        "pairs": len(jobs),
        "max_error": max(errors),
        "lost": float(np.dot(mass, lost)),
    }
    print(json.dumps(row))


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--second", action="store_true")
    second = parser.parse_args().second
    run(
        Path("runs/ilqr/second" if second else "runs/ilqr"),
        940002 if second else 940001,
    )
