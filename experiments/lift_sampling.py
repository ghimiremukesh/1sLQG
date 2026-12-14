"""Predictive sampling of unilateral changes in the ordered native lift tree."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from . import lift_trust as sim
from .lift_trial_ilqr import setup


def sample(args):
    task, edge, parent, prefix, ids, times, a, pose, mass, seed, pop = args
    sim.local.h.restore(sim.root)
    for u in prefix:
        sim.local.advance(u)
    root = sim.local.h.save()

    def cost(commands, verify=False):
        snaps = {edge: root}
        value = 0.0
        for b, j, u, ref, m, k in zip(
            ids, parent, commands, pose, mass, times, strict=True
        ):
            sim.local.h.restore(snaps[j])
            y, done, _ = sim.local.env.advance(u[:4], u[4:])
            if done:
                raise ArithmeticError("Unexpected termination")
            if verify:
                np.testing.assert_allclose(y[:6], ref, atol=1e-12, rtol=0)
            value += sum(
                m[i] * task.cost(y, u[:4], u[4:], i, k == task.steps - 1)
                for i in range(2)
            )
            snaps[b] = sim.local.h.save()
        return float(value)

    baseline = cost(a, True)
    rng = np.random.default_rng(seed)
    result = []
    for player in (0, 1):
        sl = slice(4 * player, 4 * player + 4)
        sign = 1 if player else -1
        incumbent = a.copy()
        best = 0.0
        history = []
        for scale in (0.1, 0.03, 0.01, 0.003):
            center = incumbent.copy()
            for _ in range(pop):
                candidate = center.copy()
                knots = rng.normal(size=(2, 4)) * scale
                interp = ((times - times.min()) / (times.max() - times.min()))[:, None]
                candidate[:, sl] = np.clip(
                    center[:, sl] + (1 - interp) * knots[0] + interp * knots[1], -1, 1
                )
                gain = sign * (cost(candidate) - baseline)
                if gain > best:
                    best, incumbent = gain, candidate
            history.append(best)
        np.testing.assert_allclose(
            sign * (cost(incumbent) - baseline), best, rtol=0, atol=1.0e-13
        )
        result.append((incumbent[:, sl], history))
    return ids, result


def run(folder, start, out, workers, pop):
    task, t, *_ = setup(folder)
    with np.load(folder / start) as d:
        a, pose = d["a"], d["X"][:, -6:]
    jobs = []
    # Changes depend only on the history through move 28.
    for e in np.unique(t.idx[:, -5]):
        paths = t.idx[t.idx[:, -5] == e]
        ids = np.unique(paths[:, -4:])
        jobs.append(
            (
                task,
                int(e),
                t.parent[ids],
                a[paths[0, :-4]],
                ids,
                t.depth[ids],
                a[ids],
                pose[ids],
                t.reach[ids, None] * t.post[ids],
                605 + int(e),
                pop,
            )
        )
    assert np.array_equal(
        np.sort(np.concatenate([job[4] for job in jobs])), np.flatnonzero(t.depth >= 28)
    )
    history = np.zeros((2, 4))
    controls = a.copy()
    with ProcessPoolExecutor(workers, initializer=sim.initialize) as pool:
        for ids, players in pool.map(sample, jobs):
            for player, (commands, gains) in enumerate(players):
                controls[ids, player * 4 : player * 4 + 4] = commands
                history[player] += gains
    print(
        json.dumps(
            {
                "start": start,
                "groups": len(jobs),
                "population": pop,
                "ordered_response_gains": history.tolist(),
            }
        ),
        flush=True,
    )
    np.savez(folder / out, a=a, separate=controls, history=history)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--start", default="shared.npz")
    p.add_argument("--out", default="sample.npz")
    p.add_argument("--pop", type=int, default=12)
    run(Path("runs/ilqr"), **vars(p.parse_args()))
