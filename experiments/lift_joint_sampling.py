"""Joint native rollout search using finite minimax tables on shared suffixes."""

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from . import lift_trust as sim
from .lift_correct import metrics
from .lift_trial_ilqr import setup


def weights(score):
    v = score - score.max()
    z = np.exp(v / max(np.ptp(score) * 0.12, 1e-15))
    return z / z.sum()


def choose(payoff):
    # P1 minimizes by row and P2 maximizes by column.
    gap = payoff.max(axis=1)[:, None] - payoff.min(axis=0)[None, :]
    i, j = np.unravel_index(gap.argmin(), gap.shape)
    return i, j, gap[0, 0], gap[i, j]


def pair(pool, i, j):
    return np.column_stack((pool[i, :, :4], pool[j, :, 4:]))


def search(job):
    task, e, ids, parents, prefix, times, a, pose, mass = job
    sim.local.h.restore(sim.root)
    for u in prefix:
        sim.local.advance(u)
    root = sim.local.h.save()

    def rollout(actions, check=False, linear=False):
        snaps = {e: root}
        total = 0.0
        rows = []
        for b, j, u, k, m, x in zip(
            ids, parents, actions, times, mass, pose, strict=True
        ):
            sim.local.h.restore(snaps[j])
            if linear:
                A, B, xnew = sim.local.linearize(u, None)
                rows.append((b, A, B, xnew))
                sim.local.h.restore(snaps[j])
            y, done, _ = sim.local.env.advance(u[:4], u[4:])
            assert not done
            if check or linear:
                np.testing.assert_allclose(
                    y[:6], x if check else xnew[-6:], rtol=0, atol=1e-12
                )
            total += sum(
                m[i] * task.cost(y, u[:4], u[4:], i, k == task.steps - 1)
                for i in range(2)
            )
            snaps[b] = sim.local.h.save()
        return total, rows

    initial = rollout(a, True)[0]
    rng = np.random.default_rng(7605 + int(e))
    t = ((times - times.min()) / np.ptp(times))[:, None]
    trace = []
    for scale in (0.15, 0.1, 0.06, 0.03, 0.01, 0.003):
        noise = rng.normal(size=(4, 2, 8)) * scale
        pool = np.vstack(
            [
                a[None],
                np.clip(
                    a + (1 - t) * noise[:, 0, None, :] + t * noise[:, 1, None, :], -1, 1
                ),
            ]
        )
        table = np.empty((6, 6))

        for i in range(5):
            for j in range(5):
                table[i, j] = rollout(pair(pool, i, j))[0]
        p = weights(-table[:5, :5].max(axis=1))
        q = weights(table[:5, :5].min(axis=0))
        blend = np.column_stack(
            (
                np.einsum("i,ijk->jk", p, pool[:, :, :4]),
                np.einsum("i,ijk->jk", q, pool[:, :, 4:]),
            )
        )
        pool = np.vstack((pool, blend[None]))
        for k in range(6):
            table[k, 5] = rollout(pair(pool, k, 5))[0]
            if k < 5:
                table[5, k] = rollout(pair(pool, 5, k))[0]
        i, j, old, new = choose(table)
        a = pair(pool, i, j)
        trace.append([old, new, i, j])
    final, rows = rollout(a, linear=True)
    return ids, a, rows, initial, final, trace


def run(folder, workers=7):
    task, t, *_ = setup(folder)
    with np.load(folder / "modes.npz") as d:
        data = dict(d)
    jobs = []
    for e in np.unique(t.idx[:, -5]):
        paths = t.idx[t.idx[:, -5] == e]
        ids = np.unique(paths[:, -4:])
        jobs.append(
            (
                task,
                e,
                ids,
                t.parent[ids],
                data["a"][paths[0, :-4]],
                t.depth[ids],
                data["a"][ids],
                data["X"][ids, -6:],
                t.reach[ids, None] * t.post[ids],
            )
        )
    assert np.array_equal(
        np.sort(np.concatenate([j[2] for j in jobs])), np.flatnonzero(t.depth >= 28)
    )
    record = []
    with ProcessPoolExecutor(workers, initializer=sim.initialize) as pool:
        for ids, a, rows, initial, final, trace in pool.map(search, jobs):
            data["a"][ids] = a
            for b, A, B, x in rows:
                data["A"][b], data["B"][b], data["X"][b] = A, B, x
            record.append(
                {
                    "edge": int(ids[0]),
                    "initial": initial,
                    "final": final,
                    "trace": trace,
                }
            )
            print(len(record), flush=True)
    np.savez(folder / "joint.npz", **data)
    stats = metrics(t, task, **data)
    print(stats, flush=True)
    (folder / "joint.json").write_text(
        json.dumps(
            {"metrics": stats, "groups": record},
            default=lambda x: x.item(),
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    run(Path("runs/ilqr"))
