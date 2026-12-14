"""Recompute native local derivatives at a full-horizon candidate."""

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from . import lift_trust as sim
from .lift_correct import metrics
from .lift_full_probe import load


def worker(job):
    rank, n, a, pose = job
    _, t, *_ = load()
    snap = {-1: sim.root}
    rows = []
    for e, parent in enumerate(t.parent):
        sim.local.h.restore(snap[parent])
        if e % n == rank:
            A, B, x = sim.local.linearize(a[e], None)
            rows.append((e, A, B, x))
        else:
            x = sim.local.advance(a[e])
        np.testing.assert_allclose(x[-6:], pose[e], atol=1e-12, rtol=0)
        snap[e] = sim.local.h.save()
    return rows


def run(folder, source, workers):
    task, t, *_ = load()
    with np.load(folder / f"{source}.npz") as d:
        a, pose = d["a"], d["pose"]
    with ProcessPoolExecutor(workers, initializer=sim.initialize) as pool:
        rows = sorted(
            row
            for group in pool.map(
                worker, [(i, workers, a, pose) for i in range(workers)]
            )
            for row in group
        )
    ids, A, B, X = map(np.stack, zip(*rows, strict=True))
    np.testing.assert_array_equal(ids, np.arange(t.n))
    np.savez(folder / f"audit-{source}.npz", a=a, A=A, B=B, X=X)
    print(metrics(t, task, a, A, B, X))


if __name__ == "__main__":
    run(Path("runs/ilqr"), sys.argv[1], int(sys.argv[2]))
