"""Re-linearize each distinct native edge before another backward pass."""

import time
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
from pathlib import Path

import numpy as np

from .lift_trial_ilqr import Local, make_engine, scenario, setup


def worker(rank, workers, folder, alpha):
    task, tree, *_ = setup(folder)
    with np.load(folder / f"trial-{alpha}.npz") as record:
        a, X = record["a"], record["X"]
    rows = []
    with closing(make_engine(task)) as env:
        env.reset(scenario(940001)[0], 0)
        local = Local(env)
        h = local.h
        snaps = {-1: h.save()}
        for e, j in enumerate(tree.parent):
            h.restore(snaps[j])
            if e % workers == rank:
                A, B, x = local.linearize(a[e], None)
                rows.append((e, A, B))
            else:
                x = local.advance(a[e])
            np.testing.assert_allclose(x, X[e], rtol=0, atol=1.0e-12)
            snaps[e] = h.save()
            if rank == 0 and e % 100 == 0:
                print("edge", e, flush=True)
    return rows


def assemble(folder, alpha, workers=4):
    start = time.perf_counter()
    with ProcessPoolExecutor(workers) as pool:
        pieces = list(
            pool.map(
                worker,
                range(workers),
                [workers] * workers,
                [folder] * workers,
                [alpha] * workers,
            )
        )
    rows = sorted(row for piece in pieces for row in piece)
    idx, A, B = map(np.stack, zip(*rows, strict=True))
    np.testing.assert_array_equal(idx, np.arange(len(idx)))
    with np.load(folder / f"trial-{alpha}.npz") as data:
        np.savez(folder / f"local-{alpha}.npz", A=A, B=B, a=data["a"], X=data["X"])
    print("elapsed", time.perf_counter() - start, flush=True)


if __name__ == "__main__":
    import sys

    assemble(Path("runs/ilqr"), float(sys.argv[1]))
