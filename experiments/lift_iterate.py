"""Checkpointed native tree search using full projected residuals."""

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
from pathlib import Path

import numpy as np

from .lift_correct import metrics
from .lift_trial_ilqr import Local, make_engine, model, rollout, scenario, setup


def initialize():
    global env, local, root
    from multiprocessing.util import Finalize

    from oslqg_bench.tasks import make_task

    env = make_engine(make_task("manipulation"))
    Finalize(None, env.close, exitpriority=1)
    env.reset(scenario(940001)[0], 0)
    local = Local(env)
    root = local.h.save()


def evaluate(args):
    rank, n, parent, a, X, *subset = args
    selected = None if not subset else set(subset[0])
    snaps = {-1: root}
    rows = []
    for e, j in enumerate(parent):
        local.h.restore(snaps[j])
        if (selected is None and e % n == rank) or (
            selected is not None and e in selected
        ):
            A, B, x = local.linearize(a[e], None)
            rows.append((e, A, B))
        else:
            x = local.advance(a[e])
        np.testing.assert_allclose(x, X[e], atol=1e-12, rtol=0)
        snaps[e] = local.h.save()
    return rows


def run(folder, start, workers, steps, damping, alpha):
    task, t, *_ = setup(folder)
    with np.load(folder / start) as source:
        base = dict(source)
    best = metrics(t, task, **base)
    print("start", best, flush=True)
    with (
        closing(make_engine(task)) as plant,
        ProcessPoolExecutor(workers, initializer=initialize) as pool,
    ):
        plant.reset(scenario(940001)[0], 0)
        loc = Local(plant)
        snap = loc.h.save()
        for i in range(steps):
            tic = time.monotonic()
            edge, scale = model(t, task, **base)
            if best["max"] < 1e-9:
                break
            damping = max(damping, best["damping"])
            for _ in range(12):
                try:
                    step = t.backward(base["a"], edge, damping, scale)
                    break
                except ArithmeticError:
                    damping = max(1, damping * 4)
            else:
                raise ArithmeticError("No valid step")
            a, X = rollout(loc, snap, t, base["X"], base["a"], step, alpha)
            pieces = pool.map(
                evaluate, [(k, workers, t.parent, a, X) for k in range(workers)]
            )
            rows = sorted(row for group in pieces for row in group)
            idx, A, B = map(np.stack, zip(*rows, strict=True))
            np.testing.assert_array_equal(idx, np.arange(t.n))
            candidate = {"a": a, "X": X, "A": A, "B": B}
            result = metrics(t, task, **candidate)
            accept = (
                result["weighted"] < best["weighted"] and result["max"] < best["max"]
            )
            row = dict(
                iteration=i,
                seconds=time.monotonic() - tic,
                reg=damping,
                alpha=alpha,
                accept=accept,
                **result,
            )
            print(json.dumps(row), flush=True)
            np.savez(folder / "last.npz", **candidate)
            if accept:
                base, best = candidate, result
                np.savez(folder / "accepted.npz", **base)
                alpha = min(1.0, alpha * 2)
            else:
                alpha *= 0.25
                if alpha < 1e-7:
                    break


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=5)
    p.add_argument("--steps", type=int, default=12)
    p.add_argument("--start", default="corrected.npz")
    p.add_argument("--damping", type=float, default=1)
    p.add_argument("--alpha", type=float, default=1)
    run(Path("runs/ilqr"), **vars(p.parse_args()))
