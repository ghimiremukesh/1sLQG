"""Search independent suffix updates, including their exact shared-prefix adjoints."""

import argparse
import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
from pathlib import Path

import numpy as np
import torch

from .lift_correct import metrics
from .lift_ilqr import chain
from .lift_iterate import evaluate, initialize
from .lift_trial_ilqr import Local, make_engine, model, rollout, scenario, setup


def contributions(task, t, data):
    a, A, B, X = (data[k] for k in ["a", "A", "B", "X"])
    _fn, scale = model(t, task, **data)
    sign = np.r_[np.ones(4), -np.ones(4)]
    out = np.zeros((len(t.idx), t.n, 8))
    for l, path in enumerate(t.idx):
        last = path[-1]
        z = task.Q[0, :6, :6] @ X[last, -6:] + t.post[last] @ task.q[:, :6]
        out[l, path] = (a[path] + (chain(A[path], B[path]) @ z) * sign / scale) * (
            t.reach[last] / t.reach[path]
        )[:, None]
    return out, scale


def choose(task, t, base, trial, device, batch=8192):
    count = np.bincount(t.idx.ravel())
    for k in base:
        np.testing.assert_array_equal(base[k][count > 1], trial[k][count > 1])
    first, s = contributions(task, t, base)
    second, _ = contributions(task, t, trial)
    unique = count == 1
    shared = ~unique

    def tensor(x):
        return torch.as_tensor(x, device=device, dtype=torch.float64)

    def private(data, parts):
        r = data["a"] - np.clip(data["a"] - parts.sum(0), -1, 1)
        r = r[t.idx] * (unique[t.idx])[..., None]
        return tensor((r * r @ s * t.reach[t.idx]).sum(1)), tensor(abs(r).max((1, 2)))

    w0, m0 = private(base, first)
    w1, m1 = private(trial, second)
    L = len(t.idx)
    delta = tensor((second - first)[:, shared].reshape(L, -1))
    a = tensor(base["a"][shared].ravel())
    initial = tensor(first[:, shared].sum(0).ravel())
    weight = tensor((t.reach[shared, None] * s).ravel())
    generator = torch.Generator(device=device).manual_seed(321)

    def score(x):
        r = a - torch.clamp(a - initial - x @ delta, -1.0, 1.0)
        w = (r * r) @ weight + w0.sum() + x @ (w1 - w0)
        m = torch.maximum(r.abs().amax(1), torch.where(x.bool(), m1, m0).amax(1))
        return w.sqrt(), m

    keep = torch.zeros((1, L), device=device, dtype=torch.float64)
    w, m = score(keep)
    for cycle in range(5):
        x = torch.rand(
            (batch, L), generator=generator, device=device, dtype=torch.float64
        )
        x = (x < (0.5 ** (cycle + 1))).logical_xor(keep.bool()).double()
        x[:L] = torch.eye(L, device=device).bool().logical_xor(keep.bool()).double()
        x[-1] = 1
        w1x, m1x = score(x)
        merit = w1x / w + m1x / m
        merit[(w1x >= w) | (m1x > m)] = torch.inf
        i = merit.argmin()
        if merit[i].isfinite():
            keep = x[i : i + 1].clone()
            w, m = score(keep)
    mask = keep[0].cpu().numpy().astype(bool)
    ids = np.zeros(t.n, bool)
    ids[t.idx[mask]] = True
    ids &= unique
    result = {k: v.copy() for k, v in base.items()}
    for k, value in result.items():
        value[ids] = trial[k][ids]
    stats = metrics(t, task, **result)
    np.testing.assert_allclose(
        [stats["weighted"], stats["max"]], [w.item(), m.item()], atol=1e-9, rtol=1e-8
    )
    return result, mask, stats


def run(folder, start, workers, steps, tail=0):
    task, t, *_ = setup(folder)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    with np.load(folder / start) as src:
        base = dict(src)
    best = metrics(t, task, **base)
    print(device, best, flush=True)
    shared = np.bincount(t.idx.ravel()) > 1
    if tail:
        shared |= t.depth < task.steps - tail
    active = np.flatnonzero(~shared)
    with (
        closing(make_engine(task)) as plant,
        ProcessPoolExecutor(
            workers,
            initializer=initialize,
            mp_context=multiprocessing.get_context("spawn"),
        ) as pool,
    ):
        plant.reset(scenario(940001)[0], 0)
        loc = Local(plant)
        snap = loc.h.save()
        for i in range(steps):
            fn, s = model(t, task, **base)
            reg = max(best["damping"], [2.0, 8.0, 32.0, 128.0, 0.5, 4.0][i % 6])
            step = t.backward(base["a"], fn, reg, s)
            step.offset[shared] = 0
            step.gain[shared] = 0
            a, X = rollout(loc, snap, t, base["X"], base["a"], step, 1.0)
            trial = dict(base, a=a, X=X)
            pieces = pool.map(
                evaluate,
                [
                    (k, workers, t.parent, a, X, active[k::workers])
                    for k in range(workers)
                ],
            )
            rows = sorted(row for group in pieces for row in group)
            idx, A, B = map(np.stack, zip(*rows, strict=True))
            np.testing.assert_array_equal(idx, active)
            np.testing.assert_array_equal(X[shared], base["X"][shared])
            for key, values in [("A", A), ("B", B)]:
                trial[key] = base[key].copy()
                trial[key][idx] = values
            data, mask, stats = choose(task, t, base, trial, device)
            print(
                json.dumps(
                    dict(iteration=i, selected=np.flatnonzero(mask).tolist(), **stats)
                ),
                flush=True,
            )
            if stats["max"] <= best["max"] and stats["weighted"] < best["weighted"]:
                base, best = data, stats
                np.savez(
                    folder / (f"tail-{tail}.npz" if tail else "branch.npz"), **base
                )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--tail", type=int, default=0)
    p.add_argument("--workers", type=int, default=5)
    p.add_argument("--steps", type=int, default=6)
    p.add_argument("--start", default="corrected.npz")
    run(Path("runs/ilqr"), **vars(p.parse_args()))
