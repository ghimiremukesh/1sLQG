"""Native, contact-aware trust steps for the ordered lift stationarity equations."""

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .lift_branch import contributions
from .lift_correct import metrics
from .lift_ilqr import chain
from .lift_trial_ilqr import Local, make_engine, scenario, setup


def initialize(sid=940001):
    global local, root
    from multiprocessing.util import Finalize

    from oslqg_bench.tasks import make_task

    env = make_engine(make_task("manipulation"))
    Finalize(None, env.close, exitpriority=1)
    env.reset(scenario(sid)[0], 0)
    local = Local(env)
    root = local.h.save()


def signature(d):
    return tuple(
        sorted(
            (int(c.geom1), int(c.geom2), bool(c.efc_address >= 0)) for c in d.contact
        )
    )


def trace(u, modes):
    plant = local.env.plant
    attribute = "_update_observables" if modes else "_pre_action"
    original = getattr(plant, attribute)
    log = []

    def hook(*args, **kwargs):
        state = local.d.efc_state.tobytes() if modes else None
        log.append((signature(local.d), state))
        return original(*args, **kwargs)

    setattr(plant, attribute, hook)
    try:
        x = local.advance(u)
    finally:
        setattr(plant, attribute, original)
    assert len(log) == int(plant.control_timestep / plant.model_timestep)
    return x, log


def probe(args):
    prefix, parents, ids, a, X, direction, radius, modes = args
    local.h.restore(root)
    for u in prefix:
        local.advance(u)
    first = local.h.save()

    def forward(c):
        snaps = {parents[0]: first}
        states = []
        contacts = []
        for e, j, u in zip(ids, parents, c, strict=True):
            local.h.restore(snaps[j])
            y, log = trace(u, modes)
            contacts.extend(log)
            states.append(y)
            snaps[e] = local.h.save()
        return np.stack(states), contacts

    x, initial = forward(a)
    np.testing.assert_allclose(x, X, atol=1e-12, rtol=0)
    # Asymmetric backtracking against measured contact changes.
    limit = min(1.0, radius / max(np.max(abs(direction)), 1e-16))
    for shrink in range(5):
        fraction = limit * 0.5**shrink
        trial = np.clip(a + direction * fraction, -1, 1)
        Y, contacts = forward(trial)
        mismatch = np.mean([p != q for p, q in zip(initial, contacts, strict=True)])
        if mismatch <= 0.1:
            break
    snaps = {parents[0]: first}
    rows = []
    for e, j, u, y in zip(ids, parents, trial, Y, strict=True):
        local.h.restore(snaps[j])
        A, B, x = local.linearize(u, None)
        np.testing.assert_allclose(x, y, atol=1e-12, rtol=0)
        rows.append((A, B))
        snaps[e] = local.h.save()
    return trial, Y, *map(np.stack, zip(*rows, strict=True)), float(mismatch), fraction


def direction(task, t, data, ids, leaves, g, s):
    # Conditional open-loop linearization of signed gradients, including
    # all shared commands and leaf-specific terminal state Jacobians.
    H = np.zeros((ids.size * 8, ids.size * 8))
    for l in leaves:
        path = t.idx[l, -len(np.intersect1d(ids, t.idx[l])) :]
        J = chain(data["A"][path], data["B"][path]).reshape(-1, 6)
        col = (np.searchsorted(ids, path)[:, None] * 8 + np.arange(8)).ravel()
        H[np.ix_(col, col)] += t.reach[path[-1]] * (J @ task.Q[0, :6, :6] @ J.T)
    sign = np.r_[np.ones(4), -np.ones(4)]
    D = (t.reach[ids, None] * (s * sign)).ravel()
    H /= D[:, None]
    H.flat[:: len(D) + 1] += 1
    u = np.linalg.solve(H, -g[ids].ravel()).reshape(-1, 8)
    return u, H


def residual(a, g):
    return a - np.clip(a - g, -1.0, 1.0)


def ratio(a, g, new, gnew, H, weight):
    old = np.sum(weight * residual(a, g) ** 2)
    predicted = g + (H @ (new - a).ravel()).reshape(a.shape)
    decrease = old - np.sum(weight * residual(new, predicted) ** 2)
    actual = old - np.sum(weight * residual(new, gnew) ** 2)
    return float(actual / decrease) if decrease > 1e-20 else -1.0


def secant(H, step, change):
    u = step.ravel()
    if u @ u < 1e-20:
        return H
    return H + np.outer(change.ravel() - H @ u, u) / (u @ u)


def trust_step(H, g, weight, radius):
    # Solve weighted linear least squares subject to a Euclidean trust region.
    w = np.sqrt(weight.ravel())
    U, s, Vt = np.linalg.svd(w[:, None] * H, full_matrices=False)
    rhs = U.T @ (-w * g.ravel())

    def step(mu):
        return Vt.T @ ((s * rhs) / (s * s + mu))

    lo, hi = 1e-16, 1.0
    if np.linalg.norm(step(lo)) <= radius:
        return step(lo).reshape(g.shape)
    while np.linalg.norm(step(hi)) > radius:
        hi *= 4
    for _ in range(55):
        mid = (lo + hi) / 2
        if np.linalg.norm(step(mid)) > radius:
            lo = mid
        else:
            hi = mid
    return step(hi).reshape(g.shape)


def run(folder, start, output, workers, steps, tail, radius, modes):
    if not 1 <= tail <= 32 or radius <= 0:
        raise ValueError("Invalid trust region")
    models = {}
    task, t, *_ = setup(folder)
    with np.load(folder / start) as source:
        base = dict(source)
    best = metrics(t, task, **base)
    groups = []
    for e in np.unique(t.idx[:, -tail]):
        leaves = np.flatnonzero(t.idx[:, -tail] == e)
        ids = np.unique(t.idx[leaves, -tail:])
        groups.append((leaves, ids, t.idx[leaves[0], :-tail]))
    radii = np.full(len(groups), radius, dtype=float)
    print("initial", best, flush=True)
    with ProcessPoolExecutor(workers, initializer=initialize) as pool:
        for iteration in range(steps):
            tic = time.monotonic()
            parts, s = contributions(task, t, base)
            g = parts.sum(0)
            weight = t.reach[:, None] * s
            trial = {k: v.copy() for k, v in base.items()}
            jobs = []
            for i, (leaves, ids, prefix) in enumerate(groups):
                u, H = direction(task, t, base, ids, leaves, g, s)
                if modes:
                    H = models.get(i, H)
                    u = trust_step(H, g[ids], weight[ids], radii[i])
                job = pool.submit(
                    probe,
                    (
                        base["a"][prefix],
                        t.parent[ids],
                        ids,
                        base["a"][ids],
                        base["X"][ids],
                        u,
                        radii[i],
                        modes,
                    ),
                )
                jobs.append((job, H))
            diagnostics = []
            for i, (job, H) in enumerate(jobs):
                ids = groups[i][1]
                a, X, A, B, change, fraction = job.result()
                for k, v in zip(("a", "X", "A", "B"), (a, X, A, B), strict=True):
                    trial[k][ids] = v
                diagnostics.append(
                    {"contact": change, "fraction": fraction, "radius": float(radii[i])}
                )
            other, _ = contributions(task, t, trial)
            new = other.sum(0)
            candidate = {k: v.copy() for k, v in base.items()}
            current = g.copy()
            a = candidate["a"]

            def merit(r, weight=weight):
                return float(np.sqrt(np.sum(weight * r * r))), float(abs(r).max())

            w, m = merit(residual(a, current))
            order = sorted(
                range(len(groups)),
                key=lambda i: -abs(residual(a, current)[groups[i][1]]).max(),
            )
            for i in order:
                leaves, ids, _ = groups[i]
                q = ratio(
                    a[ids], g[ids], trial["a"][ids], new[ids], jobs[i][1], weight[ids]
                )
                row = diagnostics[i]
                if modes and row["contact"] <= 0.1:
                    models[i] = secant(
                        jobs[i][1], trial["a"][ids] - a[ids], new[ids] - g[ids]
                    )
                predicted = current + (other[leaves] - parts[leaves]).sum(0)
                actions = a.copy()
                actions[ids] = trial["a"][ids]
                wn, mn = merit(residual(actions, predicted))
                accept = q >= 0.1 and wn < w and mn <= m and row["contact"] <= 0.1
                row.update(rho=q, accepted=accept)
                if accept:
                    for k, values in candidate.items():
                        values[ids] = trial[k][ids]
                    current = predicted
                    w, m = wn, mn
                if not accept or q < 0.25 or row["contact"] > 0.02:
                    radii[i] *= 0.25
                elif q > 0.75:
                    radii[i] = min(0.25, 2 * radii[i])
            stats = metrics(t, task, **candidate)
            np.testing.assert_allclose(
                [stats["weighted"], stats["max"]], [w, m], atol=1e-10, rtol=1e-9
            )
            count = sum(int(d["accepted"]) for d in diagnostics)
            if count:
                assert (
                    stats["weighted"] < best["weighted"]
                    and stats["max"] <= best["max"] + 1e-12
                )
                base, best = candidate, stats
                np.savez(folder / output, **base)
            details = dict(
                iteration=iteration,
                seconds=time.monotonic() - tic,
                accepted=count,
                changed=sum(int(d["contact"] > 0) for d in diagnostics),
                **stats,
            )
            print(json.dumps(details), flush=True)
            (folder / f"{output}-{iteration}.json").write_text(
                json.dumps(
                    {"details": details, "groups": diagnostics},
                    indent=2,
                    allow_nan=False,
                )
            )
            if best["max"] < 1e-9:
                break


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=5)
    p.add_argument("--steps", type=int, default=4)
    p.add_argument("--tail", type=int, default=4)
    p.add_argument("--radius", type=float, default=0.01)
    p.add_argument("--start", default="shared.npz")
    p.add_argument("--output", default="trust.npz")
    p.add_argument("--modes", action="store_true")
    run(Path("runs/ilqr"), **vars(p.parse_args()))
