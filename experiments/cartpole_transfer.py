"""Matched attacks against frozen CartPole networks and control baselines."""

import argparse
import json
import resource
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from oslqg_bench.lq.cartpole_response import Response
from oslqg_bench.lq.cartpole_signals import CartPoleFeedback
from oslqg_bench.lq.cartpole_tree import CartPoleTree
from oslqg_bench.lq.primal_deviation import search

from .amortized_security import TEST, contexts
from .cartpole_amortized import load
from .cartpole_tree import ARMS


def baseline(arm, kind):
    if arm not in ARMS or kind not in ("immediate", "pool"):
        raise ValueError("Invalid baseline")
    paths = [(0,) * 50]
    if kind == "immediate":
        paths.append((1,) * 50)
    t = (
        CartPoleTree(paths, "original", np.inf)
        if arm == "lq"
        else CartPoleTree(paths, arm)
    )
    return t


def attack(x, t, m, case, delta, budget):
    """Use two feasible starts. Return the highest realized attack cost."""
    y = t.solve(x, m, tol=1.0e-12)
    init = perf_counter()
    problem = Response(CartPoleFeedback(t, m, delta))
    rng = np.random.default_rng([2026121311, case])
    starts = [np.zeros(problem.shape), rng.uniform(-0.1, 0.1, size=problem.shape)]
    trials = []
    best = None
    for initial in starts:
        result = search(problem, x, initial, budget, scale=problem.scale)
        if best is None or result.score.cost > best.score.cost:
            best = result
        v = result.commands
        g = result.score.gradient
        trials.append(
            {
                "cost": result.score.cost,
                "steps": result.evaluations,
                "success": result.converged,
                "message": result.message,
                "residual": float(
                    abs(np.clip(v + g / problem.scale**2, -1.0, 1.0) - v).max()
                ),
            }
        )
    score = best.score
    metrics = {
        "primal": y.value,
        "active": y.active,
        "raw_max": float(abs(y.variables[:, 4:6]).max()),
        "cost": score.cost,
        "shifts": score.shifts,
        "peak_u": float(np.nanmax(abs(score.actions))),
        "peak_v": float(abs(best.commands).max()),
        "early": score.early,
        "trials": trials,
        "seconds": perf_counter() - init,
    }
    return metrics, best


def worker(job):
    torch.set_num_threads(1)
    folder, out, iteration, arm, seed, kind, indices, budget, delta, scale = job
    if kind == "net":
        net, s, t = load(folder / f"{arm}-{seed}.npz", iteration)
    else:
        t = baseline(arm, kind)
    X, P = contexts("cartpole", 64, TEST)
    directory = out / f"{arm}-{kind}-{seed}"
    directory.mkdir(parents=True, exist_ok=True)
    count = 0
    for j in indices:
        x, p = scale * X[j], P[j]
        data = {
            "arm": arm,
            "seed": seed,
            "kind": kind,
            "iteration": iteration,
            "case": j,
            "delta": delta,
            "scale": scale,
            "budget": budget,
            "x": x.tolist(),
            "prior": p.tolist(),
        }
        try:
            if kind == "net":
                with torch.no_grad():
                    logits = net(torch.tensor(x), torch.tensor(p))
                    m = s.masses(logits, p).numpy()
            elif kind == "immediate":
                m = np.diag(p)
            else:
                m = p[None, :]
            info, best = attack(x, t, m, j, delta, budget)
            data.update(info)
            first = np.stack([m[t.groups[h]].sum(0) for h in t.children[()]])
            data["accuracy"] = float(first.max(1).sum())
            data["peak_bytes"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (
                1 if sys.platform == "darwin" else 1024
            )
            np.savez_compressed(
                directory / f"{j}.npz",
                mass=m,
                commands=best.commands,
                actions=best.score.actions,
                states=best.score.states,
            )
            count += 1
        except ArithmeticError as exc:
            data["failure"] = str(exc)
        (directory / f"{j}.json").write_text(json.dumps(data, allow_nan=False) + "\n")
    print(arm, seed, kind, indices[0], count, len(indices), flush=True)
    return len(indices) - count


def run(
    folder, out, iteration=5000, workers=6, budget=40, delta=1.0e-3, scale=1.0, chunk=8
):
    if not (0 < scale and 0 < delta <= 1 / 3 and 1 <= chunk <= 64 and budget > 0):
        raise ValueError("Invalid protocol")
    out.mkdir(exist_ok=False, parents=True)
    jobs = []
    for arm in ("native", "original", "tangent", "lq"):
        for kind in ("net", "immediate", "pool"):
            for start in range(0, 64, chunk):
                indices = list(range(start, min(start + chunk, 64)))
                for seed in range(5) if kind == "net" else [-1]:
                    jobs.append(
                        (
                            folder,
                            out,
                            iteration,
                            arm,
                            seed,
                            kind,
                            indices,
                            budget,
                            delta,
                            scale,
                        )
                    )
    with ProcessPoolExecutor(max_workers=workers) as pool:
        failures = sum(pool.map(worker, jobs))
    print(f"{failures} failures across {sum(len(job[6]) for job in jobs)} cases")
    return failures


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--iteration", type=int, default=5000)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--budget", type=int, default=40)
    ap.add_argument("--delta", type=float, default=1.0e-3)
    ap.add_argument("--scale", type=float, default=1.0)
    args = ap.parse_args()
    sys.exit(int(bool(run(**vars(args)))))
