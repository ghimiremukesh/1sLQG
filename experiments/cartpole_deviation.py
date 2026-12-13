"""Simultaneous empirical responses to saved CartPole signaling policies.

The response optimizer uses the nonlinear transition map of the headless
plant. Its objective is a feasible attack cost, with no global optimality
claim. Every test uses one command at each completed public history.
"""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from oslqg_bench.lq.cartpole_signals import CartPoleFeedback, Signals
from oslqg_bench.lq.primal_deviation import DeviationProblem, search


def restore(path, iteration, delta):
    with np.load(path, allow_pickle=False) as record:
        s = Signals(int(record["seed"]), float(record["branching"]))
        np.testing.assert_array_equal(s.paths, record["paths"])
        t = s.physical(str(record["arm"]))
        j = np.flatnonzero(record["iteration"] == iteration).item()
        m = s.masses(torch.tensor(record["logits"][j]), record["p"]).numpy()
        x = record["x"]
        y = t.solve(x, m, tol=1.0e-12)
        np.testing.assert_allclose(y.value, record["primal"][j], atol=1.0e-11, rtol=0)
    return x, CartPoleFeedback(t, m, delta)


def evaluate(path, output, iteration, budget, restarts, delta):
    if restarts < 1:
        raise ValueError("Expected at least one start")
    x, law = restore(path, iteration, delta)
    problem = DeviationProblem(law, native=True)
    # Normalize by the square root of each history's contribution to the
    # effort Hessian. Reach is independent of the response before stopping.
    weights = np.array([law.mass[law.root.groups[h]].sum() for h in problem.parents])
    scale = np.sqrt(weights[:, None] * problem.task.dt * problem.task.S[0, 0, 0])
    records = []
    commands = []
    for j in range(restarts):
        rng = np.random.default_rng([2026121307, j])
        init = (
            np.zeros(problem.shape) if j == 0 else rng.uniform(-0.1, 0.1, problem.shape)
        )
        start = perf_counter()
        r = search(problem, x, init, budget, scale=scale)
        v = r.commands
        y = r.score
        projected = np.clip(v + y.gradient, -1.0, 1.0) - v
        bound = max(abs(u[0]) for u in y.actions.values())
        if bound > 1.0 or abs(v).max() > 1.0:
            raise ArithmeticError("Infeasible commands")
        early = sum(law.mass[law.root.groups[h]].sum() for h in y.leaves if len(h) < 50)
        record = {
            "start": j,
            "cost": y.cost,
            "evaluations": r.evaluations,
            "success": bool(r.converged),
            "message": str(r.message),
            "projected": float(abs(projected).max()),
            "scaled_projected": float(
                np.abs(np.clip(v + y.gradient / scale**2, -1.0, 1.0) - v).max()
            ),
            "peak_u": float(bound),
            "peak_v": float(abs(v).max()),
            "early": float(early),
            "seconds": perf_counter() - start,
        }
        print(path.stem, iteration, record, flush=True)
        records.append(record)
        commands.append(v)
    output.mkdir(parents=True, exist_ok=True)
    stem = output / f"{path.stem}-{iteration}"
    np.savez_compressed(stem.with_suffix(".npz"), commands=commands)
    result = {
        "iteration": iteration,
        "delta": delta,
        "scaling": "sqrt_reach_effort",
        "budget": budget,
        "trials": records,
        "worst": max(a["cost"] for a in records),
    }
    stem.with_suffix(".json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("output", type=Path)
    ap.add_argument("files", type=Path, nargs="+")
    ap.add_argument("--iterations", nargs="+", type=int, default=[5000])
    ap.add_argument("--budget", type=int, default=20)
    ap.add_argument("--restarts", type=int, default=2)
    ap.add_argument("--delta", type=float, default=1.0e-3)
    a = ap.parse_args()
    torch.set_num_threads(1)
    for path in a.files:
        for it in a.iterations:
            evaluate(path, a.output, it, a.budget, a.restarts, a.delta)
