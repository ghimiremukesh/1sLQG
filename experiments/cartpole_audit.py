"""Compare original and direction-conditioned planners on identical CartPole roots."""

import argparse
from pathlib import Path

import numpy as np
import torch

from oslqg_bench.engines import make_engine
from oslqg_bench.experiment import checkpoint_id, restore, save_json
from oslqg_bench.rollout import scenario
from oslqg_bench.tasks import make_task


def open_loop_bounds(task, depth, x, prior):
    """Common open-loop P2 lower bound and type-informed saddle value.

    Condense the terminal state as y + Uu + Dv. For fixed open-loop v,
    minimize over the whole u sequence separately for each type. Maximizing
    the resulting average over one common v gives a feasible lower bound
    against any branching P1. Maximizing separately gives the value of
    immediate revelation in the branch-conditioned planning recursion.
    Neither calculation uses the tree code or the signaling network.
    """
    powers = [np.linalg.matrix_power(task.A, j) for j in reversed(range(depth))]
    U, D = [np.hstack([a @ b for a in powers]) for b in (task.B1, task.B2)]
    y = np.linalg.matrix_power(task.A, depth) @ x
    terms = []
    for Q, R, S in zip(task.Q, task.R, task.S):
        Rk = task.dt * np.kron(np.eye(depth), R)
        Sk = task.dt * np.kron(np.eye(depth), S)
        np.linalg.cholesky(Sk - D.T @ Q @ D)
        P = Q - Q @ U @ np.linalg.solve(Rk + U.T @ Q @ U, U.T @ Q)
        terms.append((y @ P @ y, D.T @ P @ y, Sk - D.T @ P @ D))

    def maximize(c, b, H):
        return 0.5 * (c + b @ np.linalg.solve(H, b))

    common = maximize(*(np.tensordot(prior, a, axes=1) for a in zip(*terms)))
    informed = np.asarray(prior) @ [maximize(*t) for t in terms]
    return float(common), float(informed)


@torch.no_grad()
def audit(args):
    torch.set_num_threads(1)
    task = make_task("cartpole")
    engine = make_engine(task)
    rows, checkpoints = [], []
    try:
        for seed in range(5):
            paths = [
                args.original / f"seed-{seed}/policies/riccati.pt",
                args.unit / f"{seed}.pt",
            ]
            checkpoints.append([checkpoint_id(p) for p in paths])
            (a, old), (b, new) = (restore(p, "cpu") for p in paths)
            cfg = a["config"]
            assert cfg["seed"] == seed and cfg["task"] == "cartpole"
            assert cfg["method"] == "riccati" and cfg["signal"] == "learned"
            assert not old.unit_state and b["config"] == dict(cfg, unit_state=True)
            assert len(a["updates"]) == len(b["updates"]) == 300
            depth = cfg["depth"]
            for index in range(args.start, args.start + args.scenarios):
                reset, prior, kind, *_ = scenario(index)
                x = engine.reset(reset, kind)
                lower, reveal = open_loop_bounds(task, depth, x, prior)
                exact = float(new.objective(x, prior, depth, "immediate"))
                np.testing.assert_allclose(reveal, exact, atol=1e-8, rtol=2e-6)
                original = float(old.objective(x, prior, depth))
                unit = float(new.objective(x, prior, depth))
                if min(original, unit, reveal) < lower - 1e-8:
                    raise ArithmeticError("Planner violates the open-loop lower bound")
                rows.append(
                    {
                        "seed": seed,
                        "scenario": index,
                        "lower": lower,
                        "reveal": reveal,
                        "original": original,
                        "unit": unit,
                    }
                )
    finally:
        engine.close()
    means = {
        k: float(np.mean([r[k] for r in rows]))
        for k in ("lower", "reveal", "original", "unit")
    }
    print(
        means, "improved", sum(r["unit"] < r["original"] for r in rows), "/", len(rows)
    )
    save_json(args.output, {"checkpoints": checkpoints, "means": means, "rows": rows})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original", type=Path, required=True)
    parser.add_argument("--unit", type=Path, required=True)
    parser.add_argument("--start", type=int, default=900000)
    parser.add_argument("--scenarios", type=int, default=30)
    parser.add_argument("--output", type=Path, required=True)
    audit(parser.parse_args())
