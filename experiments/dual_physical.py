"""Continuous response audits of frozen mixed P2 policies in the four-move test."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import torch

from oslqg_bench.lq.dual_columns import ColumnActor
from oslqg_bench.lq.dual_physical import PhysicalGame
from oslqg_bench.lq.dual_scalar import backward

from .dual_mixed import shift_game


@torch.no_grad()
def audit(folder, seed, step, budget):
    game = shift_game()
    stages = backward(game)
    actor = ColumnActor(len(game.A), len(game.Q), len(stages)).double()
    ck = torch.load(
        folder / f"history-{seed}-{step}.pt", weights_only=True, map_location="cpu"
    )
    if not ck["columns"]:
        raise ValueError("Expected a column checkpoint")
    actor.load_state_dict(ck["model"])
    actor.eval()

    def announce(k, x, context):
        _, w, z, v = actor(stages[k], k, x[None], context[None])
        return w[0], z[0], v[0]

    x = torch.zeros(len(game.A), dtype=torch.double)
    p = x.new_full((len(game.Q),), 1.0 / len(game.Q))
    for timing in ("lower", "simultaneous"):
        start = perf_counter()
        evaluator = PhysicalGame(game, announce, timing=timing)
        rows = [evaluator.search(x, p, i, budget=budget) for i in range(len(p))]
        costs = [r.cost for r in rows]
        yield {
            "seed": seed,
            "step": step,
            "timing": timing,
            "prior": p.tolist(),
            "budget": budget,
            "costs": costs,
            "cost": float(p @ p.new_tensor(costs)),
            "calls": [r.evaluations for r in rows],
            "terminated": [r.converged for r in rows],
            "seconds": perf_counter() - start,
            "plans": [
                [[k, list(h), a.tolist()] for (k, h), a in sorted(r.controls.items())]
                for r in rows
            ],
        }


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("folder", type=Path)
    args.add_argument("--step", type=int, default=2000)
    args.add_argument("--seeds", type=int, nargs="+", default=list(range(5)))
    args.add_argument("--budget", type=int, default=100)
    a = args.parse_args()
    torch.set_num_threads(1)
    for seed in a.seeds:
        for row in audit(a.folder, seed, a.step, a.budget):
            print(json.dumps(row, allow_nan=False), flush=True)
