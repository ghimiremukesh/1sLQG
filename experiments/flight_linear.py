"""Matched unconstrained and bounded linear fits for both flight games."""

import argparse
import json
import resource
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from oslqg_bench.lq.flight_box import FlightBox

from .flight_train import advance, draw, initialize, save, tree


def fit(data):
    root, seed, bounded, updates, game_name = data
    torch.set_num_threads(1)
    folder = root / ("box" if bounded else "lq")
    folder.mkdir(parents=True, exist_ok=True)
    signals, model, opt, first = initialize(folder, seed, game_name)
    game = FlightBox(tree(seed, game_name))
    limit = 1.0 if bounded else np.inf
    for k in range(first, updates):
        start = perf_counter()
        resets, x, masses = draw(signals, model, k)
        results = []
        for i, m in enumerate(masses):
            row = game.solve(x[i], m.detach().numpy(), limit=limit)
            peak = float(max(abs(row.u).max(), abs(row.v).max()))
            results.append(
                (
                    row.path_cost,
                    {
                        "cost": row.value,
                        "peak": peak,
                        "reset": resets[i],
                        "residual": row.residual,
                        "iterations": row.iterations,
                    },
                )
            )
        loss, norm = advance(model, opt, masses, results)
        record = {
            "seed": seed,
            "step": k + 1,
            "method": folder.name,
            "loss": loss,
            "grad": norm,
            "seconds": perf_counter() - start,
            "samples": [r[1] for r in results],
            "peak_rss": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        }
        line = json.dumps(record, allow_nan=False)
        save(folder, signals, k + 1, model, opt, record)
        print(line, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument(
        "--game", choices=("flight-bullet", "flight-landing"), default="flight-bullet"
    )
    p.add_argument("--updates", type=int, required=True)
    p.add_argument("--workers", type=int, default=5)
    args = p.parse_args()
    if args.updates <= 0:
        p.error("Expected a positive number of updates")
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        list(
            pool.map(
                fit,
                [
                    (args.output, i, b, args.updates, args.game)
                    for b in [False, True]
                    for i in range(5)
                ],
            )
        )
