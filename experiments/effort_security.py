"""Fit and audit the scalar private-effort games without online optimization."""

import argparse
import json
from pathlib import Path

import numpy as np

from oslqg_bench.lq.effort_security import EffortPolicy, train_effort

from .amortized_security import TEST, TRAIN, audit, contexts, problem
from .feedback_security import cartpole_responses


def precision(args):
    name, path, r = args
    x, p = np.array(r["x"]), np.array(r["p"])
    g, _, _ = problem(name)
    pair = EffortPolicy.load(path)(x, p)
    sigma, B = cartpole_responses(g, x, p, pair.D, pair.p2, np.arange(2), p, pair.plans)
    L = p @ sigma
    if (
        min(r["J"] - L, B - r["J"]) < -1e-10
        or abs(L - r["L"]) > 1e-8
        or abs(B - r["B"]) > 1e-8
    ):
        raise ArithmeticError((r, B, L))
    return {
        **r,
        "B": B,
        "L": L,
        "gain_p1": r["J"] - L,
        "gain_p2": B - r["J"],
        "exploitability": (B - L) / 2,
    }


def run(name, output, load=False, workers=1):
    g, _, _ = problem(name)
    output.mkdir(parents=True, exist_ok=True)
    path = output / (name + ".npz")
    if not load:
        model = train_effort(g, *contexts(name, 128, TRAIN), name == "cartpole")
        model.save(path)
    frozen = EffortPolicy.load(path)
    rows = [
        audit(g, x, p, frozen(x, p))
        for x, p in zip(*contexts(name, 64, TEST), strict=True)
    ]
    print(
        name,
        "radius",
        float(frozen.radius),
        "max double precision gap",
        max(abs(2 * r["exploitability"]) for r in rows),
        flush=True,
    )
    if name == "cartpole":
        from concurrent.futures import ProcessPoolExecutor

        with ProcessPoolExecutor(workers) as ex:
            rows = list(ex.map(precision, [(name, path, r) for r in rows]))
    errors = np.array([r["exploitability"] for r in rows])
    summary = {
        "game": name,
        "steps": g.cfg.K,
        "training": 128,
        "train_seed": TRAIN,
        "test_seed": TEST,
        "held_out": len(rows),
        "mean_absolute": float(abs(errors).mean()),
        "max_absolute": float(abs(errors).max()),
    }
    print(summary, flush=True)
    scores = path.with_suffix(".json")
    if load:
        ref = json.loads(scores.read_text())
        for a, b in zip(rows, ref["rows"], strict=True):
            for key in a:
                np.testing.assert_allclose(a[key], b[key], atol=1e-10, rtol=0)
    else:
        with scores.open("x") as stream:
            json.dump({**summary, "rows": rows}, stream, indent=2, allow_nan=False)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("game", choices=("coupled", "cartpole"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--load", action="store_true")
    parser.add_argument("--workers", type=int, default=1)
    opts = parser.parse_args()
    run(opts.game, opts.output, opts.load, opts.workers)
