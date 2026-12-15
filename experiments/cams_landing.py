"""Fit one independent neural dual per timed landing run, then search for deviations."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from .one_audit import audit
from .one_dual import Neural


def train(folder, seed):
    start = perf_counter()
    solver = Neural(np.load(folder / "landing.npz"))
    solver.fit([1], seed=seed)
    setup = perf_counter() - start
    trace = [{"step": 0, "time": 0.0}]
    weights = solver.fit(range(100, 2001, 100), seed=seed, seconds=20, trace=trace)
    np.savez_compressed(
        folder / "landing-net.npz", steps=[r["step"] for r in trace], w=weights
    )
    (folder / "train.json").write_text(
        json.dumps({"seed": seed, "setup": setup, "trace": trace}, indent=2) + "\n"
    )
    audit(folder, "landing")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("seed", type=int)
    train(**vars(parser.parse_args()))
