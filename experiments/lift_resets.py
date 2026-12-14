"""Save the public TwoArmLift state after the original two-handle grasp."""

import argparse
from contextlib import closing
from pathlib import Path

import numpy as np

from oslqg_bench.engines import make_engine
from oslqg_bench.rollout import scenario
from oslqg_bench.tasks import make_task


def run(directory, count):
    directory.mkdir(parents=True, exist_ok=True)
    with closing(make_engine(make_task("manipulation"))) as env:
        for sid in [950001, 950002, *range(940001, 940001 + count)]:
            path = directory / f"{sid}.npz"
            if path.exists():
                continue
            reset, prior, *_ = scenario(sid)
            x = env.reset(reset, 0)
            if not np.isfinite(x).all() or not all(env.initial_contacts):
                raise ArithmeticError("Invalid TwoArmLift reset")
            with path.with_suffix(".tmp").open("wb") as f:
                np.savez(f, x=x, reset=reset, p=prior)
            path.with_suffix(".tmp").replace(path)
            print(sid, reset, flush=True)


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("output", type=Path)
    a.add_argument("--count", type=int, default=400)
    args = a.parse_args()
    run(args.output, args.count)
