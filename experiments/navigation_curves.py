"""Replay fixed network checkpoints with simultaneous box-constrained responses."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from .navigation_box_score import run

STEPS = (0, 10, 50, 100, 250, 500, 1000, 2000, 3500, 5000)


def score(job):
    folder, output, arm, seed, it, swap = job
    run(folder, output / str(it), arm, seed, iteration=it, swap=swap)


def evaluate(folder, output, workers, steps=STEPS, swap=False):
    jobs = [
        (folder, output, arm, seed, it, swap)
        for it in steps
        for seed in range(5)
        for arm in ["lq", "box"]
    ]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        list(pool.map(score, jobs))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--steps", type=int, nargs="+", default=STEPS)
    ap.add_argument("--swap", action="store_true")
    evaluate(**vars(ap.parse_args()))
