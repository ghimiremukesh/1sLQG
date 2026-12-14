"""Combine independent native suffix checkpoints on an identical trunk."""

import sys
from pathlib import Path

import numpy as np
import torch

from .lift_branch import choose, setup
from .lift_correct import metrics


def merge(folder, names):
    task, t, *_ = setup(folder)
    options = []
    for name in names:
        with np.load(folder / name) as src:
            data = dict(src)
        options.append((metrics(t, task, **data)["max"], data))
    options.sort(key=lambda item: item[0])
    base = options[0][1]
    for _, trial in options[1:]:
        base, mask, info = choose(
            task, t, base, trial, "cuda" if torch.cuda.is_available() else "cpu"
        )
        print(np.flatnonzero(mask), info)
    np.savez(folder / "merged.npz", **base)


if __name__ == "__main__":
    merge(Path("runs/ilqr"), sys.argv[1:])
