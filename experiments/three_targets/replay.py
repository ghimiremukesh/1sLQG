"""Score the learned policies with the package's full-state LQ solver."""

import csv
import json
import sys
from fractions import Fraction

import numpy as np
import torch

from .certificate import certify
from .train import check, compute
from .triangle import DATA, OUT, STEPS, Triangle, score


def certified():
    refs = json.loads((DATA / "references.json").read_text())
    exact = json.loads((DATA / "exact.json").read_text())
    for j in range(2):
        assert certify(refs[j]) == exact[j]
        refs[j]["F"] = [[float(Fraction(x)) for x in row] for row in exact[j]["F"]]
        refs[j]["lower"] = float(Fraction(exact[j]["value"]))
    return refs


def replay(seed, refs):
    g = Triangle()
    torch.manual_seed(seed + 200)
    data = []
    with np.load(OUT / f"weights-{seed}.npz", allow_pickle=False) as archive:
        assert set(archive.files) == set(map(str, STEPS))
        for step in STEPS:
            z = torch.from_numpy(archive[str(step)])
            row = score(g, z, refs, step, seed)
            v, grad = compute(z)
            direction = torch.randn_like(z)
            direction /= direction.abs().max()
            ad = (grad * direction).sum().item()
            eps = 1e-5
            fd = (compute(z + eps * direction)[0] - compute(z - eps * direction)[0]) / (
                2 * eps
            )
            row.update(
                root_difference=abs(v - row["primal"]), gradient_error=abs(ad - fd)
            )
            assert row["root_difference"] < 1e-10 and row["gradient_error"] < 1e-8
            data.append(row)
            print(seed, step, row["exploitability"], flush=True)
        if seed in (0, 1, 2):
            check(torch.nn.Parameter(z))
        data.append(score(g, z, refs, step, seed, 1.0e-5))
    with (OUT / f"run-{seed}.csv").open("w") as stream:
        writer = csv.DictWriter(stream, list(data[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(data)


if __name__ == "__main__":
    refs = certified()
    for seed in map(int, sys.argv[1:]):
        replay(seed, refs)
