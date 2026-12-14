"""Test the two solver endpoints against a common library and vertical offsets."""

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from . import lift_trust as sim
from .lift_bundle_eval import objective, responses


def run(folder):
    labels = ["bundle-0", "bundle-3", "bundle-6", "bundle-9", "bundle-12", "pose-8"]
    bank = []
    for label in labels:
        with np.load(folder / f"{label}.npz") as d:
            bank.append(d["a"])
    with np.load(folder / "rays.npz") as d:
        bank.extend([d["separate"], np.zeros_like(bank[0])])
    a = bank[5]
    for z in (-0.3, -0.1, 0.1, 0.3):
        b = a.copy()
        b[:, [2, 6]] = np.clip(b[:, [2, 6]] + z, -1, 1)
        bank.append(b)
    with ProcessPoolExecutor(3, initializer=sim.initialize) as pool:
        results = list(pool.map(objective, responses(a, bank)))
    value = results[0][0]
    pay = np.array([r[0] for r in results[1:]]).reshape(2, -1)
    i, j = pay[0].argmin(), pay[1].argmax()
    gains = np.array([value - pay[0, i], pay[1, j] - value])
    np.savez(
        folder / "pose-check.npz",
        a=a,
        separate=np.column_stack((bank[i][:, :4], bank[j][:, 4:])),
        history=gains[:, None],
    )
    print(json.dumps({"results": results, "gains": gains.tolist()}))


if __name__ == "__main__":
    run(Path("runs/ilqr"))
