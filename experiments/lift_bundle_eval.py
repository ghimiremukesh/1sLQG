"""Unilateral replay checks independent of the Gaussian proposal samples."""

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from . import lift_trust as sim
from .lift_bundle import rollout
from .lift_full_probe import load


def objective(a):
    task, t, _, _, _ = load()
    terminal, _, lost = rollout(a)
    scale = task.dt * np.r_[task.R[0].diagonal(), -task.S[0].diagonal()]
    return float(
        t.reach[t.idx[:, -1]] @ terminal + 0.5 * t.reach @ (a**2 @ scale)
    ), lost


def responses(a, bank):
    return (
        [a]
        + [np.column_stack((b[:, :4], a[:, 4:])) for b in bank]
        + [np.column_stack((a[:, :4], b[:, 4:])) for b in bank]
    )


def run(folder):
    chosen = [0, 3, 6, 9, 12]
    data = {}
    for i in chosen:
        with np.load(folder / f"bundle-{i}.npz") as d:
            data[str(i)] = d["a"]
    with np.load(folder / "rays.npz") as d:
        data["ray"] = d["separate"]
    data["zero"] = np.zeros_like(data["0"])
    names = list(data)
    bank = list(data.values())
    specs = [
        (i, j)
        for i in range(len(bank))
        for j in range(len(bank))
        if i < len(chosen) or j < len(chosen)
    ]
    pairs = [np.column_stack((bank[i][:, :4], bank[j][:, 4:])) for i, j in specs]
    record = {}
    with ProcessPoolExecutor(7, initializer=sim.initialize) as pool:
        costs = dict(zip(specs, pool.map(objective, pairs), strict=True))
        for i, k in enumerate(chosen):
            a = bank[i]
            challengers = []
            for z in (-0.3, -0.1, 0.1, 0.3):
                b = a.copy()
                b[:, [2, 6]] = np.clip(b[:, [2, 6]] + z, -1, 1)
                challengers.append(b)
            extra = responses(a, challengers)[1:]
            vals = list(pool.map(objective, extra))
            selection = []
            baseline = costs[i, i][0]
            gains = []
            for p in range(2):
                options = [
                    costs[j, i] if p == 0 else costs[i, j] for j in range(len(bank))
                ] + vals[p * 4 : p * 4 + 4]
                score = (2 * p - 1) * (np.array([r[0] for r in options]) - baseline)
                take = int(score.argmax())
                selection.append((bank + challengers)[take][:, 4 * p : 4 * p + 4])
                gains.append(float(score[take]))
            row = {
                "value": baseline,
                "lost": costs[i, i][1],
                "gains": gains,
                "vertical": vals,
            }
            record[str(k)] = row
            print(k, row, flush=True)
            np.savez(
                folder / f"check-{k}.npz",
                a=a,
                separate=np.column_stack(selection),
                history=np.array(gains)[:, None],
            )
    (folder / "bundle-eval.json").write_text(
        json.dumps(
            {
                "names": names,
                "matrix": [[i, j, *costs[i, j]] for i, j in specs],
                "rows": record,
            },
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )


if __name__ == "__main__":
    run(Path("runs/ilqr"))
