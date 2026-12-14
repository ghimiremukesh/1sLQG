"""Compare training with command boxes to clipping at execution in PyBullet."""

import json
import sys
from pathlib import Path

import numpy as np

from .verify_panel import PANEL, summarize, verify


def compare(folder, fit):
    methods = ("lq", "box")
    a, b = [verify(folder, fit / m, "flight-bullet", m, 200) for m in methods]
    rows = []
    for i, (seed, scene, p) in enumerate(PANEL):
        row = {"seed": seed, "scenario": scene, "prior": p}
        for m, s in zip(methods, (a, b)):
            with np.load(folder / f"{m}-{i}.npz") as z:
                d = json.loads(z["meta"].item())
                if len(d["evaluations"]) != 12:
                    raise ValueError("Incomplete response budget")
                row[m] = {
                    "sha": d["sha"],
                    "costs": s[i].tolist(),
                    "trials": [r["cost"] for r in d["evaluations"]],
                }
        rows.append(row)
    stats = summarize(a, b)
    stats["by_seed"] = stats.pop("lq_minus_native_by_seed")
    return {
        "game": "flight-bullet",
        "step": 200,
        "columns": ["zero", "best feasible response"],
        "lq": a.mean(0).tolist(),
        "box": b.mean(0).tolist(),
        "lq_minus_box": stats,
        "rows": rows,
    }


if __name__ == "__main__":
    print(json.dumps(compare(*map(Path, sys.argv[1:])), allow_nan=False, indent=2))
