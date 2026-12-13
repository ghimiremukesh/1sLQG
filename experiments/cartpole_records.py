"""Export the per-case costs, search statistics and training traces for audit."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .cartpole_summary import paired
from .cartpole_tree import ARMS


def rows(folder, summary):
    for arm in ARMS:
        y = []
        for kind in ("net", "immediate", "pool"):
            for seed in range(5) if kind == "net" else [-1]:
                vals = []
                for j in range(64):
                    f = folder / f"{arm}-{kind}-{seed}" / f"{j}.json"
                    d = json.loads(f.read_text())
                    if d.get("failure"):
                        raise ArithmeticError(f)
                    if any(d[k] != v for k, v in summary["protocol"].items()):
                        raise ValueError("Mismatched protocol")
                    vals.append(d["cost"])
                    item = {
                        k: d[k]
                        for k in (
                            "arm",
                            "kind",
                            "seed",
                            "case",
                            "scale",
                            "delta",
                            "iteration",
                            "budget",
                            "cost",
                            "accuracy",
                            "primal",
                            "raw_max",
                            "active",
                            "shifts",
                            "peak_u",
                            "peak_v",
                            "early",
                            "seconds",
                            "peak_bytes",
                        )
                    }
                    item.update({f"x{i}": x for i, x in enumerate(d["x"])})
                    item["p0"] = d["prior"][0]
                    for i, trial in enumerate(d["trials"]):
                        item.update({f"{k}_{i}": val for k, val in trial.items()})
                    yield item
                if kind == "net":
                    y.append(vals)
                else:
                    np.testing.assert_allclose(
                        np.mean(vals), summary[arm][kind], atol=1e-14, rtol=0
                    )
                    np.testing.assert_allclose(
                        paired(np.asarray(y) - vals)["interval"],
                        summary[arm]["minus_" + kind]["interval"],
                        atol=1e-14,
                        rtol=0,
                    )
        np.testing.assert_allclose(
            np.mean(y, 1), summary[arm]["cost"]["seeds"], atol=1e-14, rtol=0
        )


def traces(folder):
    for arm in ARMS:
        for seed in range(5):
            with np.load(folder / f"{arm}-{seed}.npz", allow_pickle=False) as d:
                for j, it in enumerate(d["iteration"]):
                    item = {
                        "arm": arm,
                        "seed": seed,
                        "iteration": int(it),
                        "validation_mean": float(d["validation"][j].mean()),
                    }
                    item.update(
                        {
                            k: d[k][j].item()
                            for k in (
                                "gradient",
                                "seconds",
                                "peak",
                                "active",
                                "residual",
                            )
                        }
                    )
                    item.update(
                        {
                            k: d[k].item()
                            for k in ("peak_bytes", "setup", "lr", "batch", "branching")
                        }
                    )
                    yield item


def write(path, records):
    data = list(records)
    with path.open("w", newline="") as f:
        out = csv.DictWriter(f, fieldnames=list(data[0]), lineterminator="\n")
        out.writeheader()
        out.writerows(data)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("base", type=Path)
    ap.add_argument("output", type=Path)
    a = ap.parse_args()
    write(a.output / "training.csv", traces(a.base / "net"))
    for name in ("test", "triple", "separation"):
        summary = json.loads((a.output / f"{name}.json").read_text())
        write(a.output / f"{name}.csv", rows(a.base / name, summary))
