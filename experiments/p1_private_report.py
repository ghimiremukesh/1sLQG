"""Aggregate the held-control response bounds by seed."""

import argparse
import json
from pathlib import Path

import numpy as np

from .cartpole_full import SCENARIOS


def aggregate(root):
    for name in ("cartpole", "flight-landing"):
        for k, folder, delta in [
            (5, "p1-held", 0.001),
            (10, "p1-held", 0.001),
            (10, "p1-small", 1e-6),
        ]:
            if folder == "p1-small" and name != "cartpole":
                continue
            for seed in range(5):
                path = root / folder / f"{name}-{k}-{seed}.json"
                record = json.loads(path.read_text())
                rows = record["rows"]
                if [r["scenario"] for r in rows] != list(SCENARIOS) or (
                    record["seed"],
                    record["game"],
                    record["horizon"],
                    record["separation"],
                ) != (seed, name, k, delta):
                    raise ValueError(f"Unexpected held-grid record at {path}")
                d = {
                    "game": name,
                    "grid": k,
                    "seed": seed,
                    "delta": delta,
                    "contexts": len(rows),
                }
                for key in [
                    "unencoded_labeled",
                    "feasible",
                    "primal",
                    "refitted_controls",
                    "lower_security",
                    "upper",
                    "allowance",
                ]:
                    d[key] = np.mean([r[key] for r in rows])
                d["gap_upper"] = (
                    d["feasible"] if name == "flight-landing" else d["upper"]
                ) - d["lower_security"]
                d["outside_box_count"] = sum(r["max_abs_control"] > 1 for r in rows)
                yield d


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(
        json.dumps(list(aggregate(args.root)), allow_nan=False, indent=2) + "\n"
    )
