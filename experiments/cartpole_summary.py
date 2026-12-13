"""Paired summaries over shared CartPole cases and independent training seeds."""

import argparse
import json
from pathlib import Path

import numpy as np

from .cartpole_tree import ARMS


def paired(values):
    """Resample cases and training seeds separately, keeping methods paired."""
    values = np.asarray(values)
    if values.ndim != 2 or not np.isfinite(values).all():
        raise ValueError("Expected finite replicate by case costs")
    rng = np.random.default_rng(2026121312)
    n, m = values.shape
    # Product bootstrap weights for the two crossed sources of variation.
    a = rng.multinomial(n, np.full(n, 1 / n), size=10000) / n
    b = rng.multinomial(m, np.full(m, 1 / m), size=10000) / m
    samples = ((a @ values) * b).sum(1)
    return {
        "mean": float(values.mean()),
        "seeds": values.mean(1).tolist(),
        "interval": np.quantile(samples, [0.025, 0.975]).tolist(),
        "negative": int((values < 0).sum()),
        "pairs": int(values.size),
    }


def summarize(folder, replay=None):
    def read(arm, kind, seed):
        base = folder / f"{arm}-{kind}-{seed}"
        rows = []
        for j in range(64):
            r = json.loads((base / f"{j}.json").read_text())
            if "failure" in r:
                raise ArithmeticError(f"Unresolved response {base.name}, case {j}")
            if (r["case"], r["arm"], r["kind"], r["seed"]) != (j, arm, kind, seed):
                raise ValueError("Incorrect indexing")
            if any(r[k] != settings[k] for k in settings):
                raise ValueError("Inconsistent protocol")
            if r["x"] != references[j]["x"] or r["prior"] != references[j]["prior"]:
                raise ValueError("Unpaired starts")
            if (
                len(r["trials"]) != 2
                or r["cost"] != max(t["cost"] for t in r["trials"])
                or max(t["steps"] for t in r["trials"]) > r["budget"]
                or max(r["peak_u"], r["peak_v"]) > 1
            ):
                raise ValueError("Invalid attack")
            rows.append(r)
        return rows

    references = [
        json.loads((folder / "lq-net-0" / f"{j}.json").read_text()) for j in range(64)
    ]
    settings = {k: references[0][k] for k in ("scale", "iteration", "budget", "delta")}
    result = {"protocol": settings}
    values = {}
    all_rows = []
    for arm in ARMS:
        rows = [read(arm, "net", seed) for seed in range(5)]
        net = values[arm] = np.array([[r["cost"] for r in group] for group in rows])
        flat = [r for group in rows for r in group]
        all_rows.extend(flat)
        result[arm] = {
            "cost": paired(net),
            "mean_shifts": float(np.mean([r["shifts"] for r in flat])),
            "accuracy": float(np.mean([r["accuracy"] for r in flat])),
            "active_cases": sorted({r["case"] for r in flat if r["active"]}),
            "peak_raw": max(r["raw_max"] for r in flat),
            "peak_executed": max(r["peak_u"] for r in flat),
        }
        for kind in ("immediate", "pool"):
            ref = read(arm, kind, -1)
            all_rows.extend(ref)
            y = np.array([r["cost"] for r in ref])
            result[arm][kind] = float(y.mean())
            result[arm]["minus_" + kind] = paired(net - y)
    for a, b in [
        ("native", "lq"),
        ("native", "tangent"),
        ("original", "lq"),
        ("tangent", "original"),
    ]:
        result[f"{a}_minus_{b}"] = paired(values[a] - values[b])
    trials = [t for row in all_rows for t in row["trials"]]
    result["checks"] = {
        "policies_and_cases": len(all_rows),
        "trials": len(trials),
        "failed_stop": sum(not t["success"] for t in trials),
        "max_residual": max(t["residual"] for t in trials),
        "max_start_difference": max(
            abs(r["trials"][0]["cost"] - r["trials"][1]["cost"]) for r in all_rows
        ),
        "early": max(r["early"] for r in all_rows),
    }
    if replay:
        rows = json.loads(replay.read_text())
        expected = {
            (f"{r['arm']}-{r['kind']}-{r['seed']}", r["case"]) for r in all_rows
        }
        if len(rows) != len(all_rows) or expected != {
            (r["policy"], r["case"]) for r in rows
        }:
            raise ValueError("Missing replay cases")
        if not all(
            0 <= r["state_error"] <= 1.0e-11
            and 0 <= r["cost_error"] <= 1.0e-11
            and r["edges"] > 0
            for r in rows
        ):
            raise ValueError("Invalid replay errors")
        result["replay"] = {
            "edges": sum(r["edges"] for r in rows),
            "max_state_error": max(r["state_error"] for r in rows),
            "max_cost_error": max(r["cost_error"] for r in rows),
        }
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    ap.add_argument("--replay", type=Path)
    args = ap.parse_args()
    print(json.dumps(summarize(**vars(args)), indent=2, allow_nan=False))
