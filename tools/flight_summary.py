"""Reproduce the paired PyBullet cost differences from 30 saved trials."""

import json
from pathlib import Path

import numpy as np
from scipy.stats import t


def main():
    path = Path(__file__).resolve().parents[1] / "results/simultaneous/flight-panel.json"
    data = json.loads(path.read_text())
    rows = data["rows"]
    seeds = sorted({r["seed"] for r in rows})
    cases = [{(r["scenario"], r["prior"]) for r in rows if r["seed"] == s} for s in seeds]
    if len(rows) != 30 or len(seeds) != 5 or any(len(c) != 6 or c != cases[0] for c in cases):
        raise ValueError("Expected the same six cases for each of five seeds")
    # Columns are zero disturbance and best feasible disturbance found.
    delta = np.array([r["lq"]["costs"] for r in rows]) - np.array(
        [r["box"]["costs"] for r in rows]
    )
    means = np.array([delta[[r["seed"] == s for r in rows]].mean(0) for s in seeds])
    avg = means.mean(0)
    radius = t.ppf(0.975, len(seeds) - 1) * means.std(0, ddof=1) / np.sqrt(len(seeds))
    for key, values in zip(("mean", "lower", "upper"), (avg, avg - radius, avg + radius)):
        np.testing.assert_allclose(values, data["lq_minus_box"][key], atol=1e-12, rtol=0)
    for label, m, r in zip(data["columns"], avg, radius, strict=True):
        print(f"{label}  {m:.6g}  95% CI [{m-r:.6g}, {m+r:.6g}]")


if __name__ == "__main__":
    main()
