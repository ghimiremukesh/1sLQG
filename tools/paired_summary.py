"""Check paired gains at every saved update and print the README endpoints."""

import json
from math import isclose
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1] / "results" / "simultaneous"


def summarize(name, path, seeds):
    data = json.loads((ROOT / path).read_text())
    bounded = path.startswith("one/")
    rows = data if bounded else data["rows"]
    keys = (
        ("L_found", "p1_found", "p2", "nashconv_lower", "exploitability_lower")
        if bounded else ("L", "p1_gain", "p2_gain", "nash_conv", "exploitability")
    )
    values = {}
    for row in rows:
        step = row["step"]
        seed = row["seed"] if seeds > 1 else data["seed"]
        low, p1, p2, total, half = (row[k] for k in keys)
        checks = [(row["J"] - low, p1), (row["B"] - row["J"], p2),
                  (row["B"] - low, total), (p1 + p2, total), (2 * half, total)]
        if not all(isclose(x, y, abs_tol=1e-12, rel_tol=1e-10) for x, y in checks):
            raise ValueError(f"{name} step {step} seed {seed}: inconsistent gains")
        group = values.setdefault(step, {})
        if seed in group:
            raise ValueError(f"{name} step {step}: duplicate seed {seed}")
        group[seed] = (half, p1, p2, total)
    if any(set(group) != set(range(seeds)) for group in values.values()):
        raise ValueError(f"{name}: incomplete seed set")
    end = max(values)
    label = "lower bound" if bounded else "exact"
    initial = mean(row[0] for row in values[0].values())
    half, p1, p2, total = map(mean, zip(*values[end].values(), strict=True))
    print(f"{name:16} {end:5} {initial:12.6g} {half:12.6g}  {label:12} "
          f"{p1:12.6g} {p2:12.6g} {total:12.6g}")


if __name__ == "__main__":
    print("Game             Steps      Initial        Final  Exploitability"
          "      P1 gap       P2 gap     NashConv")
    summarize("hexner", "hexner/paired-initialization.json", 1)
    # Match the panel order in the paired figure and README.
    for group, game in (
        ("joint", "navigation"),
        ("one", "cartpole"),
        ("joint", "flight-bullet"),
        ("joint", "manipulation"),
        ("one", "landing"),
        ("one", "flight-landing"),
    ):
        summarize(game, f"{group}/{game}.json", 5)
