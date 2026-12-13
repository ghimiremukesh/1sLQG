"""Recompute the flight appendix from stored episodes without running PyBullet."""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import fmean
from zipfile import ZipFile

METHODS = (
    "riccati", "extragradient", "cams", "ppo", "recurrent", "immediate", "nonrevealing"
)


def physical(rows):
    return {
        "episodes": len(rows),
        "cost": fmean(r["cost"] for r in rows),
        "early_stops": sum(r["decisions"] < 30 for r in rows),
        "posterior": fmean(r["first_posterior"][r["type"]] for r in rows),
        "min_posterior": min(r["first_posterior"][r["type"]] for r in rows),
        **{
            key: fmean(r["metrics"][key] for r in rows)
            for key in ("goal_error_m", "opponent_goal_error_m", "separation_m")
        },
        **{
            key + "2": fmean(r["metrics"][key] ** 2 for r in rows)
            for key in ("goal_error_m", "separation_m")
        },
    }


def flight_results(report):
    data = json.loads(report.read_text())
    task = data["task"]
    archive = report.with_name(task + "-episodes.zip")
    if hashlib.sha256(archive.read_bytes()).hexdigest() != data["archives"][archive.name]:
        raise ValueError("Episode archive does not match the report.")
    frozen = data["frozen"]
    bank = {"passive": "passive", "random": "random", "myopic": "myopic"}
    bank.update(frozen["opponents"])
    expected = {(o, i) for o in bank for i in range(1_000_000, 1_000_100)}
    results, scenarios = {}, {}
    with ZipFile(archive) as z:
        for method in METHODS:
            rows = []
            for seed in range(5):
                name = f"seed-{seed}/test/{method}.json"
                doc = json.loads(z.read(name))
                episodes = doc["episodes"]
                if (
                    doc["config"]["task"] != task
                    or doc["config"]["seed"] != seed
                    or doc["steps"] != 30
                    or doc["timing"] != "simultaneous"
                    or doc["checkpoint"] != frozen["policies"][f"{seed}/{method}"]
                    or doc["opponents"] != bank
                    or len(episodes) != len(expected)
                    or {(e["opponent"], e["scenario"]) for e in episodes} != expected
                ):
                    raise ValueError(f"Incompatible run in {name}")
                for e in episodes:
                    context = (e["type"], e["prior"], e["reset_seed"])
                    if scenarios.setdefault(e["scenario"], context) != context:
                        raise ValueError(f"Unpaired scenario in {name}")
                rows.extend(episodes)
            results[method] = {
                "uniform": physical(rows),
                "by_opponent": {
                    o: physical([r for r in rows if r["opponent"] == o]) for o in bank
                },
            }
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    print(json.dumps(flight_results(parser.parse_args().report), indent=2))
