"""Verify paired simulator files and validation curves for the planning appendix."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from oslqg_bench.engines import make_engine
from oslqg_bench.experiment import checkpoint_id, restore, save_json
from oslqg_bench.report import interval, paired, score
from oslqg_bench.rollout import scenario
from oslqg_bench.tasks import make_task


def compare_runs(files, start):
    runs = [json.loads(path.read_text()) for path, ck in files]
    for d, (_, ck) in zip(runs, files):
        assert d["checkpoint"] == checkpoint_id(ck)
        assert (
            d["start"] == start
            and d["scenarios"] == 100
            and d["timing"] == "simultaneous"
        )
        assert d["online"] == 0 and d["actuator_noise"] == 0 and d["updates"] == 300
        assert len(d["opponents"]) == 5 and d["opponents"] == runs[0]["opponents"]
        assert (
            d["steps"] == runs[0]["steps"]
            and d["config"]["seed"] == runs[0]["config"]["seed"]
        )
        assert len(d["episodes"]) == 500
        paired(d["episodes"], runs[0]["episodes"])
    return [score(d["episodes"])["worst_cost"] for d in runs]


@torch.no_grad()
def validation_curve(original, out):
    task = make_task("cartpole")
    e = make_engine(task)
    states = []
    try:
        for index in range(900000, 900030):
            reset, p, k, *_ = scenario(index)
            states.append((e.reset(reset, k).copy(), p))
    finally:
        e.close()
    result = {}
    for mode in ["raw", "unit"]:
        for update in [300, 600, 900]:
            vals = []
            for seed in range(5):
                initial = (
                    out / f"{seed}.pt"
                    if mode == "unit"
                    else original / f"seed-{seed}/policies/riccati.pt"
                )
                path = (
                    initial
                    if update == 300
                    else out / f"curve/{mode}-{seed}-{update}.pt"
                )
                c, m = restore(path, "cpu")
                assert c["config"]["seed"] == seed and m.unit_state == (mode == "unit")
                assert len(c["updates"]) == update
                vals.extend(
                    [
                        [
                            float(m.objective(x, p, 4, o))
                            for o in ["learned", "immediate"]
                        ]
                        for x, p in states
                    ]
                )
            u, v = np.mean(vals, 0)
            result[f"{mode}-{update}"] = float(100 * (u / v - 1))
    return result


def main(paper, out):
    cart, nav = paper / "cartpole", paper / "navigation"
    costs = {"cartpole": [], "navigation": [], "navigation_fresh": []}
    for seed in range(5):
        base = cart / f"seed-{seed}/policies"
        paths = [
            (
                out / f"fresh/{name}-{seed}.json",
                out / f"{seed}.pt" if name == "unit" else base / f"{name}.pt",
            )
            for name in ("riccati", "unit", "immediate")
        ]
        costs["cartpole"].append(compare_runs(paths, 1100000))
        root = nav / f"seed-{seed}"
        checkpoint = root / "policies/riccati.pt"
        paths = [
            (root / "test/riccati.json", checkpoint),
            (out / f"test-guard-navigation-{seed}.json", checkpoint),
        ]
        assert json.loads(paths[1][0].read_text())["mode"] == "guarded"
        costs["navigation"].append(compare_runs(paths, 1000000))
        paths = [
            (out / f"fresh-{label}-navigation-{seed}.json", checkpoint)
            for label in ("raw", "guard")
        ]
        for (path, _), mode in zip(paths, ("learned", "guarded")):
            assert json.loads(path.read_text())["mode"] == mode
        costs["navigation_fresh"].append(compare_runs(paths, 1100000))
    report = {
        "costs_by_seed": costs,
        "validation_excess_percent": validation_curve(cart, out),
    }
    for task, values in costs.items():
        a = np.array(values)
        report[task] = {
            "means": a.mean(0).tolist(),
            "change": interval(a[:, 1] - a[:, 0]),
        }
    save_json(out / "checks.json", report)
    print(report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("paper", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    main(args.paper, args.out)
