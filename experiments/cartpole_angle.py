"""Paired angle stress test of the frozen 50-move CartPole planners."""

import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .cartpole_records import write
from .cartpole_transfer import worker
from .cartpole_verify import verify
from .contexts import TEST, contexts

ARMS = ("native", "tangent")
SCALE = [1, 1, 6, 1]  # Widen only the initial angle, to +/- 0.30 radians.
CASES = 64
ITERATION = 5000
DELTA = 0.001
BUDGET = 40


def coverage(folder):
    """Recheck the cold solves that determined the angle range, without scoring."""
    import torch

    from .cartpole_amortized import load

    torch.set_num_threads(1)
    states, priors = contexts("cartpole", CASES, TEST)
    scales = {"all_x4": [4] * 4, "angle_x6": SCALE, "angle_x7": [1, 1, 7, 1]}
    failures = {k: [] for k in scales}
    for arm in ARMS:
        for seed in range(5):
            path = folder / f"{arm}-{seed}.npz"
            with np.load(path, allow_pickle=False) as meta:
                if str(meta["arm"]) != arm or int(meta["seed"]) != seed:
                    raise ValueError("Checkpoint does not match arm and seed")
            network, signals, tree = load(path, ITERATION)
            with torch.no_grad():
                for name, scale in scales.items():
                    for j, (x, p) in enumerate(
                        zip(states * scale, priors, strict=True)
                    ):
                        logits = network(torch.tensor(x), torch.tensor(p))
                        mass = signals.masses(logits, p).numpy()
                        if np.any(mass.sum(axis=1) == 0):
                            reason = "zero path reach"
                        else:
                            try:
                                tree.solve(x, mass, tol=1e-12)
                                continue
                            except ArithmeticError as exc:
                                reason = str(exc)
                        failures[name].append(
                            {"arm": arm, "seed": seed, "case": j, "reason": reason}
                        )
    return failures


def jobs(folder, out):
    for seed in (-1, 0, 1, 2, 3, 4):
        kind = "immediate" if seed == -1 else "net"
        width = 4 if seed == 0 else 8
        for start in range(0, CASES, width):
            indices = list(range(start, start + width))
            for arm in ARMS:
                yield (
                    folder,
                    out,
                    ITERATION,
                    arm,
                    seed,
                    kind,
                    indices,
                    BUDGET,
                    DELTA,
                    SCALE,
                )


def evaluate(job):
    folder, out, _, arm, seed, kind, indices, *_ = job
    if worker(job):
        raise ArithmeticError(
            f"Incomplete {arm}-{kind}-{seed} starting at {indices[0]}"
        )
    directory = out / f"{arm}-{kind}-{seed}"
    records = verify((folder, directory, indices))
    (directory / f"bullet-{indices[0]}.json").write_text(
        json.dumps(records, allow_nan=False) + "\n"
    )


def collect(out):
    """Join each attack with the independent Bullet check for that policy and case."""
    for _, _, _, arm, seed, kind, indices, *_ in jobs(None, out):
        base = out / f"{arm}-{kind}-{seed}"
        replay = json.loads((base / f"bullet-{indices[0]}.json").read_text())
        for j, check in zip(indices, replay, strict=True):
            data = json.loads((base / f"{j}.json").read_text())
            if (check["policy"], check["case"]) != (base.name, j) or (
                data["arm"],
                data["seed"],
                data["kind"],
                data["case"],
            ) != (arm, seed, kind, j):
                raise ValueError("Mismatched attack and simulator records")
            if data["scale"] != SCALE or data["prior"][1] != 1 - data["prior"][0]:
                raise ValueError("Mismatched angle panel")
            row = {
                k: data[k]
                for k in (
                    "arm",
                    "kind",
                    "seed",
                    "case",
                    "delta",
                    "iteration",
                    "budget",
                    "cost",
                    "accuracy",
                    "active",
                    "peak_u",
                    "peak_v",
                    "early",
                )
            }
            row.update({f"x{i}": x for i, x in enumerate(data["x"])})
            row["p0"] = data["prior"][0]
            for i, trial in zip(range(2), data["trials"], strict=True):
                row.update(
                    {
                        f"{k}_{i}": trial[k]
                        for k in ("cost", "steps", "success", "residual")
                    }
                )
            row.update({k: check[k] for k in ("edges", "state_error", "cost_error")})
            yield row


def summarize(path):
    """Refuse incomplete grids and compare costs only after every replay passes."""
    from .simulator_comparison import percent

    states, priors = contexts("cartpole", CASES, TEST)
    states *= SCALE
    from oslqg_bench.lq.cartpole_signals import Signals

    expected_edges = {-1: 100}
    for seed in range(5):
        tree = Signals(seed, 0.03).physical("native")
        expected_edges[seed] = len(tree.nodes) - 1
    costs = {}
    active = {arm: set() for arm in ARMS}
    trials = failed = edges = 0
    disagreement = cost_error = state_error = 0.0
    with path.open() as stream:
        for r in csv.DictReader(stream):
            arm, seed, j = r["arm"], int(r["seed"]), int(r["case"])
            key = arm, seed, j
            if (
                key in costs
                or arm not in ARMS
                or seed not in range(-1, 5)
                or j not in range(CASES)
                or r["kind"] != ("immediate" if seed == -1 else "net")
                or int(r["iteration"]) != ITERATION
                or float(r["delta"]) != DELTA
                or int(r["budget"]) != BUDGET
            ):
                raise ValueError("Invalid or duplicate angle case")
            if [float(r[f"x{i}"]) for i in range(4)] != states[j].tolist() or float(
                r["p0"]
            ) != priors[j, 0]:
                raise ValueError("Unpaired start or prior")
            values = [float(r[f"cost_{i}"]) for i in range(2)]
            if (
                not np.isfinite(values).all()
                or float(r["cost"]) != max(values)
                or float(r["early"]) != 0
                or int(r["edges"]) != expected_edges[seed]
                or any(not 0 <= float(r[k]) <= 1 for k in ("peak_u", "peak_v"))
                or any(
                    not 0 <= float(r[k]) <= 1e-11 for k in ("state_error", "cost_error")
                )
            ):
                raise ValueError("Invalid response or simulator replay")
            for i in range(2):
                if not 1 <= int(r[f"steps_{i}"]) <= BUDGET or r[f"success_{i}"] not in (
                    "True",
                    "False",
                ):
                    raise ValueError("Invalid response budget or status")
                trials += 1
                failed += r[f"success_{i}"] == "False"
            if int(r["active"]) > 0:
                active[arm].add(j)
            costs[key] = max(values)
            edges += int(r["edges"])
            disagreement = max(disagreement, abs(values[1] - values[0]))
            cost_error = max(cost_error, float(r["cost_error"]))
            state_error = max(state_error, float(r["state_error"]))
    if len(costs) != len(ARMS) * 6 * CASES:
        raise ValueError("Incomplete angle panel")

    def compare(seeds):
        native, tangent = [
            np.array([[costs[a, i, j] for j in range(CASES)] for i in seeds])
            for a in ARMS
        ]
        diff = tangent - native
        estimate, lo, hi = percent(diff, tangent)
        return {
            "pairs": int(diff.size),
            "native_cost": float(native.mean()),
            "tangent_cost": float(tangent.mean()),
            "reduction_percent": estimate,
            "paired_95_percent_interval": [lo, hi],
            "native_lower": int((diff > 0).sum()),
            "native_higher": int((diff < 0).sum()),
            "reduction_percent_by_seed": (
                100 * diff.mean(1) / tangent.mean(1)
            ).tolist(),
        }

    return {
        "protocol": {
            "scale": SCALE,
            "cases": CASES,
            "test_seed": TEST,
            "iteration": ITERATION,
            "delta": DELTA,
            "budget": BUDGET,
        },
        "net": compare(range(5)),
        "immediate": compare([-1]),
        "active_cases": {k: sorted(v) for k, v in active.items()},
        "checks": {
            "attacks": trials,
            "failed_stop": failed,
            "max_start_difference": disagreement,
            "replayed_edges": edges,
            "max_state_error": state_error,
            "max_cost_error": cost_error,
        },
    }


def export(out):
    write(out / "angle.csv", collect(out))
    result = summarize(out / "angle.csv")
    (out / "angle.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )


def run(folder, out, workers):
    out.mkdir(exist_ok=False, parents=True)
    screen = coverage(folder)
    (out / "angle-screen.json").write_text(json.dumps(screen, indent=2) + "\n")
    if screen["angle_x6"]:
        raise ArithmeticError("Incomplete coverage at the specified angle range")
    with ProcessPoolExecutor(max_workers=workers) as pool:
        list(pool.map(evaluate, jobs(folder, out)))
    export(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="Saved CartPole training checkpoints")
    parser.add_argument("out", type=Path, help="Fresh evaluation directory")
    parser.add_argument("--workers", type=int, default=4)
    run(**vars(parser.parse_args()))
