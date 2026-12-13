"""Paper scores. Input files must share a split, horizon and opponent pool per task."""

from collections import defaultdict
import json
from pathlib import Path

import numpy as np
from .experiment import save_json
from .tasks import PRIMARY_TASKS, make_task


def interval(values):
    x = np.asarray(values, dtype=float)
    result = {"mean": float(x.mean()), "training_seeds": len(x)}
    if len(x) > 1:
        bootstrap = (
            np.random.default_rng(1701)
            .choice(x, size=(4000, len(x)), replace=True)
            .mean(axis=1)
        )
        result["ci95"] = np.quantile(bootstrap, [0.025, 0.975]).tolist()
    return result


def score(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["opponent"]].append(row)
    means = {
        opp: float(np.mean([r["cost"] for r in sample]))
        for opp, sample in groups.items()
    }
    timings = np.concatenate([r["latency_ms"] for r in rows])
    metrics = {}
    for kind in (0, 1):
        sample = [r for r in rows if r["type"] == kind]
        if sample:
            metrics[str(kind)] = {
                key: float(np.mean([r["metrics"][key] for r in sample]))
                for key in sample[0]["metrics"]
            }
    return {
        "worst_cost": max(means.values()),
        "opponent_means": means,
        "p95_ms": float(np.percentile(timings, 95)),
        "physical_by_type": metrics,
        "termination_rate": float(np.mean([r["native_terminated"] for r in rows])),
    }


def paired(left, right):
    def indexed(rows):
        return {
            (
                r["opponent"],
                r["scenario"],
                r["reset_seed"],
                r["type"],
                tuple(r["prior"]),
            ): r["cost"]
            for r in rows
        }

    a, b = indexed(left), indexed(right)
    if a.keys() != b.keys() or len(a) != len(left) or len(b) != len(right):
        raise ValueError("Unpaired or duplicate scenarios.")
    diffs = np.array([a[key] - b[key] for key in sorted(a)])
    return {
        "win_fraction": float(np.mean(diffs < 0)),
        "tie_fraction": float(np.mean(diffs == 0)),
        "cost_difference": float(diffs.mean()),
    }


def summarize(args):
    if args.budget_ms <= 0 or args.cost_tolerance < 0:
        raise ValueError(
            "Use a positive timing budget and nonnegative absolute cost tolerance."
        )
    runs = defaultdict(lambda: defaultdict(dict))
    settings = {}
    protocol = {}
    opponents = {}
    for file in args.files:
        doc = json.loads(Path(file).read_text())
        cfg = doc["config"]
        task, seed = cfg["task"], cfg["seed"]
        tag = cfg["method"] if doc["mode"] == "learned" else doc["mode"]
        key = (task, tag)
        spec = (
            {k: v for k, v in cfg.items() if k != "seed"},
            doc["updates"],
            doc["online"],
        )
        ident = (
            doc.get("timing", "primal"),
            doc["start"],
            doc["scenarios"],
            doc["steps"],
            doc.get("actuator_noise", 0.0),
            sorted(doc["opponents"]),
            {"physics_gpu": None, **doc["hardware"]},
        )
        if (
            protocol.setdefault(task, ident) != ident
            or settings.setdefault(key, spec) != spec
        ):
            raise ValueError(
                f"Incompatible protocol or hyperparameters in {file}. Summarize each sweep setting separately."
            )
        if opponents.setdefault(task, doc["opponents"]) != doc["opponents"]:
            raise ValueError(f"Opponent checkpoints differ in {file}.")
        if seed in runs[task][tag]:
            raise ValueError(f"Duplicate {task}/{tag}/seed {seed}")
        expected = {
            (name, i)
            for name in doc["opponents"]
            for i in range(doc["start"], doc["start"] + doc["scenarios"])
        }
        if {(r["opponent"], r["scenario"]) for r in doc["episodes"]} != expected or len(
            doc["episodes"]
        ) != len(expected):
            raise ValueError(f"Incomplete or duplicate opponents/scenarios in {file}")
        runs[task][tag][seed] = (doc["episodes"], score(doc["episodes"]))
    tables = {}
    pairs = {}
    comparisons = {}
    family_outcomes = {}
    for task, methods in runs.items():
        seeds = sorted(next(iter(methods.values())))
        if any(sorted(d) != seeds for d in methods.values()):
            raise ValueError(f"Different training seeds across methods for {task}.")
        table = {}
        tables[task] = table
        for tag, by_seed in methods.items():
            scores = [by_seed[i][1] for i in seeds]
            lat = [v["p95_ms"] for v in scores]
            table[tag] = {
                "worst_cost": interval([v["worst_cost"] for v in scores]),
                "p95_ms": interval(lat),
                "within_budget": max(lat) <= args.budget_ms,
                "by_seed": {i: by_seed[i][1] for i in seeds},
            }
        if "riccati" not in table:
            continue
        base = methods["riccati"]
        comparisons[task] = {}
        for tag in ("immediate", "fixed", "cams", "extragradient"):
            if tag not in methods:
                continue
            per_seed = {i: paired(base[i][0], methods[tag][i][0]) for i in seeds}
            diff = [
                base[i][1]["worst_cost"] - methods[tag][i][1]["worst_cost"]
                for i in seeds
            ]
            item = {
                k: interval([v[k] for v in per_seed.values()])
                for k in next(iter(per_seed.values()))
            }
            comparisons[task][tag] = item
            item["worst_cost_difference"] = interval(diff)
            eligible = table["riccati"]["within_budget"] and table[tag]["within_budget"]
            item["both_within_budget"] = eligible
            if tag == "immediate" and eligible:
                pairs[task] = per_seed
            if tag == "cams" and eligible:
                family_outcomes[task] = int(np.sign(-np.mean(diff)))
            if tag == "extragradient":
                match = abs(np.mean(diff)) <= args.cost_tolerance
                item["cost_matched"] = bool(match)
                if match and eligible:
                    item["p95_speedup_numerical_over_riccati"] = interval(
                        [
                            methods[tag][i][1]["p95_ms"] / base[i][1]["p95_ms"]
                            for i in seeds
                        ]
                    )
    report = {
        "budget_ms": args.budget_ms,
        "cost_tolerance": args.cost_tolerance,
        "timing_by_task": {task: ident[0] for task, ident in protocol.items()},
        "tasks": tables,
        "paired_riccati_vs": comparisons,
    }
    # Keep optional flight variants visible in per-task tables only.
    report["primary_tasks"] = list(PRIMARY_TASKS)
    if set(PRIMARY_TASKS) <= pairs.keys() or set(PRIMARY_TASKS) <= family_outcomes.keys():
        # Horizons differ by task. Splits, timing convention and evaluation host must match.
        def session(task):
            timing, start, count, _, noise, _, hardware = protocol[task]
            return timing, start, count, noise, hardware

        if any(session(t) != session("navigation") for t in PRIMARY_TASKS):
            raise ValueError(
                "Use the same evaluation hardware, timing protocol and split across "
                "primary tasks, or summarize each task separately."
            )
        seeds = sorted(runs["navigation"].get("riccati", {}))
        if any(sorted(runs[t].get("riccati", {})) != seeds for t in PRIMARY_TASKS):
            raise ValueError("The four primary tasks need the same Riccati training seeds.")
        if set(PRIMARY_TASKS) <= pairs.keys():
            report["equal_family_immediate_revelation"] = {
                metric: interval([
                    np.mean([pairs[t][seed][metric] for t in PRIMARY_TASKS])
                    for seed in seeds
                ])
                for metric in ("win_fraction", "tie_fraction")
            }
        if set(PRIMARY_TASKS) <= family_outcomes.keys():
            labels = {1: "win", 0: "tie", -1: "loss"}
            families = {
                make_task(t).family: labels[family_outcomes[t]] for t in PRIMARY_TASKS
            }
            report["riccati_vs_cams_families"] = families
            report["families_won"] = list(families.values()).count("win")
    save_json(args.output, report)
    print(args.output)


def plot(args):
    import matplotlib.pyplot as plt

    doc = json.loads(Path(args.file).read_text())
    task = make_task(doc["config"]["task"])
    row = next(
        (r for r in doc["episodes"] if r["opponent"] == args.opponent and "trace" in r),
        None,
    )
    if row is None:
        raise ValueError("Evaluate with --trace and select an opponent in that file.")
    trace = row["trace"]
    x = np.asarray(trace["state"])
    time = np.arange(len(x)) * task.dt
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(8, 3.2), layout="constrained")
    if task.family in ("flight", "navigation"):
        for j, label in enumerate(("Informed player", "Opponent")):
            pos = x[:, 2 * j * task.nu : 2 * j * task.nu + 2]
            (line,) = ax.plot(*pos.T, label=label, lw=2)
            ax.scatter(*pos[0], color=line.get_color(), s=16)
        ax.scatter(
            *task.targets[:, :2].T,
            marker="x",
            s=70,
            color="gray",
            label="Candidate goals",
        )
        ax.scatter(
            *task.targets[row["type"], :2],
            marker="*",
            s=100,
            color="#e58a19",
            label="Private goal",
        )
        ax.set_aspect("equal", adjustable="datalim")
        ax.set(xlabel="x", ylabel="y")
    elif task.family == "cartpole":
        ax.plot(time, x[:, 2], label="Pole angle (rad)")
        ax.plot(time[1:], np.asarray(trace["p1"])[:, 0] * 6, label="Control (N)")
        ax.plot(time[1:], np.asarray(trace["p2"])[:, 0] * 1.5, label="Disturbance (N)")
        ax.set_xlabel("Time (s)")
    else:
        ax.plot(
            time,
            np.linalg.norm(x[:, :3] - task.targets[row["type"], :3], axis=1),
            label="Position error (m)",
        )
        ax.plot(time, x[:, 3] - task.targets[row["type"], 3], label="Yaw error (rad)")
        ax.set_xlabel("Time (s)")
    ax.legend(fontsize=8)
    bx.step(
        time, np.array(trace["belief"])[:, row["type"]], where="post", color="#286b70"
    )
    bx.set(
        xlabel="Time (s)",
        ylabel="Public probability of the true type",
        ylim=(-0.03, 1.03),
    )
    fig.savefig(args.output, dpi=170)
    plt.close(fig)
