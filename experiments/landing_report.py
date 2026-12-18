"""Validate and plot paired ten-step landing results from JSON or fresh checkpoints."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from .landing_match import LOWER, UPPER

ARMS = [
    ("full", "riccati"),
    ("full", "joint"),
    *((f"rate-{rate}", "joint") for rate in (0.003, 0.01, 0.1, 0.3, 0.5, 1, 3)),
]


def load(folder, group, arm, seed):
    path = folder / group / f"{arm}-{seed}.json"
    run = json.loads(path.read_text())
    expected_lr = (
        None if arm == "riccati" else 0.03 if group == "full" else float(group[5:])
    )
    if (
        run["arm"],
        run["seed"],
        run["updates"],
        run["logit_lr"],
        run["command_lr"],
    ) != (arm, seed, 2000, 0.03, expected_lr):
        raise ValueError(path)
    rows = {r["step"]: r for r in run["rows"]}
    if len(rows) != len(run["rows"]) or min(rows) != 0:
        raise ValueError("Missing initial or duplicate checkpoint")
    for r in [*rows.values(), *run["fixed"].values()]:
        np.testing.assert_allclose(
            [r["gap_upper"], r["gap_lower"]],
            [r["B"] - LOWER, r["B"] - UPPER],
            atol=1e-12,
            rtol=0,
        )
    if not np.all(np.diff([r["seconds"] for r in rows.values()]) > 0):
        raise ValueError("Nonmonotone clock")
    return run, rows


def replay(folder, group, arm, seed):
    """Rescore every saved policy. Also execute reduced controls as edge tables."""
    import torch

    from .landing_match import (
        DroneLanding,
        fixed_tree,
        ordered_controls,
        probabilities,
        score,
    )

    torch.set_num_threads(1)
    g = DroneLanding()
    _, rows = load(folder, group, arm, seed)
    maximum = 0.0
    with np.load(folder / group / f"{arm}-{seed}.npz") as ck, torch.no_grad():
        np.testing.assert_array_equal(ck["steps"], list(rows))
        for j, row in enumerate(rows.values()):
            z = torch.from_numpy(ck["param0"][j])
            u = torch.from_numpy(ck["param1"][j]) if arm == "joint" else None
            np.testing.assert_allclose(
                z[0].softmax(-1).numpy(), row["opening"], atol=1e-12, rtol=0
            )
            b = score(g, z, u)["B"]
            np.testing.assert_allclose(b, row["B"], atol=1e-10, rtol=0)
            if u is None:
                _, _, sol = fixed_tree(g, probabilities(z, 10), g.default_prior())
                maximum = max(
                    maximum, abs(b - score(g, z, ordered_controls(g, sol))["B"])
                )
    return maximum


def report(folder, output):
    import torch
    from matplotlib.ticker import FuncFormatter

    from .disclosure_schedule import replay_landing

    torch.set_num_threads(1)
    plt.rcParams["pdf.fonttype"] = 42
    best_fixed_gap = min(replay_landing(s) for s in range(11)) - LOWER
    styles = {
        ("full", "riccati"): ("#006c85", "Tree Riccati", "o"),
        ("full", "joint"): ("#b54d1b", "Joint Adam (0.03)", "s"),
        ("rate-1", "joint"): ("#78539a", "Joint Adam (1)", "^"),
    }
    fig, axes = plt.subplots(1, 2, figsize=(7, 2.6), layout="constrained", sharey=True)
    steps = np.arange(0, 2001, 100)
    limits = [0, 5, 10, 15, 20]
    fixed = None
    for group, arm in ARMS:
        by_step, by_time, elapsed, peak, errors = [], [], [], [], []
        for seed in range(5):
            run, rows = load(folder, group, arm, seed)
            if fixed is None:
                fixed = run["fixed"]
            if run["fixed"] != fixed or run["limits"] != limits[1:]:
                raise ValueError("Different baselines or budgets")
            timed = [rows[i] for i in [0, *run["milestones"]]]
            if any(r["seconds"] < t for r, t in zip(timed, limits, strict=True)):
                raise ValueError("Budget checkpoint too early")
            opening = np.array(timed[-1]["opening"])
            np.testing.assert_allclose(opening.sum(1), 1, atol=1e-12, rtol=0)
            errors.append(0.5 * opening.min(0).sum())
            by_step.append([rows[i]["gap_upper"] for i in steps])
            by_time.append([r["gap_upper"] for r in timed])
            elapsed.append(rows[2000]["seconds"])
            peak.append(run["peak_mib"])
        print(
            "First-signal Bayes error at the last time sample",
            np.mean(errors),
            min(errors),
            max(errors),
        )
        print(
            group, arm, "mean time to 2000, peak MiB", np.mean(elapsed), np.mean(peak)
        )
        for axis, x, series in zip(
            axes, [steps, limits], [by_step, by_time], strict=True
        ):
            y = np.array(series)
            print(
                "endpoint mean and range",
                y[:, -1].mean(),
                y[:, -1].min(),
                y[:, -1].max(),
            )
            if (group, arm) not in styles:
                continue
            color, label, marker = styles[group, arm]
            axis.plot(
                x, y.mean(0), marker=marker, ms=3, lw=1.3, color=color, label=label
            )
            axis.fill_between(x, y.min(0), y.max(0), color=color, alpha=0.17)
    for axis in axes:
        for level, style, label in [
            (fixed["pooling"]["gap_upper"], ":", "Pooling"),
            (fixed["immediate"]["gap_upper"], "--", "Immediate disclosure"),
            (best_fixed_gap, "-.", "Best fixed disclosure time"),
        ]:
            axis.axhline(level, color="#454b54", ls=style, lw=1, label=label, zorder=0)
        axis.spines[["top", "right"]].set_visible(False)
        axis.tick_params(labelsize=8)
        axis.set_yscale("log")
        axis.set_yticks([0.15, 0.25, 0.5, 1, 2, 4])
        axis.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:g}"))
        axis.minorticks_off()
    axes[0].set(xlabel="Training updates", ylabel="P1 exploitability bound")
    axes[1].set(xlabel="Update time (s)", xticks=limits)
    handles, labels = axes[0].get_legend_handles_labels()
    order = [0, 3, 1, 4, 2, 5]
    fig.legend(
        [handles[i] for i in order],
        [labels[i] for i in order],
        loc="outside upper center",
        fontsize=8,
        frameon=False,
        ncol=3,
    )
    metadata = {"CreationDate": None} if output.suffix == ".pdf" else None
    fig.savefig(output, dpi=190, metadata=metadata)
    plt.close(fig)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--replay", action="store_true")
    args = cli.parse_args()
    report(args.folder, args.output)
    if args.replay:
        print(
            "Maximum feedback vs edge-table difference",
            max(
                replay(args.folder, group, arm, seed)
                for group, arm in ARMS
                for seed in range(5)
            ),
        )
