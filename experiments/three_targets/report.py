"""Summarize the full cohort using the increase in explained target variance."""

import csv
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
from matplotlib import pyplot as plt


def summarize(rows):
    values = np.array(
        [
            [
                float(r[k])
                for k in (
                    "J",
                    "L",
                    "B",
                    "p1_deviation",
                    "p2_deviation",
                    "nashconv",
                    "exploitability",
                )
            ]
            for r in rows
        ]
    )
    j, l, b, d1, d2, nash, ex = values.T
    np.testing.assert_allclose(
        [j - l, b - j, d1 + d2, nash / 2], [d1, d2, nash, ex], atol=1e-14, rtol=0
    )
    np.testing.assert_allclose(l, -2880 / 6413, rtol=0, atol=1e-15)
    assert min(d1.min(), d2.min()) >= -1e-12
    main = [r for r in rows if float(r["delta"]) == 0.001]
    other = [r for r in rows if float(r["delta"]) == 0.00001]
    steps = [int(r["step"]) for r in main if int(r["seed"]) == 0]
    assert steps == [0, 1, 5, 10, 25, 50, 100, 200, 300, 500, 750, 1000]
    assert [(int(r["seed"]), int(r["step"])) for r in main] == [
        (i, k) for i in range(20) for k in steps
    ]
    assert [(int(r["seed"]), int(r["step"])) for r in other] == [
        (i, 1000) for i in range(20)
    ]

    def series(key):
        return np.array([float(r[key]) for r in main]).reshape(20, -1)

    info = np.stack([series(f"disclosed_{i}")[:, -1] for i in range(1, 11)], axis=1)
    increments = np.diff(info, axis=1, prepend=0)
    assert increments.min() > -1e-10 and info.max() <= 1 + 1e-10
    times = increments.argmax(axis=1) / 10
    exploit = series("exploitability")
    result = {"largest_disclosure_time": times.tolist()}
    for key in ["p1_deviation", "p2_deviation", "nashconv", "exploitability"]:
        y = series(key)
        result[key] = {
            "initial_median": float(np.median(y[:, 0])),
            "final_median": float(np.median(y[:, -1])),
            "final_mean": float(y[:, -1].mean()),
            "final_min": float(y[:, -1].min()),
            "final_max": float(y[:, -1].max()),
        }
    for key in [
        "control_error",
        "root_error",
        "response_error",
        "gradient_error",
        "root_difference",
    ]:
        result[key] = float(series(key).max())
    result["max_encoder_effect"] = float(
        np.max(
            abs(exploit[:, -1] - np.array([float(r["exploitability"]) for r in other]))
        )
    )
    for time in np.unique(times):
        group = times == time
        result[str(time)] = {
            "count": int(group.sum()),
            "median": float(np.median(exploit[group, -1])),
            "minimum_share": float(increments[group].max(1).min()),
        }
    return result, np.array(steps), exploit, info, times


def plot(out, steps, exploit, info, times):
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
            "axes.labelsize": 10,
        }
    )
    fig, axes = plt.subplots(
        1,
        3,
        figsize=(10.3, 3.12),
        gridspec_kw={"width_ratios": [0.83, 1.04, 1.1]},
        layout="constrained",
    )
    a, b, c = axes
    colors = {0.4: "#BC551B", 0.5: "#006E75"}
    for ax, title in zip(
        axes,
        ["a   Analytical paths", "b   Information revealed", "c   Pair exploitability"],
    ):
        ax.set_title(title, loc="left", weight="bold", size=11, pad=10)
    for angle in np.arange(3) * 2 * np.pi / 3:
        t = np.array([np.cos(angle), np.sin(angle)])
        h = (9.5 - np.arange(10)) / 100
        for s, r, color, style, marker, label in [
            (5, 0.025, "#294D80", "-", "o", "P1"),
            (6, 0.1, "#B56529", "--", "s", "P2"),
        ]:
            u = h * (np.arange(10) >= s) / (0.1 * r + h[s:] @ h[s:])
            pos = np.cumsum((np.cumsum(u) - 0.5 * u) / 100)
            a.plot(
                *np.outer(np.r_[0, pos], t).T,
                color=color,
                ls=style,
                marker=marker,
                lw=1.6,
                ms=3.5,
                label=label if angle == 0 else None,
            )
        a.plot(*t, "*", ms=12, color="#202836")
    a.set(xlim=(-0.8, 1.2), ylim=(-1.0, 1.0), aspect="equal")
    a.axis("off")
    a.legend(
        ncol=2,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.2),
        frameon=False,
        fontsize=9,
    )
    for ax in [b, c]:
        ax.grid(axis="y", color="#dce2e6", lw=0.65)
        ax.set_axisbelow(True)
    for time in sorted(colors):
        mask = times == time
        for ax, x, Y in [
            (b, np.arange(10) / 10, info[mask]),
            (c, steps, exploit[mask]),
        ]:
            for y in Y:
                ax.plot(
                    x,
                    y,
                    drawstyle="steps-post" if ax is b else "default",
                    color=colors[time],
                    lw=0.85,
                    alpha=0.3,
                )
            ax.plot(
                x,
                np.median(Y, axis=0),
                drawstyle="steps-post" if ax is b else "default",
                color=colors[time],
                marker="o" if time == 0.5 else "s",
                ms=3.8,
                lw=1.9,
                label=f"{time} s  ({mask.sum()} runs)",
            )
    b.set(
        xlabel="Time of action (s)",
        xticks=[0, 0.2, 0.4, 0.6, 0.8],
        yticks=[0, 0.25, 0.5, 0.75, 1],
        ylim=(-0.04, 1.04),
    )
    c.set(yscale="log", xlabel="Training updates", xticks=[0, 250, 500, 750, 1000])
    c.legend(loc="upper right", frameon=False, fontsize=9)
    fig.savefig(out / "triangle.pdf", metadata={"CreationDate": None})
    fig.savefig(out / "triangle.png", dpi=155)
    plt.close(fig)


if __name__ == "__main__":
    source, out = map(Path, sys.argv[1:])
    out.mkdir(exist_ok=True, parents=True)
    rows = []
    files = [source / f"run-{i}.csv" for i in range(20)]
    if not any(path.exists() for path in files):
        files = [source / "scores.csv"]
    for path in files:
        with path.open() as stream:
            rows.extend(csv.DictReader(stream))
    result, *data = summarize(rows)
    print(json.dumps(result, indent=2))
    (out / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    with (out / "scores.csv").open("w") as stream:
        writer = csv.DictWriter(stream, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    plot(out, *data)
