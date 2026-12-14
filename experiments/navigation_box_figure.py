"""Bounded navigation costs and posterior variance over moves."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter


def draw(source, output):
    data = json.loads(source.read_text())["curves"]
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
            "font.size": 8,
            "pdf.fonttype": 42,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.linewidth": 0.6,
            "axes.edgecolor": "#383A3B",
            "ytick.major.width": 0.6,
            "xtick.major.width": 0.6,
            "xtick.major.size": 2.7,
            "ytick.major.size": 2.7,
        }
    )
    fig, (cost, info) = plt.subplots(1, 2, figsize=(6.7, 2.25))
    fig.subplots_adjust(left=0.115, bottom=0.215, right=0.98, top=0.81, wspace=0.36)
    for ax, tag in [(cost, "a"), (info, "b")]:
        ax.text(-0.22, 1.06, tag, transform=ax.transAxes, weight="bold", fontsize=11)
        ax.grid(axis="y", color="#e7e7e5", lw=0.45)
        ax.set_axisbelow(True)
    for arm, color, marker, label in [
        ("lq", "#a64c2c", "s", "LQ with clipping"),
        ("box", "#006d68", "o", "Trained with bounds"),
    ]:
        rows = [
            r for r in data if r["arm"] == arm and not r["swap"] and r["step"] <= 5000
        ]
        steps = sorted({r["step"] for r in rows})
        x = np.log1p(steps)
        scores = np.array([[r["cost"] for r in rows if r["step"] == i] for i in steps])
        cost.fill_between(
            x, scores.min(1), scores.max(1), color=color, alpha=0.14, lw=0
        )
        cost.plot(
            x,
            scores.mean(1),
            color=color,
            lw=1.3,
            marker=marker,
            ms=3,
            mec="white",
            mew=0.35,
            label=label,
        )
        obs = np.array([r["information"] for r in rows if r["step"] == 5000])
        moves = np.arange(1, 26)
        info.step(moves, obs.mean(0), where="post", color=color, lw=1.3)
        info.plot(
            moves,
            obs.mean(0),
            ls="none",
            color=color,
            marker=marker,
            ms=3.5,
            mec="white",
            mew=0.35,
        )
    ref = next(r["cost"] for r in data if r["arm"] == "analytical")
    cost.axhline(
        ref,
        ls=(0, (3, 2)),
        lw=0.9,
        c="#4b5157",
        label="Analytical LQ with clipping",
        zorder=0,
    )
    ticks = [0, 10, 100, 1000, 5000]
    cost.set(
        xticks=np.log1p(ticks),
        xticklabels=ticks,
        xlabel="Training iteration",
        ylabel="Worst-case P1 cost",
        ylim=(-0.193, -0.017),
    )
    info.set(
        xlim=(17.8, 25.2),
        ylim=(-0.055, 1.055),
        xticks=range(18, 26),
        xlabel="Move observed",
        ylabel="Prior variance explained",
    )
    info.yaxis.set_major_formatter(PercentFormatter(xmax=1))
    fig.legend(
        *cost.get_legend_handles_labels(),
        frameon=False,
        ncol=3,
        loc="upper center",
        bbox_to_anchor=(0.52, 1.01),
        handlelength=2,
        columnspacing=1.8,
        handletextpad=0.5,
    )
    fig.savefig(output, dpi=200, metadata={"Creator": "Matplotlib"})
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    draw(**vars(p.parse_args()))
