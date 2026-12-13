"""P1-only convergence in the unconstrained finite-horizon LQ games."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import LogLocator

from tools.paper_style import BLUE, INK, STYLE, panel


def draw(doc, path):
    entries = [
        ("hexner", "Hexner"),
        ("landing", "Nominal landing"),
        ("navigation", "Navigation"),
        ("flight-bullet", "Coupled flight"),
        ("manipulation", "TwoArmLift"),
    ]
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 5, figsize=(7.05, 1.98))
        fig.subplots_adjust(left=0.076, right=0.982, bottom=0.27, top=0.79, wspace=0.63)
        for i, (ax, (key, title)) in enumerate(zip(axes, entries, strict=True)):
            r = doc[key]
            gap = np.asarray(r["br_p2"]) - r["value_lower"]
            if not (gap > 0).all() or gap.shape != (5, len(r["update"])):
                raise ValueError("Nonpositive or incomplete trace")
            t = np.array(r["update"])
            ax.set_xlim(0, t[-1])
            ax.set_xticks([0, t[-1] // 2, t[-1]])
            ax.set_yscale("log")
            if key == "landing":
                ax.set_ylim(0.17, 1.4)
                ax.set_yticks([0.2, 0.5, 1], ["0.2", "0.5", "1"])
            else:
                ax.yaxis.set_major_locator(LogLocator(base=10, numticks=5))
            ax.minorticks_off()
            ax.tick_params(pad=2)
            ax.grid(axis="y", lw=0.38, color="#d4d4d4")
            ax.set_axisbelow(True)
            ax.fill_between(t, gap.min(0), gap.max(0), color=BLUE, alpha=0.2, lw=0)
            ax.plot(t, gap.mean(0), color=BLUE, lw=1.15)
            ax.plot(
                t[-1], gap[:, -1].mean(), marker="o", ms=2.7, color=BLUE, clip_on=False
            )
            panel(fig, ax.get_position().x0 - 0.024, 0.936, "abcde"[i], title)
        axes[0].set_ylabel("P1 gap", labelpad=1.5)
        fig.text(0.53, 0.044, "Training iteration", ha="center", color=INK, size=8)
        fig.savefig(
            path, dpi=280, facecolor="white", bbox_inches="tight", pad_inches=0.035
        )
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    draw(json.loads(args.input.read_text()), args.output)
