"""Separate primal suboptimality and the simultaneous strategy gap."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from tools.paper_style import BLUE, INK, RED, STYLE, panel


def draw(doc, path):
    labels = ["CartPole", "Flight approach", "Flight approach"]
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 3, figsize=(7, 2.53))
        fig.subplots_adjust(left=0.083, right=0.974, bottom=0.30, top=0.76, wspace=0.42)
        for j, (ax, name) in enumerate(
            zip(axes, ["cartpole", "flight-landing", "flight-net"], strict=True)
        ):
            rows = doc[name]
            a = np.array([r["rows"] for r in rows])
            if len(rows) != 5 or not (a[:, :, 0] == a[0, :, 0]).all():
                raise ValueError("Missing seeds or unmatched iterations")
            t = a[0, :, 0]
            simultaneous = a[:, :, 4] - np.array([r["lower"] for r in rows])[:, None]
            primal = a[:, :, 1] - a[:, :, 2]
            for values, color, line, label in [
                (simultaneous, BLUE, "-", "Simultaneous strategy gap"),
                (primal, RED, "--", "Primal optimization error"),
            ]:
                if not np.isfinite(values).all() or np.min(values) <= 0:
                    raise ValueError("Invalid log-scale bound")
                ax.fill_between(
                    t, values.min(0), values.max(0), color=color, alpha=0.16, lw=0
                )
                ax.plot(t, values.mean(0), line, color=color, lw=1.25, label=label)
            ax.set_yscale("log")
            ax.set_xlim(0, t[-1])
            ax.set_ylim((1e-9, 6e-6) if j == 0 else (1e-6, 1.0))
            ax.set_yticks([1e-9, 1e-8, 1e-7, 1e-6] if j == 0 else [1e-6, 1e-4, 1e-2, 1])
            ax.set_xticks(np.linspace(0, t[-1], 5))
            ax.minorticks_off()
            ax.grid(axis="y", lw=0.38, color="#d4d4d4")
            ax.set_axisbelow(True)
            panel(fig, ax.get_position().x0 - 0.023, 0.898, "abc"[j], labels[j])
            ax.text(
                0,
                1.055,
                ["50 moves, direct", "30 moves, direct", "30 moves, network"][j],
                transform=ax.transAxes,
                fontsize=7.4,
                color="#505050",
            )
        axes[0].set_ylabel("Upper bound")
        fig.text(0.535, 0.14, "Training iteration", ha="center", size=8, color=INK)
        fig.legend(
            *axes[0].get_legend_handles_labels(),
            ncol=2,
            loc="lower center",
            bbox_to_anchor=(0.525, -0.003),
            handlelength=2.5,
            fontsize=7.5,
        )
        fig.savefig(
            path, dpi=280, bbox_inches="tight", pad_inches=0.04, facecolor="white"
        )
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    draw(json.loads(args.input.read_text()), args.output)
