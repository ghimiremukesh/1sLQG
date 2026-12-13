"""Plot paired cost changes for both private types from the homing archive."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import NullLocator
from paper_style import BLUE, RED, STYLE


def plot(archive, output):
    labels = ["Center, 50/50", "Center, 90/10", "Offset, 90/10", "Offset, 10/90"]
    with np.load(archive) as data, plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(5.2, 2.07))
        fig.subplots_adjust(left=0.205, right=0.975, bottom=0.233, top=0.858)
        ax.axvline(0, lw=0.7, ls="--", color="#666666")
        for row in range(4):
            for t, color in enumerate((BLUE, RED)):
                prefix = f"s{row}_type{t}_"
                delta = data[prefix + "resolve_cost"] - data[prefix + "no_resolve_cost"]
                y = row + (t - 0.5) * 0.35
                lo, q1, q3, hi = np.quantile(delta, [0.1, 0.25, 0.75, 0.9])
                ax.hlines(y, lo, hi, color=color, lw=0.75)
                ax.plot([q1, q3], [y, y], color=color, lw=3.3, solid_capstyle="round")
                ax.plot(
                    delta.mean(),
                    y,
                    "D" if t == 0 else "o",
                    ms=4,
                    mfc="white",
                    mec=color,
                    mew=1,
                    label=None if row else f"Type {t + 1}",
                )
        ax.set_yticks(range(4), labels)
        ax.set_ylim(3.55, -0.55)
        ax.set_xscale("symlog", linthresh=0.05)
        ticks = [-0.4, -0.1, 0, 0.1, 0.4, 1, 3, 7]
        ax.set_xticks(ticks, [f"{v:g}".replace("-", "−") for v in ticks])
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_xlabel("Re-solving cost minus offline cost")
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1), ncol=2, handlelength=1)
        fig.savefig(output, metadata={"CreationDate": None})
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    plot(args.archive, args.output)
