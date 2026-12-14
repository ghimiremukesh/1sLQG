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


def cartpole_series(records, reference):
    """Use the upper endpoint of the encoded simultaneous response interval."""
    if (
        reference["game"] != "cartpole"
        or reference["steps"] != 50
        or reference["prior"] != [0.5, 0.5]
    ):
        raise ValueError("Expected the balanced 50-move CartPole reference")
    if sorted(r["seed"] for r in records) != list(range(5)):
        raise ValueError("Expected five distinct direct fits")
    rows = np.asarray([r["rows"] for r in records])
    if rows.ndim != 3 or rows.shape[-1] != 5 or not np.isfinite(rows).all():
        raise ValueError("Invalid CartPole response records")
    steps = rows[0, :, 0]
    if (
        not np.all(rows[:, :, 0] == steps)
        or steps[0] != 0
        or steps[-1] != 2000
        or not np.all(np.diff(steps) > 0)
        or not np.all(steps == np.floor(steps))
    ):
        raise ValueError("Unmatched CartPole checkpoints")
    if any(r["lower"] != reference["lower"] for r in records):
        raise ValueError("Inconsistent reference policy")
    if np.any(rows[:, :, 4] < rows[:, :, 3]) or np.any(
        rows[:, :, 4] < reference["lower"]
    ):
        raise ValueError("Invalid simultaneous response bounds")
    return {
        "update": steps.astype(int),
        "br_p2": rows[:, :, 4],
        "value_lower": reference["lower"],
    }


def plot_gap(ax, key, r):
    """Plot the mean over the five saved runs with their full range."""
    gap = np.asarray(r["br_p2"]) - r["value_lower"]
    if (
        not np.isfinite(gap).all()
        or not (gap > 0).all()
        or gap.shape != (5, len(r["update"]))
    ):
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
    ax.plot(t[-1], gap[:, -1].mean(), marker="o", ms=2.7, color=BLUE, clip_on=False)


HOMING = ("hexner", "landing")
SIMULATORS = ("navigation", "cartpole", "flight-bullet", "manipulation")


def main_rows(doc, cartpole, folder):
    """Keep the P1 curves in the order of the illustrations above them."""
    if cartpole is None:
        raise ValueError("The manuscript rows require CartPole")
    folder.mkdir(parents=True, exist_ok=True)
    doc = {**doc, "cartpole": cartpole}
    with plt.rc_context(STYLE):
        for keys, stem in [(HOMING, "homing_gaps"), (SIMULATORS, "simulator_gaps")]:
            homing = keys == HOMING
            fig, axes = plt.subplots(
                1, len(keys), figsize=(6.75, 1.51 if homing else 1.28)
            )
            try:
                fig.subplots_adjust(
                    left=0.088,
                    right=0.979,
                    top=0.79 if homing else 0.93,
                    bottom=0.29 if homing else 0.34,
                    wspace=0.34 if homing else 0.57,
                )
                for i, key in enumerate(keys):
                    plot_gap(axes[i], key, doc[key])
                    if homing:
                        panel(
                            fig,
                            axes[i].get_position().x0 - 0.029,
                            0.89,
                            "de"[i],
                            ("Hexner", "Drone landing")[i],
                        )
                        axes[i].set_ylabel(("P1 gap", "P1 gap bound")[i])
                if not homing:
                    axes[0].set_ylabel("P1 gap bound")
                fig.text(0.53, 0.028, "Training iteration", ha="center", size=8)
                fig.savefig(folder / (stem + ".pdf"), metadata={"CreationDate": None})
            finally:
                plt.close(fig)


def draw(doc, path, *, cartpole=None):
    entries = [
        ("hexner", "Hexner"),
        ("landing", "Nominal landing"),
        ("navigation", "Navigation"),
        ("flight-bullet", "Coupled flight"),
        ("manipulation", "TwoArmLift"),
    ]
    if cartpole is not None:
        entries.insert(3, ("cartpole", "CartPole"))
        doc = {**doc, "cartpole": cartpole}
    with plt.rc_context(STYLE):
        if cartpole is not None:
            fig, axes = plt.subplots(2, 3, figsize=(6.85, 3.15))
            axes = axes.flat
            fig.subplots_adjust(
                left=0.083, right=0.978, bottom=0.16, top=0.90, wspace=0.40, hspace=0.75
            )
        else:
            fig, axes = plt.subplots(1, 5, figsize=(7.05, 1.98))
            fig.subplots_adjust(
                left=0.076, right=0.982, bottom=0.27, top=0.79, wspace=0.63
            )
        for i, (ax, (key, title)) in enumerate(zip(axes, entries, strict=True)):
            plot_gap(ax, key, doc[key])
            position = ax.get_position()
            height = position.y1 + 0.037 if cartpole is not None else 0.936
            panel(fig, position.x0 - 0.024, height, "abcdef"[i], title)
        axes[0].set_ylabel("P1 gap", labelpad=1.5)
        if cartpole is not None:
            axes[3].set_ylabel("P1 gap bound", labelpad=1.5)
        fig.text(
            0.53,
            0.025 if cartpole is not None else 0.044,
            "Training iteration",
            ha="center",
            color=INK,
            size=8,
        )
        fig.savefig(
            path, dpi=280, facecolor="white", bbox_inches="tight", pad_inches=0.035
        )
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--cartpole",
        type=Path,
        nargs=2,
        metavar=("SCORES", "REFERENCE"),
        help="Include the 50-move direct CartPole fits",
    )
    parser.add_argument(
        "--main-rows",
        action="store_true",
        help="Write separate homing and simulator rows to the output directory",
    )
    args = parser.parse_args()
    cartpole = None
    if args.cartpole:
        scores, ref = args.cartpole
        cartpole = cartpole_series(
            json.loads(scores.read_text())["cartpole"], json.loads(ref.read_text())
        )
    doc = json.loads(args.input.read_text())
    if args.main_rows:
        main_rows(doc, cartpole, args.output)
    else:
        draw(doc, args.output, cartpole=cartpole)
