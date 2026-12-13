"""Re-typeset the four simulator panels using the existing manuscript assets."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from paper_style import BLUE, GREY, RED, STYLE, panel

ASSETS = Path(__file__).parent / "figure_assets"
# The eight-step held-out example from the original artwork, in page points.
P1 = [
    (55.981574, 59.715917),
    (55.981574, 59.715917),
    (53.716814, 61.812557),
    (49.753484, 65.481677),
    (44.516226, 70.330157),
    (38.323523, 76.063157),
    (32.878677, 82.459547),
    (28.806883, 89.353479),
    (26.09587, 95.266678),
]
P2 = [
    (76.474801, 106.685174),
    (76.474801, 106.685174),
    (75.714495, 106.621905),
    (73.079938, 106.515613),
    (69.199691, 106.382595),
    (64.577755, 106.235656),
    (59.60668, 106.084572),
    (54.58307, 105.936545),
    (49.722577, 105.796642),
]
PANELS = [
    (
        "Navigation",
        "MPE2 · Simple Adversary",
        "Target landmark",
        "Reach the hidden goal",
        "Reach the same goal",
    ),
    (
        "Stabilization",
        "safe-control-gym · CartPole",
        r"Force penalty ($R$ or $4R$)",
        "Keep the pole upright",
        "Disturb the cart",
    ),
    (
        "Flight",
        "PyBullet · CtrlAviary",
        "Courier’s destination",
        "Reach goal, stay apart",
        "Stay close to P1",
    ),
    (
        "Manipulation",
        "robosuite · TwoArmLift",
        "Target pot pose",
        "Reach the target pose",
        "Increase pose error",
    ),
]


def plot(output):
    width, height = 486, 140.4
    fig = plt.figure(figsize=(width / 72, height / 72))
    axes = []
    for i, (title, sim, private, first, second) in enumerate(PANELS):
        left = 1.944 + i * 122.958
        ax = fig.add_axes(
            [left / width, 49.842 / height, 113.238 / width, 67.392 / height]
        )
        ax.set(
            xlim=(0, 113.238),
            ylim=(0, 67.392),
            xticks=[],
            yticks=[],
            facecolor="#f5f5f5",
        )
        ax.spines[:].set(visible=True, color="#bdbdbd", linewidth=0.4)
        axes.append(ax)
        panel(fig, left / width, 0.939, "abcd"[i], title)
        fig.text(left / width, 0.866, sim, size=7, color=GREY)
        fig.text(left / width, 0.257, private, size=7.8, weight="bold")
        for j, (objective, color) in enumerate(((first, BLUE), (second, RED))):
            y = 0.149 - j * 0.103
            fig.text(left / width, y, f"P{j + 1}", size=7.4, color=color, weight="bold")
            fig.text((left + 14) / width, y, objective, size=7.4)

    nav, cart, flight, lift = axes
    for ax, name, extent in [
        (cart, "cartpole", (0, 113.25, 0, 67.5)),
        (flight, "flight", (27.14, 89.24, 9.158, 27.008)),
        (lift, "manipulation", (0, 113.25, 0, 67.5)),
    ]:
        ax.imshow(
            plt.imread(ASSETS / f"{name}.png"),
            extent=extent,
            aspect="auto",
            interpolation="none",
        )
    for ax, x1, x2 in [(nav, 21.552, 89.495), (flight, 94.18, 18.9)]:
        ax.plot(x1, 55.26, "s", ms=8, mfc="#ffcd54", mec="#785300", mew=0.8)
        ax.plot(x2, 55.26, "s", ms=8, mfc="white", mec=GREY, mew=0.8)
    for path, color, line, marker in [(P1, BLUE, "-", "o"), (P2, RED, "--", "D")]:
        xy = np.array(path) - [1.944, 49.842]
        nav.plot(*xy.T, ls=line, color=color, lw=1.2)
        nav.plot(*xy[0], "o", color=color, mfc="white", ms=3.5, mew=0.9)
        nav.plot(*xy[-1], marker, color=color, ms=4.5)
    for ax, start, end, color in [
        (cart, (8, 21), (41, 21), BLUE),
        (cart, (105, 21), (73, 21), RED),
        (flight, (45, 26), (89, 51), BLUE),
        (flight, (70, 18), (49, 18), RED),
    ]:
        ax.annotate(
            "",
            end,
            start,
            arrowprops={
                "arrowstyle": "-|>", "lw": 1.25, "color": color, "shrinkA": 0, "shrinkB": 0
            },
        )
    for ax, pos1, pos2 in [
        (nav, (14, 40), (48, 45)),
        (cart, (22, 31), (92, 31)),
        (flight, (38, 5.5), (78, 5.5)),
        (lift, (14, 55), (99, 55)),
    ]:
        for i, (pos, color) in enumerate(((pos1, BLUE), (pos2, RED))):
            ax.text(
                *pos,
                f"P{i + 1}",
                ha="center",
                va="center",
                size=7,
                color=color,
                weight="bold",
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.8},
            )
    lift.annotate(
        "Pot",
        (58, 13),
        (73, 5),
        fontsize=7,
        ha="center",
        arrowprops={"arrowstyle": "-", "lw": 0.6},
    )
    fig.savefig(output, dpi=480, metadata={"CreationDate": None})
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    with plt.rc_context(STYLE):
        plot(parser.parse_args().output)
