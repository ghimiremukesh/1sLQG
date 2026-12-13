"""Render the recorded CartPole states and simultaneous controls in the README."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyBboxPatch
from PIL import Image
from paper_style import BLUE, GREY, INK, RED, STYLE

ROOT = Path(__file__).resolve().parents[1]


@plt.rc_context(STYLE)
def main():
    row = json.loads((ROOT / "docs/results/cartpole-replay.json").read_text())
    trace = row["trace"]
    x, _, theta, _ = np.array(trace["state"]).T
    belief = np.array(trace["belief"])[:, row["type"]]
    forces = [6 * np.ravel(trace["p1"]), 1.5 * np.ravel(trace["p2"])]
    time = np.arange(len(x)) * row["dt"]
    assert len(time) == len(belief) == len(forces[0]) + 1 == len(forces[1]) + 1
    fig = plt.figure(figsize=(8, 3.7), dpi=125, facecolor="white")
    fig.text(.04, .90, "CartPole", size=15, weight="bold")
    fig.text(.195, .90, f"Private cost: type {row['type'] + 1}", size=11, color=GREY)
    clock = fig.text(.96, .90, "", ha="right", size=11)
    ax = fig.add_axes([.04, .17, .41, .65], aspect="equal", facecolor="#f5f5f5")
    ax.set(xlim=(-.65, .25), ylim=(-.15, .65), yticks=[], xticks=[-.6, -.4, -.2, 0, .2],
           xlabel="Cart position (m)")
    ax.spines["left"].set_visible(False)
    ax.axhline(-.085, color=GREY, lw=1)
    ax.axvline(0, color="#bbbbbb", ls=":", lw=1)
    cart = FancyBboxPatch((0, 0), .17, .07, boxstyle="round,pad=0.004,rounding_size=0.012",
                          color=BLUE)
    ax.add_patch(cart)
    wheels = [Circle((0, 0), .019, color=INK) for _ in range(2)]
    for wheel in wheels:
        ax.add_patch(wheel)
    pole, = ax.plot([], [], lw=4, color=INK, solid_capstyle="round")
    pivot, = ax.plot([], [], "o", color="white", ms=4)
    angle = ax.text(.04, .91, "", transform=ax.transAxes, size=10)
    upper = fig.add_axes([.55, .57, .41, .20])
    lower = fig.add_axes([.55, .17, .41, .24])
    for plot in (upper, lower):
        plot.set(xlim=(0, time[-1]), xticks=np.arange(0, 2.1, .5))
        plot.grid(axis="y", lw=.5, color="#dddddd")
    upper.set(ylim=(0, 1), yticks=[0, .5, 1], yticklabels=["0%", "50%", "100%"])
    upper.tick_params(labelbottom=False)
    lower.set(ylim=(-2.6, 2.6), yticks=[-2, 0, 2], xlabel="Time (s)")
    fig.text(.55, .80, "Public belief in type 2", weight="bold", size=10)
    value = fig.text(.96, .80, "", ha="right", size=10)
    fig.text(.55, .445, "Force (N)", weight="bold", size=10)
    curve, = upper.plot([], [], color=INK, lw=1.7, drawstyle="steps-post")
    dot, = upper.plot([], [], "o", color=INK, ms=4)
    lines = [lower.plot([], [], color=c, ls=s, lw=1.6, drawstyle="steps-post", label=name)[0]
             for c, s, name in [(BLUE, "-", "P1"), (RED, "--", "P2")]]
    lower.legend(loc="lower right", bbox_to_anchor=(1, 1.02), ncol=2, borderaxespad=0)
    frames = []
    for i, t in enumerate(time):
        clock.set_text(f"{t:.2f} s    /    {time[-1]:.2f} s")
        cart.set_bounds(x[i] - .085, -.05, .17, .07)
        for wheel, offset in zip(wheels, [-.055, .055]):
            wheel.center = (x[i] + offset, -.065)
        pole.set_data([x[i], x[i] + .5 * np.sin(theta[i])], [0, .5 * np.cos(theta[i])])
        pivot.set_data([x[i]], [0])
        angle.set_text(f"Pole angle   {np.degrees(theta[i]):.2f}°")
        curve.set_data(time[:i+1], belief[:i+1])
        dot.set_data([t], [belief[i]])
        value.set_text(f"{belief[i]:.1%}")
        for line, force in zip(lines, forces):
            if i:
                line.set_data(time[:i+1], np.r_[force[:i], force[i-1]])
        fig.canvas.draw()
        frames.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()))
    plt.close(fig)
    frames[0].save(ROOT / "docs/assets/cartpole.gif", save_all=True, append_images=frames[1:],
                   duration=[700] + [120] * (len(time) - 2) + [1600], loop=0)


if __name__ == "__main__":
    main()
