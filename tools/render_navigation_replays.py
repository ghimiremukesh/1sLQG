"""Render the published MPE2 trajectories and public beliefs from their saved traces."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
from PIL import Image
from paper_style import BLUE, GREY, INK, RED, STYLE

ROOT = Path(__file__).resolve().parents[1]
MUTED, GRID = GREY, "#bdbdbd"
P1, P2, GOAL = BLUE, RED, "#785300"


def percent(p):
    if 0 < p < 0.001:
        return "<0.1%"
    if p > 0.999:
        return ">99.9%"
    return f"{100 * p:.1f}%"


@plt.rc_context(STYLE)
def render(episode, targets, dt, destination):
    trace = episode["trace"]
    state, belief = np.asarray(trace["state"]), np.asarray(trace["belief"])
    goal = episode["type"]
    steps = len(trace["p1"])
    assert len(state) == len(belief) == steps + 1
    fig = plt.figure(figsize=(5.0, 3.4), dpi=130, facecolor="white")
    arena = fig.add_axes([0.035, 0.115, 0.595, 0.705], aspect="equal")
    arena.set(xlim=(-1.17, 1.17), ylim=(-1.13, 1.13), xticks=[], yticks=[], facecolor="#f5f5f5")
    for spine in arena.spines.values():
        spine.set(color=GRID, linewidth=0.8)
    fig.text(0.045, 0.91, f"True goal, {('left', 'right')[goal]}", weight="bold", size=15, color=INK)
    prior_left = episode["prior"][0]
    fig.text(0.047, 0.853, f"Initial probability of left goal  {prior_left:.0%}", size=10, color=MUTED)
    for i, (x, y) in enumerate(targets):
        arena.plot(x, y, marker="s", ms=17, mec=GOAL if i == goal else GREY, mew=1.5,
                   mfc="#ffcd54" if i == goal else "white", zorder=1)
        arena.text(x, y+0.21, ("L", "R")[i], ha="center", weight="bold", color=INK, size=9)
    panel = fig.add_axes([0.66, 0.15, 0.30, 0.63], frameon=False, xticks=[], yticks=[])
    panel.set(xlim=(0,1), ylim=(0,1))
    panel.text(0, 0.94, "P2’s belief", fontsize=12, weight="bold", color=INK)
    bars, values = [], []
    for i, label in enumerate(("Left", "Right")):
        y = 0.74 - 0.24*i
        panel.text(0, y, label, size=10, color=MUTED)
        values.append(panel.text(1, y, "", ha="right", size=10, color=INK, weight="bold"))
        panel.add_patch(Rectangle((0, y-0.095), 1, 0.043, color="#dedede", lw=0))
        bar = Rectangle((0, y-0.095), 0, 0.043, color=INK, lw=0)
        panel.add_patch(bar)
        bars.append(bar)
    paths, dots = [], []
    for k, (label, color, marker, size) in enumerate((("P1  Informed", P1, "o", 6), ("P2  Uninformed", P2, "D", 9))):
        style = "-" if k == 0 else (0, (2, 1.6))
        face = color if k == 0 else "none"
        y = 0.222 - k*0.15
        panel.plot([0.025, 0.15], [y, y], lw=1.5, ls=style, color=color)
        panel.plot(0.09, y, marker=marker, ms=size, mec=color, mfc=face, mew=1.5)
        panel.text(0.23, y, label, va="center", color=INK, size=10)
        paths.append(arena.plot([], [], color=color, lw=1.6, ls=style, zorder=3-k)[0])
        dots.append(arena.plot([], [], marker=marker, ms=size, mec=color, mew=1.5, mfc=face, zorder=5-k)[0])
    step_text = fig.text(0.045, 0.047, "", size=10, color=MUTED)
    fig.text(0.96, 0.047, f"Scenario {episode['scenario']}", ha="right", size=9, color=MUTED)
    frames = []
    for t in range(steps + 1):
        for k, start in enumerate((0, 4)):
            xy = state[:t+1, start:start+2]
            paths[k].set_data(xy[:, 0], xy[:, 1])
            dots[k].set_data(xy[-1:, 0], xy[-1:, 1])
            bars[k].set_width(belief[t, k])
            values[k].set_text(percent(belief[t, k]))
        step_text.set_text(f"Step {t:02d} / {steps}")
        fig.canvas.draw()
        frames.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()))
    plt.close(fig)
    durations = [round(1000 * dt)] * len(frames)
    durations[0], durations[1], durations[-1] = 1100, 800, 1000
    frames[0].save(destination, save_all=True, append_images=frames[1:], duration=durations, loop=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "docs/results/navigation-replays.json")
    parser.add_argument("--output", type=Path, default=ROOT / "docs/assets/navigation")
    args = parser.parse_args()
    bundle = json.loads(args.input.read_text())
    args.output.mkdir(parents=True, exist_ok=True)
    for row in bundle["episodes"]:
        render(row, bundle["targets"], bundle["dt"], args.output / f"{row['scenario']}.gif")


if __name__ == "__main__":
    main()
