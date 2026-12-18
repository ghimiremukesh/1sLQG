"""Plot Hexner trajectories or reproduce the homing and landing figure."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.legend_handler import HandlerPatch
from matplotlib.lines import Line2D
from matplotlib.patches import Ellipse

if __package__:
    from .hexner_reference import simultaneous_path
    from .paper_style import BLUE, INK, RED, STYLE, panel
else:
    from hexner_reference import simultaneous_path
    from paper_style import BLUE, INK, RED, STYLE, panel

COLORS = (BLUE, RED)
STYLES = {
    "complete_": {"linestyle": (0, (1, 2)), "linewidth": 1.15},
    "": {"linestyle": "-", "linewidth": 1.05},
    "analytical": {
        "linestyle": "none",
        "marker": "o",
        "markersize": 3.2,
        "markerfacecolor": "none",
        "markeredgewidth": 0.65,
    },
}


def uncertainty_reduced(logits):
    """Average posterior variance reduction at every depth for a uniform binary prior."""
    if logits.shape != (1023, 2, 2) or not np.isfinite(logits).all():
        raise ValueError("Expected the ten-stage binary tree")
    a = np.exp(logits - logits.max(-1, keepdims=True))
    a /= a.sum(-1, keepdims=True)
    joint = np.array([[0.5, 0.5]])
    info = [0.0]
    for k in range(10):
        weights = a[2**k - 1 : 2 ** (k + 1) - 1]
        joint = (joint[:, :, None] * weights).transpose(0, 2, 1).reshape(-1, 2)
        mass = joint.sum(-1)
        live = mass > 0
        info.append(1 - 4 * (joint[live].prod(-1) / mass[live]).sum())
    return np.array(info)


DOWN, RIGHT = "#714a99", "#006d68"
SAMPLES_PER_MOVE = 10


def trajectory(position, velocity, dt, acceleration=None):
    """Interpolate a held acceleration exactly between successive moves."""
    if acceleration is None:
        acceleration = np.diff(velocity, axis=0) / dt
    t = dt * np.arange(SAMPLES_PER_MOVE)[None, :, None] / SAMPLES_PER_MOVE
    xy = position[:-1, None] + velocity[:-1, None] * t + 0.5 * acceleration[:, None] * t**2
    return np.vstack((xy.reshape(-1, 2), position[-1]))


def homing_paths(ax, data, theta):
    t = data["time"]
    dt = t[1] - t[0]
    prefix = f"type{theta}_"
    # Older archives contain the notebook reference on a different grid.
    if prefix + "analytical_x_traj" in data:
        analytical = {f: data[prefix + "analytical_" + f] for f in ("x_traj", "u_traj", "v_traj")}
    else:
        analytical = simultaneous_path(
            t, data[prefix + "x_traj"][0], theta, [[0.05, 0.025], [0.05, 0.1]]
        )
    for label, style in STYLES.items():
        paths = (
            analytical
            if label == "analytical"
            else {f: data[prefix + label + f] for f in ("x_traj", "u_traj", "v_traj")}
        )
        for player, color in enumerate(COLORS, 1):
            start = (player - 1) * 4
            states = paths["x_traj"][:, start : start + 4]
            acc = paths["u_traj" if player == 1 else "v_traj"]
            xy = trajectory(states[:, :2], states[:, 2:], dt, acc)
            ax.plot(*xy.T, color=color, markevery=SAMPLES_PER_MOVE, **style)


def homing(ax, data):
    for theta in data["theta"]:
        homing_paths(ax, data, theta)
        ax.plot(0, theta, "*", color=INK, ms=6.4)
    for x, lab, col in [(-0.95, "P1", COLORS[0]), (0.95, "P2", COLORS[1])]:
        ax.text(x, 0.33, lab, ha="center", color=col, va="center", fontsize=6.9, weight="bold")
    ax.set(
        xlim=(-1.23, 1.23),
        ylim=(-1.2, 1.2),
        xticks=[-1, 0, 1],
        yticks=[-1, 0, 1],
        xlabel="Horizontal position",
        ylabel="Vertical position",
        aspect="equal",
    )


def sites(ax, paths):
    from experiments.drone_landing import DroneLanding

    game = DroneLanding()
    d = np.diagonal(game.Q.numpy(), axis1=1, axis2=2)[:, :2] / 2
    loc = -game.q.numpy()[:, :2] / (2 * d)
    np.testing.assert_array_equal(d, [[1, 20], [20, 1]])
    np.testing.assert_array_equal(loc, [[-1, -1], [1, 1]])
    for ctr, w in zip(loc, d, strict=True):
        diam = 1.28 / np.sqrt(w)
        ax.add_patch(Ellipse(ctr, *diam, ec="#945509", fc="#feebc4", lw=0.7, zorder=0))
        ax.plot(*ctr, "*", color=INK, ms=5, zorder=4)
    # The downward opening at B has probability below 0.00014. The
    # conditional statistics in panel c include all four pairs.
    for i, j in [(0, 0), (1, 1), (0, 1)]:
        st = paths[i, j]
        xy = trajectory(st[:, :2], st[:, 3:5], game.cfg.tau)
        if i == 0 and j == 1:
            # These paths agree to plotting precision through move seven.
            np.testing.assert_allclose(paths[0, 1, :8, :2], paths[1, 1, :8, :2], atol=0.001, rtol=0)
            ax.plot(*xy[7 * SAMPLES_PER_MOVE :].T, color=COLORS[0], lw=1.15, ls=(0, (2, 1.1)))
        else:
            ax.plot(*xy.T, color=COLORS[0], lw=1.15, solid_capstyle="round")
        ax.plot(*xy[-1], marker="o", ms=2.6, color=COLORS[0])
    ax.plot(-1, 0, "o", color=COLORS[0], ms=3)
    ax.text(0.70, 1.14, r"B   $20\times$ on $x$", size=7, ha="right", va="center", color="#663800")
    ax.text(-0.27, -1.16, r"A   $20\times$ on $y$", size=7, ha="left", va="center", color="#663800")
    ax.text(-1.04, 0.4, "P1", color=COLORS[0], ha="center", va="center", fontsize=6.9, weight="bold")
    ax.text(0.57, -0.49, "if A", size=7.0, ha="right", va="center", color=COLORS[0])
    ax.text(1.23, 0.42, "if B", size=7.0, ha="left", va="center", color=COLORS[0])
    ax.annotate(
        "",
        xy=(0.07, 0.146),
        xytext=(-0.32, 0.093),
        arrowprops={
            "arrowstyle": "-|>",
            "color": RIGHT,
            "lw": 1.1,
            "shrinkA": 0,
            "shrinkB": 0,
            "mutation_scale": 8,
        },
    )
    ax.annotate(
        "",
        xy=(-1, -0.58),
        xytext=(-1, -0.16),
        arrowprops={
            "arrowstyle": "-|>",
            "color": DOWN,
            "lw": 1.1,
            "shrinkA": 0,
            "shrinkB": 0,
            "mutation_scale": 8,
        },
    )
    ax.set(
        xlim=(-1.82, 2.04),
        ylim=(-1.57, 1.8),
        xticks=[-1, 0, 1],
        yticks=[-1, 0, 1],
        xlabel="x position",
        ylabel="y position",
        aspect="equal",
    )


def information(ax, hexner, openings):
    down, rightward = openings
    ax.step(range(11), down, where="post", color=DOWN, lw=1.55)
    ax.step(range(11), rightward, where="post", color=RIGHT, lw=1.22)
    ax.step(range(11), hexner, where="post", lw=1.1, color=INK, ls=(0, (3, 2.2)))
    for x, y, col in ((1, down[1], DOWN), (1, rightward[1], RIGHT), (8, rightward[8], RIGHT)):
        ax.plot(x, y, "o", ms=3.6, markeredgecolor="white", mew=0.45, color=col)
    ax.text(1.35, 0.81, "Down first", color=DOWN, size=6.9)
    ax.text(1.35, 0.42, "Right first", color=RIGHT, size=6.9)
    ax.text(1.35, 0.11, "Hexner", color=INK, size=7.0)
    ax.set(
        xlim=(-0.18, 10.1),
        ylim=(-0.04, 1.08),
        xticks=[0, 1, 6, 8, 10],
        yticks=[0, 0.5, 1],
        yticklabels=["0%", "50%", "100%"],
        xlabel="Completed moves",
    )


def cost_comparison(ax, curve, learned):
    """The diamond shares the cost scale but has no fixed disclosure time."""
    (fixed_mark,) = ax.plot(
        range(11), curve, color=INK, marker="o", lw=1.05, ms=2.95, mfc="white", mew=0.7
    )
    ax.set(
        xlim=(-0.42, 10.43),
        ylim=(0.10, 0.70),
        xticks=(0, 2, 4, 6, 8, 10),
        yticks=(0.2, 0.4, 0.6),
        xlabel="Moves before disclosure",
    )
    solo = ax.figure.add_axes([0.94, 0.345, 0.055, 0.495], sharey=ax)
    solo.set_xlim(-1, 1)
    solo.axis("off")
    (learned_mark,) = solo.plot(0, learned, marker="D", ls="none", color=RIGHT, ms=4.1, clip_on=False)
    solo.text(0, 0.32, "Learned", ha="center", va="bottom", color=RIGHT, fontsize=7.0)
    solo.text(0, 0.215, f"{learned:.3f}", ha="center", va="bottom", color=RIGHT, fontsize=7.0)
    ax.annotate(
        f"{curve[0]:.3f}",
        xy=(0, curve[0]),
        xytext=(0.1, 0.415),
        ha="left",
        va="center",
        fontsize=7,
        color=INK,
        arrowprops={
            "arrowstyle": "-",
            "color": "#777777",
            "lw": 0.6,
            "shrinkA": 1,
            "shrinkB": 2.7,
            "relpos": (0.14, 0),
        },
    )
    return fixed_mark, learned_mark


def paper_figure(data, root):
    """Aggregate Figure 1 within each seed before taking the five-run mean."""
    from experiments.disclosure_schedule import landing
    from experiments.landing_openings import landing_openings
    from experiments.landing_study import endpoint

    hexner, landing_runs, learned = [], [], []
    for i in range(5):
        with np.load(root / f"hexner/p1-{i}.npz") as h:
            if h["update"][-1] != 2000:
                raise ValueError("Incorrect homing horizon")
            hexner.append(uncertainty_reduced(h["logits"][-1]))
        z, score = endpoint(root / "landing-match", i)
        run = landing_openings(z)
        masses = run.probability.mean(axis=0)
        np.testing.assert_allclose(
            masses @ run.reduction, uncertainty_reduced(z.numpy()), atol=1e-12, rtol=0
        )
        if run.probability[1, 0] >= 0.00014:
            raise ValueError("Revisit the omitted downward path at site B")
        landing_runs.append(run)
        learned.append(score["ordered"])
    paths = np.mean([r.paths for r in landing_runs], axis=0)
    reductions = np.mean([r.reduction for r in landing_runs], axis=0)
    report = landing(root)
    curve = report["primal_by_shared"]
    np.testing.assert_allclose(curve[0], report["primal_timing_only"], rtol=0, atol=1e-12)
    fig = plt.figure(figsize=(7.05, 1.77))
    starts = [0.006, 0.246, 0.494, 0.736]
    axes = [
        fig.add_axes([x, 0.345, w, 0.495])
        for x, w in [(0.067, 0.157), (0.305, 0.164), (0.547, 0.151), (0.794, 0.138)]
    ]
    panel(fig, starts[0], 0.93, "a", "Hexner’s game")
    panel(fig, starts[1], 0.93, "b", "Drone landing (P1)")
    panel(fig, starts[2], 0.93, "c", "Uncertainty reduced")
    panel(fig, starts[3], 0.93, "d", "Primal cost in landing")
    homing(axes[0], data)
    sites(axes[1], paths)
    information(axes[2], np.mean(hexner, axis=0), reductions)
    marks = cost_comparison(axes[3], curve, np.mean(learned))
    for ax in axes:
        ax.tick_params(pad=2, length=2.3, labelsize=7)
        ax.xaxis.labelpad = 2
        ax.yaxis.labelpad = 1.5
    handles = []
    for k, lab in [
        ("", "Learned (a)"),
        ("analytical", "Analytical (a)"),
        ("complete_", "Complete information (a)"),
    ]:
        handles.append(Line2D([], [], color=INK, label=lab, **STYLES[k]))
    handles.append(Ellipse((0, 0), 1, 1, fc="#feebc4", ec="#945509", lw=0.7, label="Cost contours (b)"))

    def oval(legend, orig_handle, xdescent, ydescent, width, height, fontsize):
        return Ellipse((width * 0.50 - xdescent, height * 0.45 - ydescent), width, height * 0.77)

    fig.legend(
        handles=handles,
        handler_map={Ellipse: HandlerPatch(patch_func=oval)},
        loc="lower left",
        bbox_to_anchor=(0.002, -0.014),
        ncol=len(handles),
        frameon=False,
        fontsize=7,
        handlelength=1.5,
        columnspacing=1.14,
        handletextpad=0.4,
        numpoints=2,
    )
    fig.legend(
        marks,
        ["Fixed disclosure time (d)", "Learned signaling (d)"],
        loc="lower right",
        bbox_to_anchor=(0.999, -0.014),
        ncol=2,
        frameon=False,
        fontsize=7,
        handlelength=1.72,
        columnspacing=1.14,
        handletextpad=0.45,
        numpoints=1,
        labelcolor="linecolor",
    )
    return fig


def save(fig, output, dpi):
    metadata = {"Creator": "Matplotlib"}
    if Path(output).suffix.lower() == ".pdf":
        metadata.update(CreationDate=None, ModDate=None)
    try:
        fig.savefig(output, dpi=dpi, metadata=metadata)
    finally:
        plt.close(fig)


def plot(archive, output, *, gap=None, paper_data=None):
    style = {**plt.rcParamsDefault, **STYLE}
    with np.load(archive) as data, plt.rc_context(style):
        if paper_data is not None:
            fig = paper_figure(data, Path(paper_data))
            save(fig, output, 240)
            return
        with_gap = gap is not None
        ratios = [1.15, 1.15, 1, 1.1] if with_gap else [1.15, 1.15, 1]
        fig, axes = plt.subplots(
            1,
            len(ratios),
            figsize=(7.05, 1.77 if with_gap else 2.02),
            gridspec_kw={"width_ratios": ratios},
        )
        fig.subplots_adjust(
            left=0.073,
            right=0.977 if with_gap else 0.98,
            top=0.85,
            bottom=0.36 if with_gap else 0.34,
            wspace=0.67 if with_gap else 0.50,
        )
        starts = [0.005, 0.265, 0.519, 0.754] if with_gap else [0.005, 0.345, 0.682]
        t = data["time"]
        for ax, theta in zip(axes[:2], data["theta"], strict=True):
            prefix = f"type{theta}_"
            homing_paths(ax, data, theta)
            ax.plot(0, theta, "*", color=INK, markersize=7)
            for x, name, ink in [(-0.93, "P1", BLUE), (0.93, "P2", RED)]:
                ax.text(
                    x, 0.26 * theta, name, fontsize=7, color=ink, weight="bold", ha="center", va="center"
                )
            ax.set(xlim=(-1.08, 1.08), xticks=[-1, 0, 1], xlabel="Horizontal position")
            panel(
                fig,
                starts[0] if ax is axes[0] else starts[1],
                0.93,
                "a" if ax is axes[0] else "b",
                f"Target (0, {theta:+.0f})".replace("-", "−"),
            )
            ax.set(ylim=(-1.12, 0.12) if theta < 0 else (-0.12, 1.12), yticks=[0, theta / 2, theta])
            ax.set_aspect("equal")
            belief = data[prefix + "belief_traj"][:, 1]
            axes[2].step(t, belief, where="post", color=INK, **STYLES[""])
            upper = belief[-1] > 0.5
            axes[2].annotate(
                rf"$(0,{theta:+.0f})$",
                xy=(t[-1], belief[-1]),
                xytext=(-1, -4 if upper else 4),
                textcoords="offset points",
                ha="right",
                va="top" if upper else "bottom",
                fontsize=7,
                color=INK,
            )
        axes[0].set_ylabel("Vertical position")
        axes[2].set(
            xlim=(-0.02, 1.02),
            ylim=(-0.07, 1.07),
            xticks=[0, 0.6, 1],
            yticks=[0, 0.5, 1],
            xlabel="Time (s)",
            ylabel=r"$P(\theta=+1)$",
        )
        panel(fig, starts[2], 0.93, "c", "P2’s belief")
        if gap is not None:
            from tools.plot_p1_gaps import plot_gap

            plot_gap(axes[3], "hexner", gap)
            axes[3].set_xlabel("Training iteration")
            panel(fig, starts[3], 0.93, "d", "P1 exploitability")
        for ax in axes:
            ax.spines[["right", "top"]].set_visible(False)
            ax.tick_params(length=2.5, labelsize=7)
            ax.xaxis.labelpad = 2
            ax.yaxis.labelpad = 2
        handles = [Line2D([], [], color=c, lw=1.8, label=f"P{j}") for j, c in enumerate(COLORS, 1)]
        for key, label in [
            ("", "Learned"),
            ("analytical", "Analytical solution"),
            ("complete_", "Complete information"),
        ]:
            handles.append(Line2D([], [], color=INK, label=label, **STYLES[key]))
        fig.legend(
            handles=handles,
            loc="lower center",
            bbox_to_anchor=(0.5, 0.01),
            ncol=len(handles),
            frameon=False,
            fontsize=7,
            handlelength=1.6,
            columnspacing=1.15,
            handletextpad=0.4,
            numpoints=2,
        )
        save(fig, output, 230)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument(
        "--paper-data", type=Path, help="Simultaneous results for the disclosure comparison"
    )
    modes.add_argument("--traces", type=Path, help="Include the five-run P1 gap as panel d")
    args = parser.parse_args()
    gap = json.loads(args.traces.read_text())["hexner"] if args.traces else None
    plot(args.archive, args.output, gap=gap, paper_data=args.paper_data)
