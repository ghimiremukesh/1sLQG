from __future__ import annotations

from typing import Optional, Sequence, Tuple

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, Rectangle

from ..games.hexner_mod_game import HexnerModGame
from ..tree.rollout import RolloutResult


def _to_numpy(x) -> np.ndarray:
    import torch

    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def _targets(game: HexnerModGame) -> np.ndarray:
    return _to_numpy(game.type_targets())[:, :2]  # (I, 2)


def _rollout_total_cost(game: HexnerModGame, rollout: RolloutResult, type_index: int) -> float:
    """
    Compute total realized cost for a rollout under a specific true type.
    """
    import torch

    if not (0 <= type_index < game.I):
        raise ValueError(f"type_index must be in [0, {game.I}), got {type_index}")

    u = rollout.u_traj
    v = rollout.v_traj
    R_i = game.R[type_index]
    S_i = game.S[type_index]

    tau = float(game.cfg.tau)
    run_u = 0.5 * tau * torch.einsum("kd,dd,kd->k", u, R_i, u)
    run_v = 0.5 * tau * torch.einsum("kd,dd,kd->k", v, S_i, v)
    running_cost = (run_u - run_v).sum()

    terminal_cost = game.terminal_cost_type(type_index, rollout.x_traj[-1])
    total = running_cost + terminal_cost
    return float(total.detach().cpu().item())


def _latex_style_rc(base_fontsize: float = 19.0) -> dict:
    """
    Matplotlib rcParams for paper-style, LaTeX-like typography.
    Uses STIX mathtext to avoid requiring a TeX install.
    """
    fs = float(base_fontsize)
    return {
        "font.family": "serif",
        "font.serif": ["STIX Two Text", "Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "axes.unicode_minus": False,
        "font.size": fs,
        "axes.labelsize": fs,
        "axes.titlesize": fs + 1.0,
        "xtick.labelsize": max(fs - 1.0, 8.0),
        "ytick.labelsize": max(fs - 1.0, 8.0),
        "legend.fontsize": max(fs - 2.0, 8.0),
    }


def _apply_axis_typography(
    ax: plt.Axes,
    label_fontsize: float,
    tick_fontsize: float,
    use_math_labels: bool,
) -> None:
    ax.set_xlabel(r"$x$" if use_math_labels else "x", fontsize=label_fontsize)
    ax.set_ylabel(r"$y$" if use_math_labels else "y", fontsize=label_fontsize)
    ax.tick_params(axis="both", which="major", labelsize=tick_fontsize)
    for tick_lbl in list(ax.get_xticklabels()) + list(ax.get_yticklabels()):
        tick_lbl.set_fontfamily("serif")


def plot_hexner_mod_context(
    ax: plt.Axes,
    game: HexnerModGame,
    map_xlim: tuple[float, float] = (-1.7, 1.9),
    map_ylim: tuple[float, float] = (-1.5, 1.5),
    show_map_boundary: bool = True,
    show_corridors: bool = True,
    show_targets: bool = True,
    start_points: Optional[Sequence[tuple[float, float, str, str, str]]] = None,
    legend: bool = False,
    label_fontsize: float = 12.0,
    tick_fontsize: float = 11.0,
    legend_fontsize: float = 8.0,
    use_math_labels: bool = False,
) -> plt.Axes:
    """
    Draw the shared HexnerMod environment schematic used across plots.

    Parameters
    ----------
    start_points:
        Optional list of (x, y, marker, color, label).
    """
    targets = _targets(game)
    colors = ["tab:red", "tab:blue"]

    if show_map_boundary:
        ax.add_patch(
            Rectangle(
                (map_xlim[0] + 0.1, map_ylim[0] + 0.1),
                (map_xlim[1] - map_xlim[0] - 0.2),
                (map_ylim[1] - map_ylim[0] - 0.2),
                fill=False,
                linewidth=1.8,
                edgecolor="black",
                alpha=0.8,
            )
        )

    if show_corridors and game.I >= 2:
        t0, t1 = targets[0], targets[1]
        # Type-0: narrow in y (horizontal band).
        ax.add_patch(
            Rectangle(
                (t0[0] - 0.8, t0[1] - 0.12),
                1.6,
                0.24,
                color="tab:red",
                alpha=0.16,
                label="$\\theta=-1$ corridor",
            )
        )
        # Type-1: narrow in x (vertical band).
        ax.add_patch(
            Rectangle(
                (t1[0] - 0.12, t1[1] - 0.8),
                0.24,
                1.6,
                color="tab:blue",
                alpha=0.16,
                label="$\\theta=1$ corridor",
            )
        )

    if show_targets:
        for i in range(game.I):
            tx, ty = targets[i, 0], targets[i, 1]
            c = colors[i % len(colors)]
            ax.scatter(
                tx,
                ty,
                marker="*",
                s=280,
                color=c,
                edgecolors="black",
                zorder=6,
                label=f"$\\theta$={2*i-1} target",
            )

    if start_points is not None:
        for x, y, marker, color, label in start_points:
            ax.scatter(x, y, marker=marker, s=180, color=color, label=label, edgecolors="black", zorder=6)

    ax.set_xlim(*map_xlim)
    ax.set_ylim(*map_ylim)
    ax.set_aspect("equal")
    _apply_axis_typography(
        ax=ax,
        label_fontsize=label_fontsize,
        tick_fontsize=tick_fontsize,
        use_math_labels=use_math_labels,
    )
    ax.grid(True, alpha=0.25)
    if legend:
        ax.legend(
            fontsize=legend_fontsize,
            loc="lower right",
            bbox_to_anchor=(0.95, 0.05),
        )
    return ax


def plot_hexner_mod_trajectory(
    ax: plt.Axes,
    game: HexnerModGame,
    rollout: RolloutResult,
    label_prefix: str,
    line_style: str,
    line_width: float = 2.0,
    alpha: float = 1.0,
    show_context: bool = False,
    show_belief_markers: bool = False,
    belief_component: int = 0,
    belief_label: Optional[str] = None,
    belief_cmap: str = "turbo",
    belief_marker_size: float = 70.0,
    belief_marker_alpha: float = 0.95,
    belief_marker_edgecolor: str = "black",
    belief_marker_edgewidth: float = 0.8,
    belief_marker_perimeter_only: bool = True,
    show_colorbar: bool = False,
    add_start_markers: bool = False,
    legend: bool = False,
    title: Optional[str] = None,
) -> plt.Axes:
    """
    Plot one rollout with optional context and belief markers.
    """
    if show_context:
        plot_hexner_mod_context(ax=ax, game=game, legend=False)

    x = _to_numpy(rollout.x_traj)
    b = _to_numpy(rollout.belief_traj)
    dx1 = game.cfg.dx1
    pos1 = x[:, :2]
    pos2 = x[:, dx1 : dx1 + 2]

    l1 = f"{label_prefix} P1".strip()
    l2 = f"{label_prefix} P2".strip()
    ax.plot(
        pos1[:, 0],
        pos1[:, 1],
        linestyle=line_style,
        linewidth=line_width,
        color="tab:red",
        alpha=alpha,
        label=l1,
        zorder=4,
    )
    ax.plot(
        pos2[:, 0],
        pos2[:, 1],
        linestyle=line_style,
        linewidth=line_width,
        color="tab:blue",
        alpha=alpha,
        label=l2,
        zorder=4,
    )

    if add_start_markers:
        ax.scatter(pos1[0, 0], pos1[0, 1], marker="o", s=180, color="tab:red", edgecolors="black", zorder=6)
        ax.scatter(pos2[0, 0], pos2[0, 1], marker="o", s=180, color="tab:blue", edgecolors="black", zorder=6)

    if show_belief_markers and b.shape[1] >= 2:
        if not (0 <= belief_component < b.shape[1]):
            raise ValueError(
                f"belief_component={belief_component} out of range for belief dim {b.shape[1]}"
            )
        probs = b[:, belief_component]
        norm = plt.Normalize(vmin=0.0, vmax=1.0)
        cmap = plt.cm.get_cmap(belief_cmap)
        for k in range(len(pos1)):
            edge_col = cmap(norm(probs[k]))
            face_col = "none" if belief_marker_perimeter_only else edge_col
            ax.scatter(
                pos1[k, 0],
                pos1[k, 1],
                facecolors=face_col,
                edgecolors=edge_col if belief_marker_perimeter_only else belief_marker_edgecolor,
                s=belief_marker_size,
                alpha=belief_marker_alpha,
                linewidths=max(belief_marker_edgewidth, 1.4 if belief_marker_perimeter_only else belief_marker_edgewidth),
                # Keep belief marker visible at k=0 even when start markers are enabled.
                zorder=8,
            )
        if show_colorbar:
            sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
            sm.set_array([])
            cbar = plt.colorbar(sm, ax=ax)
            if belief_label is None:
                cbar.set_label(fr"$p(\theta_{belief_component})$")
            else:
                cbar.set_label(belief_label)

    if title is not None:
        ax.set_title(title)
    if legend:
        ax.legend(fontsize=8, loc="lower right")
    return ax


def plot_hexner_mod_warm_adapt_trajectory(
    ax: plt.Axes,
    game: HexnerModGame,
    warm_rollout: RolloutResult,
    adapted_rollout: RolloutResult,
    title: Optional[str] = None,
    type_index: Optional[int] = None,
    belief_component: int = 0,
    warm_cost: Optional[float] = None,
    adapted_cost: Optional[float] = None,
    cost_label: str = "cost",
    show_legend: bool = False,
    add_belief_markers: bool = True,
    show_cost_box: bool = True,
    cost_decimals: int = 4,
) -> plt.Axes:
    """
    Plot warm-start vs adapted rollouts with shared case-study context.
    """
    plot_hexner_mod_context(ax=ax, game=game, legend=False)
    plot_hexner_mod_trajectory(
        ax=ax,
        game=game,
        rollout=warm_rollout,
        label_prefix="Warm",
        line_style="--",
        line_width=1.8,
        alpha=0.95,
        show_context=False,
        show_belief_markers=False,
        add_start_markers=False,
        legend=False,
    )
    plot_hexner_mod_trajectory(
        ax=ax,
        game=game,
        rollout=adapted_rollout,
        label_prefix="Adapted",
        line_style="-",
        line_width=2.3,
        alpha=1.0,
        show_context=False,
        show_belief_markers=add_belief_markers,
        belief_component=belief_component,
        belief_label=fr"$p(\theta_{belief_component})$",
        belief_cmap="turbo",
        belief_marker_size=60.0,
        belief_marker_alpha=0.95,
        belief_marker_perimeter_only=True,
        add_start_markers=True,
        legend=False,
    )
    if title is not None:
        ax.set_title(title)
    if show_cost_box and type_index is not None:
        warm_cost_local = (
            float(warm_cost)
            if warm_cost is not None
            else _rollout_total_cost(game=game, rollout=warm_rollout, type_index=type_index)
        )
        adapted_cost_local = (
            float(adapted_cost)
            if adapted_cost is not None
            else _rollout_total_cost(
                game=game, rollout=adapted_rollout, type_index=type_index
            )
        )
        theta_val = float(_to_numpy(game.theta_vals[type_index]))
        delta_cost = adapted_cost_local - warm_cost_local
        cost_text = (
            rf"$\theta$={theta_val:+.1f}" + "\n"
            + f"warm {cost_label}: {warm_cost_local:.{cost_decimals}f}\n"
            + f"adapted {cost_label}: {adapted_cost_local:.{cost_decimals}f}\n"
            + f"$\\Delta${cost_label}: {delta_cost:+.{cost_decimals}f}"
        )
        ax.text(
            0.02,
            0.98,
            cost_text,
            transform=ax.transAxes,
            va="top",
            ha="left",
            fontsize=9,
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="gray", alpha=0.92),
            zorder=10,
        )
    if show_legend:
        ax.legend(fontsize=8, loc="lower right")
    return ax


def plot_hexner_mod_belief_before_after(
    ax: plt.Axes,
    warm_rollout: RolloutResult,
    adapted_rollout: RolloutResult,
    T: float,
    type_index: int,
    color: str,
    overlap_atol: float = 1e-8,
) -> plt.Axes:
    """
    Overlay belief trajectories (warm-start dashed, adapted solid).
    """
    b_warm = _to_numpy(warm_rollout.belief_traj)
    b_adpt = _to_numpy(adapted_rollout.belief_traj)
    t_grid = np.linspace(0.0, T, b_warm.shape[0])
    p_warm = b_warm[:, 0]
    p_adapt = b_adpt[:, 0]

    if np.allclose(p_warm, p_adapt, atol=overlap_atol, rtol=0.0):
        ax.plot(
            t_grid,
            p_adapt,
            linestyle="-",
            linewidth=2.2,
            color=color,
            alpha=0.95,
            label=fr"true type={type_index} warm=adapted ($p(\theta_0)$)",
        )
        return ax

    # Draw adapted first and warm second so dashed warm remains visible.
    ax.plot(
        t_grid,
        p_adapt,
        linestyle="-",
        linewidth=2.4,
        color=color,
        alpha=0.75,
        label=fr"true type={type_index} adapted ($p(\theta_0)$)",
    )
    ax.plot(
        t_grid,
        p_warm,
        linestyle="--",
        linewidth=2.2,
        color=color,
        alpha=1.0,
        label=fr"true type={type_index} warm ($p(\theta_0)$)",
    )
    return ax


def plot_hexner_mod_case_study_schematic(
    game: HexnerModGame,
    K: int,
    x0_center: np.ndarray,
    x0_alt: np.ndarray,
    figsize: tuple[float, float] = (16, 10),
    font_size: float = 20.0,
    title_size: float = 20.0,
    legend_size: float = 18.0,
    use_latex_style: bool = True,
) -> tuple[plt.Figure, tuple[plt.Axes, plt.Axes]]:
    """
    Build the case-study schematic used at the top of the notebook.
    """
    targets = _targets(game)

    rc = _latex_style_rc(base_fontsize=font_size) if use_latex_style else {}
    with mpl.rc_context(rc=rc):
        fig = plt.figure(figsize=figsize)
        gs = fig.add_gridspec(
            2,
            2,
            height_ratios=[1.2, 1.0],
            width_ratios=[1.0, 1.0],
            hspace=0.01,
            wspace=0.01,
        )

        # Panel A: operational map-style schematic.
        axA = fig.add_subplot(gs[0, 0])
        axA.set_title(
            "B) Drone Under Attack: Schematics",
            fontsize=title_size,
        )
        start_points = [
            (float(x0_center[0]), float(x0_center[1]), "o", "red", "P1 start"),
            (float(x0_center[2]), float(x0_center[3]), "o", "orange", "P2 start"),
            # (float(x0_alt[0]), float(x0_alt[1]), "o", "gray", "P1 start (alt)"),
            # (float(x0_alt[2]), float(x0_alt[3]), "s", "gray", "P2 start (alt)"),
        ]
        plot_hexner_mod_context(
            ax=axA,
            game=game,
            show_map_boundary=True,
            show_corridors=True,
            show_targets=True,
            start_points=start_points,
            legend=True,
            label_fontsize=font_size,
            tick_fontsize=max(font_size - 1.0, 8.0),
            legend_fontsize=legend_size,
            use_math_labels=True,
        )
        axA.add_patch(
            FancyArrowPatch(
                (x0_center[0], x0_center[1]),
                (targets[0, 0], targets[0, 1]),
                arrowstyle="->",
                mutation_scale=14,
                linewidth=1.5,
                color="tab:red",
                alpha=0.8,
            )
        )
        axA.add_patch(
            FancyArrowPatch(
                (x0_center[0], x0_center[1]),
                (targets[1, 0], targets[1, 1]),
                arrowstyle="->",
                mutation_scale=14,
                linewidth=1.5,
                color="tab:blue",
                alpha=0.8,
            )
        )

        # Panel B: terminal priorities by type.
        axB = fig.add_subplot(gs[0, 1])
        # empty y ticks to visually separate from panel A.
        axB.set_yticks([])

        axB.set_title("C) Type-Dependent Terminal Priorities", fontsize=title_size)
        plot_hexner_mod_context(
            ax=axB,
            game=game,
            show_map_boundary=True,
            show_corridors=True,
            show_targets=True,
            legend=True,
            label_fontsize=font_size,
            tick_fontsize=max(font_size - 1.0, 8.0),
            legend_fontsize=legend_size,
            use_math_labels=True,
        )
        axB.set_ylabel("")  # to avoid vertical space for ylabel

        k0 = np.diag(_to_numpy(game._K1_type[0]))[:2]
        k1 = np.diag(_to_numpy(game._K1_type[1]))[:2]
        axB.add_patch(
            FancyArrowPatch(
                (targets[0, 0] - 0.55, targets[0, 1]),
                (targets[0, 0] + 0.55, targets[0, 1]),
                arrowstyle="<->",
                mutation_scale=12,
                linewidth=1.2,
                color="tab:red",
                alpha=0.8,
            )
        )
        axB.add_patch(
            FancyArrowPatch(
                (targets[0, 0], targets[0, 1] - 0.22),
                (targets[0, 0], targets[0, 1] + 0.22),
                arrowstyle="<->",
                mutation_scale=12,
                linewidth=2.0,
                color="tab:red",
                alpha=0.95,
            )
        )
        axB.add_patch(
            FancyArrowPatch(
                (targets[1, 0] - 0.22, targets[1, 1]),
                (targets[1, 0] + 0.22, targets[1, 1]),
                arrowstyle="<->",
                mutation_scale=12,
                linewidth=2.0,
                color="tab:blue",
                alpha=0.95,
            )
        )
        axB.add_patch(
            FancyArrowPatch(
                (targets[1, 0], targets[1, 1] - 0.55),
                (targets[1, 0], targets[1, 1] + 0.55),
                arrowstyle="<->",
                mutation_scale=12,
                linewidth=1.2,
                color="tab:blue",
                alpha=0.8,
            )
        )
        interp_text = (
            rf"- type-0 target: $Q_x={k0[0]:.0f}$, $Q_y={k0[1]:.0f}$ (strict in $y$)"
            + "\n"
            + rf"- type-1 target: $Q_x={k1[0]:.0f}$, $Q_y={k1[1]:.0f}$ (strict in $x$)"
        )
        axB.text(
            0.1,
            0.4,
            interp_text,
            transform=axB.transAxes,
            fontsize=max(font_size - 1.0, 8.0),
            bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="gray", alpha=0.9),
        )

    # # Panel C: conceptual reveal timeline.
    # axC = fig.add_subplot(gs[1, :])
    # axC.set_title("C) Anticipated Signaling Pattern (Conceptual Timeline)")
    # axC.set_xlim(0, K)
    # axC.set_ylim(0, 1)
    # axC.set_yticks([])
    # axC.set_xlabel("discrete time step k")
    # axC.add_patch(
    #     Rectangle(
    #         (0, 0.15),
    #         K * 0.65,
    #         0.25,
    #         color="orange",
    #         alpha=0.25,
    #         label="conceal-dominant window",
    #     )
    # )
    # axC.add_patch(
    #     Rectangle(
    #         (K * 0.65, 0.15),
    #         K * 0.35,
    #         0.25,
    #         color="green",
    #         alpha=0.25,
    #         label="reveal-dominant window",
    #     )
    # )
    # axC.text(
    #     0.2,
    #     0.55,
    #     "Early: keep beliefs close to prior\n(avoid helping P2 too soon)",
    #     fontsize=10,
    # )
    # axC.text(
    #     K * 0.68,
    #     0.55,
    #     "Late: reveal enough to\ncommit to type-specific terminal approach",
    #     fontsize=10,
    # )
    # axC.plot([0, K], [0.15, 0.15], color="black", linewidth=1.2)
    # axC.plot([0, K], [0.40, 0.40], color="black", linewidth=1.2)
    # axC.grid(True, axis="x", alpha=0.25)
    # axC.legend(fontsize=9, loc="upper right")

        return fig, (axA, axB) # , axC) 
