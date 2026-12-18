"""Draw the paper figure from the discrete Hexner trajectory archive."""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

if __package__:
    from .hexner_reference import simultaneous_path
    from .paper_style import BLUE, INK, RED, STYLE, panel
else:
    from hexner_reference import simultaneous_path
    from paper_style import BLUE, INK, RED, STYLE, panel

COLORS = (BLUE, RED)
STYLES = {
    'complete_': {'linestyle': (0, (1, 2)), 'linewidth': 1.15},
    '': {'linestyle': '-', 'linewidth': 1.05},
    'analytical': {'linestyle': 'none', 'marker': 'o', 'markersize': 3.2,
                       'markerfacecolor': 'none', 'markeredgewidth': .65},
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
        weights = a[2**k - 1 : 2**(k + 1) - 1]
        joint = (joint[:, :, None] * weights).transpose(0, 2, 1).reshape(-1, 2)
        mass = joint.sum(-1)
        live = mass > 0
        info.append(1 - 4 * (joint[live].prod(-1) / mass[live]).sum())
    return np.array(info)


def disclosure_panels(fig, axes, starts, root):
    """Compare what the two games disclose, and the cost of ruling out partial beliefs."""
    from experiments.disclosure_schedule import landing
    from experiments.landing_study import compare

    report = landing(root)
    summary = compare(root / "landing-match")
    hexner, drone = [], []
    for i in range(5):
        with np.load(root / f"hexner/p1-{i}.npz") as h:
            if h["update"][-1] != 2000:
                raise ValueError("Incorrect homing horizon")
            hexner.append(uncertainty_reduced(h["logits"][-1]))
        with np.load(root / f"landing-match/full/riccati-{i}-2000.npz") as g:
            drone.append(uncertainty_reduced(g["param0"]))
    a, b = axes[2:]
    green = "#006d68"
    for curves, color, style in [(hexner, INK, "--"), (drone, green, "-")]:
        mean = np.mean(curves, axis=0)
        a.step(range(11), mean, where="post", lw=1.25, color=color, ls=style)
    a.text(1.45, 0.57, "Landing", color=green, size=7.2)
    a.text(2, 0.11, "Hexner", color=INK, size=7.2)
    a.set(xlim=(-0.15, 10), ylim=(-0.04, 1.05), xticks=[0, 1, 6, 8, 10],
          yticks=[0, .5, 1], yticklabels=["0%", "50%", "100%"],
          xlabel="Completed moves")
    panel(fig, starts[2], .93, "c", "Uncertainty reduced")
    curve = report["primal_by_shared"]
    np.testing.assert_allclose(min(curve), summary["best_primal_date"], rtol=0, atol=1e-12)
    b.plot(range(11), curve, color=INK, lw=1.0, marker="o", ms=2.7,
           markeredgewidth=0.7, markerfacecolor="white")
    y = summary["riccati"]["ordered"]
    b.axhline(y, color=green, lw=1.35)
    b.text(0.1, 0.68, "Fixed\ndisclosure\ntime", va="top", linespacing=1, color=INK, size=7)
    b.text(10.1, y + 0.022, "Learned", ha="right", color=green, size=7)
    b.set(xlim=(-0.28, 10.28), ylim=(0.10, 0.70), xticks=[0, 2, 4, 6, 8, 10],
          yticks=[.2, .4, .6], xlabel="Moves before disclosure")
    panel(fig, starts[3], .93, "d", "Landing cost")


def plot(archive, output, *, gap=None, paper_data=None):
    style = {**plt.rcParamsDefault, **STYLE}
    with np.load(archive) as data, plt.rc_context(style):
        with_gap = gap is not None or paper_data is not None
        ratios = [1.15, 1.15, 1, 1.1] if with_gap else [1.15, 1.15, 1]
        fig, axes = plt.subplots(1, len(ratios), figsize=(7.05, 1.77 if with_gap else 2.02),
                                gridspec_kw={'width_ratios': ratios})
        fig.subplots_adjust(left=.073, right=.977 if with_gap else .98, top=.85, bottom=.36 if with_gap else .34, wspace=.67 if with_gap else .50)
        starts = [.005, .265, .519, .754] if with_gap else [.005, .345, .682]
        t = data['time']
        # The dynamics are exact between decisions under held acceleration.
        fine_dt = (t[1] - t[0]) * np.arange(10)[None, :, None] / 10
        for ax, theta in zip(axes[:2], data['theta'], strict=True):
            prefix = f'type{theta}_'
            # Older archives contain the notebook reference on a different grid.
            if prefix + 'analytical_x_traj' in data:
                analytical = {f: data[prefix + 'analytical_' + f] for f in ('x_traj', 'u_traj', 'v_traj')}
            else:
                analytical = simultaneous_path(t, data[prefix + 'x_traj'][0], theta, [[.05, .025], [.05, .1]])
            for label, style in STYLES.items():
                paths = analytical if label == 'analytical' else {
                    f: data[prefix + label + f] for f in ('x_traj', 'u_traj', 'v_traj')}
                for player, color in enumerate(COLORS, 1):
                    start = (player - 1) * 4
                    states = paths['x_traj'][:, start:start+4]
                    acc = paths['u_traj' if player == 1 else 'v_traj']
                    xy = states[:-1, None, :2] + fine_dt * states[:-1, None, 2:] + .5 * fine_dt**2 * acc[:, None]
                    xy = np.vstack((xy.reshape(-1, 2), states[-1, :2]))
                    ax.plot(*xy.T, color=color, markevery=10, **style)
            ax.plot(0, theta, '*', color=INK, markersize=7)
            for x, name, ink in [(-.93, 'P1', BLUE), (.93, 'P2', RED)]:
                ax.text(x, .26 * theta, name, fontsize=7, color=ink, weight='bold', ha='center', va='center')
            ax.set(xlim=(-1.08, 1.08), xticks=[-1, 0, 1], xlabel='Horizontal position')
            panel(fig, starts[0] if ax is axes[0] else starts[1], .93, 'a' if ax is axes[0] else 'b', f'Target (0, {theta:+.0f})'.replace('-', '−'))
            ax.set(ylim=(-1.12, .12) if theta < 0 else (-.12, 1.12), yticks=[0, theta / 2, theta])
            ax.set_aspect('equal')
            if paper_data is None:
                belief = data[prefix + 'belief_traj'][:, 1]
                axes[2].step(t, belief, where='post', color=INK, **STYLES[''])
                upper = belief[-1] > .5
                axes[2].annotate(rf'$(0,{theta:+.0f})$', xy=(t[-1], belief[-1]),
                                 xytext=(-1, -4 if upper else 4), textcoords='offset points',
                                 ha='right', va='top' if upper else 'bottom', fontsize=7, color=INK)
        axes[0].set_ylabel('Vertical position')
        if paper_data is not None:
            disclosure_panels(fig, axes, starts, paper_data)
        else:
            axes[2].set(xlim=(-.02, 1.02), ylim=(-.07, 1.07), xticks=[0, .6, 1], yticks=[0, .5, 1],
                        xlabel='Time (s)', ylabel=r'$P(\theta=+1)$')
            panel(fig, starts[2], .93, "c", "P2’s belief")
        if gap is not None:
            from tools.plot_p1_gaps import plot_gap
            plot_gap(axes[3], 'hexner', gap)
            axes[3].set_xlabel("Training iteration")
            panel(fig, starts[3], .93, "d", "P1 exploitability")
        for ax in axes:
            ax.spines[['right', 'top']].set_visible(False)
            ax.tick_params(length=2.5, labelsize=7)
            ax.xaxis.labelpad = 2
            ax.yaxis.labelpad = 2
        handles = [Line2D([], [], color=c, lw=1.8, label=f'P{j}') for j, c in enumerate(COLORS, 1)]
        for key, label in [('', 'Learned'), ('analytical', 'Analytical solution'),
                           ('complete_', 'Complete information')]:
            handles.append(Line2D([], [], color=INK, label=label, **STYLES[key]))
        fig.legend(handles=handles, loc='lower center', bbox_to_anchor=(.5, .01), ncol=len(handles),
                   frameon=False, fontsize=7, handlelength=1.6, columnspacing=1.15, handletextpad=.4,
                   numpoints=2)
        metadata = {'Creator': 'Matplotlib'}
        if Path(output).suffix.lower() == '.pdf':
            metadata.update(CreationDate=None, ModDate=None)
        fig.savefig(output, dpi=230, metadata=metadata)
        plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    parser.add_argument('output', type=Path)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--paper-data', type=Path, help='Simultaneous results for the disclosure comparison')
    modes.add_argument('--traces', type=Path, help='Include the five-run P1 gap as panel d')
    args = parser.parse_args()
    gap = json.loads(args.traces.read_text())['hexner'] if args.traces else None
    plot(args.archive, args.output, gap=gap, paper_data=args.paper_data)
