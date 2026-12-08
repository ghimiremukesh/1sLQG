"""Draw the paper figure from the discrete Hexner trajectory archive."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from hexner_reference import simultaneous_path


COLORS = ('#166a79', '#a54825')
INK = '#29353b'
STYLES = {
    'complete_': dict(linestyle=(0, (1, 2)), linewidth=1.7),
    '': dict(linestyle='-', linewidth=1.45),
    'analytical': dict(linestyle='none', marker='o', markersize=3.2,
                       markerfacecolor='none', markeredgewidth=.65),
}


def plot(archive, output):
    style = {**plt.rcParamsDefault, 'font.size': 8, 'pdf.fonttype': 42}
    with np.load(archive) as data, plt.rc_context(style):
        fig, axes = plt.subplots(1, 3, figsize=(7.05, 2.02), gridspec_kw={'width_ratios': [1.15, 1.15, 1]})
        fig.subplots_adjust(left=.073, right=.98, top=.85, bottom=.34, wspace=.50)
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
            ax.set(xlim=(-1.08, 1.08), xticks=[-1, 0, 1], xlabel='Horizontal position',
                   title=rf'Target $(0,{theta:+.0f})$')
            ax.set(ylim=(-1.12, .12) if theta < 0 else (-.12, 1.12), yticks=[0, theta / 2, theta])
            ax.set_aspect('equal')
            belief = data[prefix + 'belief_traj'][:, 1]
            axes[2].step(t, belief, where='post', color=INK, **STYLES[''])
            upper = belief[-1] > .5
            axes[2].annotate(rf'$(0,{theta:+.0f})$', xy=(t[-1], belief[-1]),
                             xytext=(-1, -4 if upper else 4), textcoords='offset points',
                             ha='right', va='top' if upper else 'bottom', fontsize=7, color=INK)
        axes[0].set_ylabel('Vertical position')
        axes[2].set(xlim=(-.02, 1.02), ylim=(-.07, 1.07), xticks=[0, .6, 1], yticks=[0, .5, 1],
                    xlabel='Time (s)', ylabel=r'$P(\theta=+1)$', title="P2's belief")
        for ax in axes:
            ax.spines[['right', 'top']].set_visible(False)
            ax.tick_params(length=2.5, labelsize=7)
            ax.xaxis.labelpad = 2
            ax.yaxis.labelpad = 2
        handles = [Line2D([], [], color=c, lw=2.3, label=f'P{j}') for j, c in enumerate(COLORS, 1)]
        for key, label in [('', 'Learned'), ('analytical', 'Analytical solution'),
                           ('complete_', 'Complete information')]:
            handles.append(Line2D([], [], color=INK, label=label, **STYLES[key]))
        fig.legend(handles=handles, loc='lower center', bbox_to_anchor=(.5, .01), ncol=len(handles),
                   frameon=False, fontsize=7, handlelength=1.6, columnspacing=1.15, handletextpad=.4,
                   numpoints=2)
        metadata = {'Creator': '1sLQG'}
        if Path(output).suffix.lower() == '.pdf':
            metadata.update(CreationDate=None, ModDate=None)
        fig.savefig(output, dpi=230, metadata=metadata)
        plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    plot(args.archive, args.output)
