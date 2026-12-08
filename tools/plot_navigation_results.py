"""Plot the held-out navigation comparison and the validation learning curves."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import NullLocator


METHODS = {
    'riccati': ('Tree Riccati', '#165775', 'o', '-'),
    'extragradient': ('Numerical saddle', '#576b73', 'x', ':'),
    'cams': ('CAMS-MPC', '#aa4728', 's', '-'),
    'ppo': ('Public-belief PPO', '#2c784d', '^', '--'),
    'recurrent': ('Recurrent PPO', '#9162a1', 'D', '-.'),
}


def plot_held_out(axis, paired):
    axis.axvline(0, color='#666666', lw=0.8, ls='--')
    methods = ('cams', 'extragradient', 'ppo', 'recurrent')
    for row, method in enumerate(methods):
        stat = paired[method]['worst_diff']  # Stored as Riccati minus baseline.
        effects = -np.asarray(stat['by_seed'])
        low, high = -np.asarray(stat['ci95'])[::-1]
        axis.scatter(effects, row + np.linspace(-0.14, 0.14, len(effects)),
                     s=12, color='#82949b', alpha=0.8, linewidths=0)
        axis.plot([low, high], [row, row], lw=1.7, color='#165775')
        axis.scatter(-stat['mean'], row, s=26, facecolor='white', edgecolor='#165775', lw=1.3, zorder=4)
    axis.set_yticks(range(len(methods)), [METHODS[m][0] for m in methods])
    axis.set_ylim(len(methods) - 0.52, -0.48)
    axis.set_xscale('symlog', linthresh=0.012)
    axis.margins(x=0.08)
    lower, upper = axis.get_xlim()
    ticks = [x for x in (-10, -1, -0.1, -0.01, 0, 0.01, 0.1, 1, 10) if lower <= x <= upper]
    axis.set_xticks(ticks, [f'{x:g}' for x in ticks])
    axis.set_xlabel('Baseline cost minus Riccati cost')
    axis.set_title('A   Held-out policy cost', loc='left', weight='bold')
    axis.grid(axis='x', color='#e0e3e5', lw=0.6)


def plot_learning(axis, learning, tolerance):
    axis.axhline(tolerance, color='#747474', lw=0.8, ls='--', zorder=0)
    displayed_costs = []
    for method, (name, color, marker, style) in METHODS.items():
        points = learning['curves'][method]
        updates = sorted(map(int, points))
        excess = [points[str(u)]['excess_over_final_riccati']['mean'] for u in updates]
        displayed_costs.extend(excess)
        axis.plot(updates, excess, marker=marker, ms=3.8, mfc='white', mew=1.05,
                  color=color, lw=1.1, ls=style, label=name)
        if method == 'cams' and 'extended_cams' in learning:
            extension = learning['extended_cams']
            extra_updates = sorted(map(int, extension))
            extra_excess = [extension[str(u)]['excess_over_final_riccati']['mean'] for u in extra_updates]
            displayed_costs.extend(extra_excess)
            axis.plot([updates[-1], *extra_updates], [excess[-1], *extra_excess],
                      marker=marker, ms=3.8, mfc='white', mew=1.05, color=color, lw=1.1, ls=':')
    axis.set_xscale('symlog', linthresh=1)
    axis.set_yscale('symlog', linthresh=0.003)
    axis.set_xlim(-0.08, 2000)
    bottom = min(-0.001, 1.3 * min(displayed_costs))
    axis.set_ylim(bottom, max(4.5, 1.3 * max(displayed_costs)))
    axis.set_xticks([0, 1, 5, 25, 50, 100, 300, 1500], ['0', '1', '5', '25', '50', '100', '300', '1500'])
    ticks = [value for value in (-0.1, -0.01, 0, 0.01, 0.1, 1) if value >= bottom]
    axis.set_yticks(ticks, [f'{value:g}' for value in ticks])
    axis.set_xlabel('Offline training updates')
    axis.set_ylabel('Cost above final Riccati policy')
    axis.set_title('B   Validation learning curves', loc='left', weight='bold')
    axis.yaxis.set_minor_locator(NullLocator())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=Path('docs/results/navigation.json'))
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    data = json.loads(args.data.read_text())
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8, 'axes.titlesize': 9,
                         'axes.labelsize': 8, 'xtick.labelsize': 7, 'ytick.labelsize': 8,
                         'axes.spines.top': False, 'axes.spines.right': False, 'pdf.fonttype': 42})
    figure, (left, right) = plt.subplots(1, 2, figsize=(7.0, 2.75), gridspec_kw={'width_ratios': (0.95, 1.22)})
    figure.subplots_adjust(left=0.18, right=0.978, bottom=0.29, top=0.89, wspace=0.44)
    plot_held_out(left, data['test']['paired'])
    plot_learning(right, data['learning'], data['protocol']['absolute_cost_tolerance'])
    handles, labels = right.get_legend_handles_labels()
    figure.legend(handles, labels, loc='lower center', bbox_to_anchor=(0.50, 0.015),
                  ncol=5, frameon=False, fontsize=7, handlelength=1.5,
                  handletextpad=0.4, columnspacing=1.1)
    for axis in (left, right):
        axis.xaxis.set_minor_locator(NullLocator())
        axis.set_axisbelow(True)
        axis.tick_params(length=3, color='#707070')
        axis.spines[['left', 'bottom']].set_color('#8a969b')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.output, dpi=220, facecolor='white')
    plt.close(figure)


if __name__ == '__main__':
    main()
