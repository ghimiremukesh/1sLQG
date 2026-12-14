"""Plot the two deviation gaps and their mean in simultaneous play."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def draw(source, output):
    rows = json.loads(source.read_text())["rows"]

    def series(key):
        return np.array([r[key] for r in rows])

    x = series("step")
    np.testing.assert_array_equal(x, np.arange(0, 1501, 100))
    np.testing.assert_allclose(
        series("p1_gain") + series("p2_gain"), series("nash_conv"), atol=1e-12, rtol=0
    )
    np.testing.assert_allclose(
        series("nash_conv"), 2 * series("exploitability"), atol=1e-12, rtol=0
    )
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
            "font.size": 8,
            "pdf.fonttype": 42,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.linewidth": 0.6,
            "axes.edgecolor": "#373a3c",
            "mathtext.fontset": "dejavusans",
        }
    )
    fig, ax = plt.subplots(figsize=(5.2, 1.77))
    fig.subplots_adjust(left=0.135, right=0.67, top=0.94, bottom=0.237)
    for key, tag, col, sym, style in [
        ("p1_gain", "P1 deviation gap", "#006c85", "s", "-"),
        ("p2_gain", "P2 deviation gap", "#ba4b21", "o", "--"),
        ("nash_conv", "NashConv", "#465b83", None, "--"),
        ("exploitability", "Exploitability", "#222426", None, "-"),
    ]:
        y = series(key)
        if not np.all(np.isfinite(y) & (y > 0)):
            raise ValueError("Check log scale")
        ax.semilogy(
            x,
            y,
            label=tag,
            marker=sym,
            lw=1.05,
            ls=style,
            color=col,
            ms=3.6,
            mec="white",
            mew=0.32,
        )
    ax.set_axisbelow(True)
    ax.grid(axis="y", lw=0.5, color="#dbdcda")
    ax.set(
        xticks=np.arange(0, 1501, 300),
        yticks=[1, 1e-2, 1e-4, 1e-6],
        ylabel="Cost difference",
        xlabel="Training iteration",
    )
    ax.legend(
        loc="center left",
        bbox_to_anchor=(1, 0.5),
        frameon=False,
        handlelength=1.9,
        handletextpad=0.55,
    )
    fig.savefig(output)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    draw(**vars(p.parse_args()))
