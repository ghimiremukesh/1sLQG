"""Draw joint exploitability and both deviation gains, on separate task scales."""

import json
import sys
from pathlib import Path

import matplotlib as mpl
import numpy as np

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import LogLocator, NullLocator

ROOT = Path("results/simultaneous/joint")


def draw(path, group="all", method="neural"):
    mpl.rcParams.update(
        {
            "pdf.fonttype": 42,
            "font.size": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    names = [
        "navigation",
        "cartpole",
        "flight-bullet",
        "manipulation",
        "landing",
        "flight-landing",
    ]
    titles = [
        "Navigation",
        "CartPole",
        "Coupled flight",
        "TwoArmLift",
        "Nominal landing",
        "Private-weight flight",
    ]
    if group == "main":
        names, titles = names[:4], titles[:4]
        fig, axs = plt.subplots(1, 4, figsize=(8.8, 2.24), squeeze=False)
    elif group == "appendix":
        names, titles = names[4:], titles[4:]
        fig, axs = plt.subplots(1, 2, figsize=(6, 2.3), squeeze=False)
    else:
        fig, axs = plt.subplots(2, 3, figsize=(8.5, 4.2))
    for ax, name, title in zip(axs.flat, names, titles, strict=True):
        doc = json.loads((ROOT / f"{name}.json").read_text())
        rows = doc["rows"]
        if method == "neural" and name in ("cartpole", "landing", "flight-landing"):
            doc = {}
            rows = json.loads((ROOT.parent / "one" / f"{name}.json").read_text())
            for r in rows:
                r.update(
                    p1_gain=r["p1_found"],
                    p2_gain=r["p2"],
                    exploitability=r["exploitability_lower"],
                )
            title += "*"
        steps = sorted({r["step"] for r in rows})
        ax.set_yscale("log")
        ax.set_xscale("function", functions=(np.log1p, np.expm1))
        ax.set_xlim(0, steps[-1])
        ax.set_xticks(
            {300: [0, 5, 30, 300], 2000: [0, 10, 100, 2000], 5000: [0, 10, 300, 5000]}[
                steps[-1]
            ]
        )
        ax.set_title(title, fontsize=10, loc="left", weight="bold")
        if "accepted" in doc:
            ax.axvline(doc["accepted"], color="#888888", ls=":", lw=1)
        ax.grid(axis="y", lw=0.45, color="#d7dbe0")
        for key, label, color, ls in [
            ("p1_gain", "P1 deviation gap", "#006c85", "-"),
            ("p2_gain", "P2 deviation gap", "#ba4b21", "--"),
            ("exploitability", "Exploitability", "#28233c", "-"),
        ]:
            y = np.array([[r[key] for r in rows if r["step"] == t] for t in steps])
            ax.plot(
                steps,
                np.maximum(1e-12, y.mean(1)),
                ls,
                color=color,
                label=label,
                lw=1.4,
                marker="o" if key == "exploitability" else None,
                ms=2.5,
            )
            if key == "exploitability":
                ax.fill_between(
                    steps, y.min(1), y.max(1), alpha=0.15, color=color, lw=0
                )
        ax.yaxis.set_major_locator(LogLocator(numticks=4))
        ax.yaxis.set_minor_locator(NullLocator())
        ax.tick_params(labelsize=8, length=2)
    fig.legend(
        *axs[0, 0].get_legend_handles_labels(),
        loc="upper center",
        ncol=3,
        frameon=False,
    )
    fig.supxlabel("P1 update", fontsize=10, y=0.015)
    fig.subplots_adjust(
        left=0.073, right=0.983, bottom=0.13, top=0.844, wspace=0.39, hspace=0.57
    )
    if group != "all":
        fig.subplots_adjust(
            left=0.066 if group == "main" else 0.09,
            right=0.977,
            bottom=0.245,
            top=0.735,
            wspace=0.57,
        )
    fig.savefig(path, metadata={"CreationDate": None}, dpi=170)


if __name__ == "__main__":
    draw(*sys.argv[1:])
