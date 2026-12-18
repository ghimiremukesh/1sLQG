"""Plot full-duration simultaneous exploitability from saved response costs."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import NullLocator

from tools.paper_style import BLUE, INK, STYLE, panel

ROOT = Path(__file__).resolve().parents[1] / "results/simultaneous/simulators"
TITLES = {
    "navigation": "Navigation",
    "cartpole": "CartPole",
    "flight-bullet": "Flight",
    "flight-landing": "Approach",
    "manipulation": "TwoArmLift",
}


def validate(data, *, lq_only=False):
    rows = data["rows"]
    end = len(rows) - 1
    assert [r["iteration"] for r in rows] == list(range(end + 1))
    if not lq_only:
        assert [r["iteration"] for r in data["native"]] == sorted(
            {0, end, *[2**j for j in range(end.bit_length())]}
        )
    for r in rows if lq_only else rows + data["native"]:
        if "lower_bound" in r:
            B, L, y = r["p2_cost"], r["p1_cost"], r["lower_bound"]
            probes = r.get("descent", [])
            if data["game"] in ("flight-bullet", "flight-landing"):
                assert [(d["mode"], d["speed"]) for d in probes] == [
                    (mode, s)
                    for mode in ("vertical", "horizontal")
                    for s in (0.4, 0.6, 0.8, 1.0)
                ]
                for d in probes:
                    assert len(d["p1_lengths"]) == 2
                    assert len(d["p2_lengths"]) == rows[r["iteration"]]["paths"]
                    assert all(
                        k == data["horizon"] for k in d["p1_lengths"] + d["p2_lengths"]
                    )
                    assert d["p2_cost"] <= B + 1e-12
            else:
                assert not probes
            assert (
                len(r["search"]) == 14 + len(probes)
                and min(np.diff(r["search"])) >= -1e-12
            )
            assert y == r["search"][-1]
            np.testing.assert_allclose(
                [np.mean(r["initial_by_type"]), np.mean(r["best_by_type"])],
                [r["pair"], L],
                rtol=0,
                atol=1e-12,
            )
        else:
            B, L, y = r["br_p2"], r["br_p1"], r["exploitability"]
            assert abs(r["nash_conv"] - (B - L)) < 1e-12
        assert min(r["gain_p1"], r["gain_p2"]) >= -1e-10
        np.testing.assert_allclose(
            [r["gain_p1"], r["gain_p2"], y],
            [r["pair"] - L, B - r["pair"], (B - L) / 2],
            rtol=0,
            atol=1e-12,
        )


def collect(folder, output):
    for name in TITLES:
        data = json.loads((folder / f"{name}.json").read_text())
        data["native"] = sorted(
            (json.loads(f.read_text()) for f in folder.glob(f"{name}-[0-9]*.native")),
            key=lambda r: r["iteration"],
        )
        validate(data)
        (output / f"{name}.json").write_text(
            json.dumps(data, indent=2, allow_nan=False) + "\n"
        )
        print(
            name,
            len(data["rows"]),
            sum(r["episodes"] for r in data["native"]),
            data["rows"][-1]["exploitability"],
            data["native"][-1]["lower_bound"],
        )


def plot(root, output):
    for native in (False, True):
        draw(root, output, native)


def draw(root, output, native, *, benchmark_row=False):
    titles = {
        k: v for k, v in TITLES.items() if not benchmark_row or k != "flight-landing"
    }
    if benchmark_row and native:
        raise ValueError("The benchmark row shows unconstrained reference pairs only")
    output.mkdir(exist_ok=True, parents=True)
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(
            1, len(titles), figsize=(6.75, 1.53 if benchmark_row else 1.78), sharey=True
        )
        fig.subplots_adjust(
            left=0.084, right=0.985, top=0.805, bottom=0.278, wspace=0.20
        )
        if benchmark_row:
            fig.subplots_adjust(
                left=0.078, right=0.986, top=0.79, bottom=0.29, wspace=0.41
            )
        for ax, (name, title), letter in zip(
            axes, titles.items(), "abcde"[: len(titles)], strict=True
        ):
            data = json.loads((root / f"{name}.json").read_text())
            validate(data, lq_only=benchmark_row)
            panel(
                fig,
                ax.get_position().x0 - 0.012,
                0.89 if benchmark_row else 0.905,
                letter,
                title,
            )
            end = len(data["rows"]) - 1
            ax.set_yscale("log")
            ax.set_ylim(*((6e-5, 2) if native else (2e-13, 2)))
            ax.set_yticks(
                [1.0, 1e-1, 1e-2, 1e-3, 1e-4] if native else [1, 1e-4, 1e-8, 1e-12]
            )
            if native:
                assert all(6e-5 < r["lower_bound"] < 2 for r in data["native"])
            ax.yaxis.set_minor_locator(NullLocator())
            ax.grid(axis="y", lw=0.45, color="#d5d5d5")
            ax.set_axisbelow(True)
            ax.set_xlim(-0.025 * np.log1p(end), 1.045 * np.log1p(end))
            ticks = (
                [0, 1, 10]
                + ([100] if end > 120 else [])
                + ([1000] if end > 1000 else [])
            )
            ax.set_xticks(np.log1p(ticks), ticks)
            if native:
                ax.plot(
                    [np.log1p(r["iteration"]) for r in data["native"]],
                    np.maximum([r["lower_bound"] for r in data["native"]], 1e-12),
                    color=BLUE,
                    lw=0.85,
                    ls="--",
                    marker="o",
                    ms=3,
                    mfc="white",
                    mew=0.8,
                    label="Simulator lower bound",
                )
            else:
                ax.plot(
                    np.log1p(np.arange(end + 1)),
                    np.maximum([r["exploitability"] for r in data["rows"]], 1e-12),
                    color=INK,
                    lw=1.15,
                    label="LQ game",
                )
        axes[0].set_ylabel("Mean gain found" if native else "Exploitability")
        fig.text(0.535, 0.038, "Solver iteration", ha="center", size=8)
        stem = "simulator_deviations" if native else "simulator_curves"
        if benchmark_row:
            stem = "simulator_reference"
        fig.savefig(output / (stem + ".pdf"), metadata={"CreationDate": None})
        fig.savefig(output / (stem + ".png"), dpi=200)
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--collect", type=Path)
    parser.add_argument(
        "--benchmark-row",
        action="store_true",
        help="Plot the four separately fitted LQ pairs for the appendix",
    )
    parser.add_argument(
        "--reference-dir", type=Path, help="Read the LQ reference scores from a fresh refit"
    )
    args = parser.parse_args()
    if args.reference_dir and (not args.benchmark_row or args.collect):
        parser.error("--reference-dir requires --benchmark-row without --collect")
    args.output.mkdir(parents=True, exist_ok=True)
    if args.collect:
        collect(args.collect, args.output)
    root = args.output if args.collect else ROOT
    if args.benchmark_row:
        draw(args.reference_dir or root, args.output, False, benchmark_row=True)
    else:
        plot(root, args.output)
