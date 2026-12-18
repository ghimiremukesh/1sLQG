"""Compile the complete LQ comparison and render the paper's four panels."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from .cams_inputs import GAMES, bounded_p1_response_unbounded

TITLES = ("Hexner", "Drone landing", "Coupled flight", "TwoArmLift")
LABEL = {"tree": "Riccati", "full": "CAMS-MPC", "sample": "Sampled CAMS-MPC"}
TARGETS = (0.25, 0.1, 0.01, 1.0e-4, 1.0e-6)


def arms(game):
    return ("tree", "full", "sample") if game in GAMES[:2] else ("tree", "sample")


def collect(root):
    replay = json.loads((root / "replay.json").read_text())
    docs = {}
    for game in GAMES:
        for method in arms(game):
            tag = f"{game}-{method}"
            trials = []
            for seed in range(5):
                folder = root / "official" / f"{tag}-{seed}"
                d = json.loads((folder / "score.json").read_text())
                assert d["seed"] == seed and d["game"] == game
                assert d["rows"][0]["step"] == 0 and d["rows"][0]["time"] == 0
                assert all(
                    a["step"] < b["step"] and a["time"] < b["time"]
                    for a, b in zip(d["rows"], d["rows"][1:])
                )
                if game in GAMES[2:] and method == "tree":
                    assert d["rows"][-1]["step"] == 300
                else:
                    assert 20 <= d["rows"][-1]["time"] < 21
                if method != "tree":
                    assert d["samples"] == (0 if method == "full" else 256)
                    assert len(d["rows"]) == 9
                    if game in GAMES[:2]:
                        e = replay[game][folder.name]
                        assert "response-" + str(d["rows"][-1]["step"]) in e
                        assert max(e.values()) < 1e-6
                        assert all(r["sep"] > 0 for r in d["rows"])
                        if game == "landing" and d["scale"] is not None:
                            assert "bounded" in e
                            d["box_check"] = json.loads(
                                (folder / "bounded.json").read_text()
                            )["lower"]
                    else:
                        assert all(r["draws"] == 8192 for r in d["rows"])
                else:
                    assert all(r["upper"] >= r["lower"] - 1e-12 for r in d["rows"])
                for row in d["rows"]:
                    file = folder / f"{row['step']}.npz"
                    row["checkpoint_sha256"] = hashlib.sha256(
                        file.read_bytes()
                    ).hexdigest()
                trials.append(d)
            docs[tag] = trials
        if game in GAMES[:2]:
            for a, b in zip(docs[game + "-full"], docs[game + "-sample"], strict=True):
                with (
                    np.load(
                        root / "official" / f"{game}-full-{a['seed']}" / "0.npz"
                    ) as p,
                    np.load(
                        root / "official" / f"{game}-sample-{b['seed']}" / "0.npz"
                    ) as q,
                ):
                    for k in p.files:
                        np.testing.assert_array_equal(p[k], q[k])
    return docs


def first(d, threshold):
    for r in d["rows"]:
        if r["upper"] is not None and r["upper"] <= threshold:
            return r["time"]
    return None


def summaries(docs):
    rows = {}
    for game in GAMES:
        for method in arms(game):
            key = f"{game}-{method}"
            ds = docs[key]
            bound = "upper" if method == "tree" else "lower"
            vals = [d["rows"][-1][bound] for d in ds]
            last = [d["rows"][-1] for d in ds]
            s = {
                "gap": vals,
                "mean": np.mean(vals),
                "median": np.median(vals),
                "direction": bound,
                "rss_mib": np.median([d["peak"] / 2**20 for d in ds]),
                "setup_s": np.median([d["setup"] for d in ds]),
                "ms_per_update": np.median(
                    [1000 * r["time"] / r["step"] for r in last]
                ),
                "seconds": np.median([r["time"] for r in last]),
                "updates": int(np.median([r["step"] for r in last])),
                "init": np.median([d["rows"][0][bound] for d in ds]),
                "targets": {},
            }
            if "box_check" in ds[0]:
                s["bounded_landing"] = [d["box_check"] for d in ds]
            for threshold in TARGETS:
                reached = [first(d, threshold) for d in ds]
                excluded = [all(r["lower"] > threshold for r in d["rows"]) for d in ds]
                s["targets"][str(threshold)] = {
                    "first_upper_seconds": reached,
                    "excluded_at_all_saved_points": excluded,
                }
            # Finite search values remain available as witnesses in the raw
            # scores, including when the true unrestricted response diverges.
            s["unbounded_response"] = (
                method != "tree" and bounded_p1_response_unbounded(game)
            )
            rows[key] = s
    return rows


def plot(docs, output):
    import matplotlib as mpl

    mpl.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    plt.rcParams.update(
        {
            "font.size": 9,
            "pdf.fonttype": 42,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.labelcolor": "#183446",
            "xtick.color": "#425963",
            "ytick.color": "#425963",
        }
    )
    fig, axes = plt.subplots(2, 2, figsize=(7.05, 4.65))
    fig.subplots_adjust(
        left=0.098, right=0.97, bottom=0.115, top=0.835, hspace=0.55, wspace=0.28
    )
    styles = {
        "tree": ("#007467", "v", "-"),
        "full": ("#aa432c", "^", "--"),
        "sample": ("#454d9b", "^", ":"),
    }
    for ax, game, title in zip(axes.flat, GAMES, TITLES, strict=True):
        for method in arms(game):
            color, marker, ls = styles[method]
            if method != "tree" and bounded_p1_response_unbounded(game):
                ax.text(
                    0.96,
                    0.85,
                    "Sampled CAMS-MPC: $+\\infty$",
                    transform=ax.transAxes,
                    ha="right",
                    color=color,
                    fontsize=8,
                )
                continue
            ds = docs[f"{game}-{method}"]
            field = "upper" if method == "tree" else "lower"
            if method == "tree" and game in GAMES[2:]:
                # Early stopping makes checkpoint counts vary. Use shared
                # deadlines, and show the endpoint at the actual stop.
                groups = [[d["rows"][0] for d in ds]]
                for t in (0.01, 0.025, 0.05, 0.1, 0.2):
                    if all(d["rows"][-1]["time"] > t for d in ds):
                        groups.append(
                            [next(r for r in d["rows"] if r["time"] >= t) for d in ds]
                        )
                groups.append([d["rows"][-1] for d in ds])
            elif method == "tree":
                groups = [[d["rows"][0] for d in ds]]
                for t in (0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 15.0, 20.0):
                    groups.append(
                        [next(r for r in d["rows"] if r["time"] >= t) for d in ds]
                    )
            else:
                groups = list(zip(*(d["rows"] for d in ds), strict=True))
            times = np.median([[r["time"] for r in group] for group in groups], axis=1)
            y = np.array([[r[field] for r in group] for group in groups])
            assert np.min(y) > 0
            ax.fill_between(
                times, y.min(1), y.max(1), color=color, alpha=0.095, linewidth=0
            )
            ax.plot(
                times,
                np.median(y, axis=1),
                color=color,
                ls=ls,
                marker=marker,
                markersize=4,
                lw=1.6,
            )
        ax.set_yscale("log")
        ax.set_xscale("symlog", linthresh=0.025)
        ax.set_xticks([0, 0.025, 0.1, 1, 5, 20], ["0", ".025", ".1", "1", "5", "20"])
        ax.set_xlim(-0.002, 27)
        ax.set_title(title, loc="left", weight="bold", fontsize=10, color="#183446")
        ax.grid(axis="y", color="#dde5e7", lw=0.65)
        ax.tick_params(labelsize=8)
        ax.spines[["bottom", "left"]].set_color("#93a4ac")
    for ax in axes[:, 0]:
        ax.set_ylabel("P1 gap bound")
    for ax in axes[1]:
        ax.set_xlabel("Optimizer time (s)")
    handles = [
        Line2D(
            [],
            [],
            color=c,
            marker=m,
            ls=ls,
            label=LABEL[k] + (" (upper)" if k == "tree" else " (lower)"),
        )
        for k, (c, m, ls) in styles.items()
    ]
    fig.legend(handles=handles, loc="upper center", frameon=False, ncol=3, fontsize=8.5)
    fig.savefig(
        output / "cams_cost.pdf",
        metadata={"CreationDate": None, "Creator": "Matplotlib"},
    )
    fig.savefig(output / "cams_cost.png", dpi=180)
    plt.close(fig)


def dual_plot(dual, output, own):
    """Hold final primal fixed for the second, dual training phase."""
    import matplotlib.pyplot as plt

    plt.rcParams["pdf.fonttype"] = 42
    fig, axes = plt.subplots(2, 2, figsize=(7.8, 4.1), layout="constrained")
    for ax, game, title in zip(axes.flat, GAMES, TITLES, strict=True):
        for arm, color, marker in [
            ("full", "#b64c19", "o"),
            ("sample", "#315b9a", "s"),
        ]:
            if arm not in arms(game):
                continue
            if bounded_p1_response_unbounded(game):
                ax.text(
                    0.96,
                    0.45,
                    "Sampled CAMS-MPC: $+\\infty$",
                    transform=ax.transAxes,
                    ha="right",
                    color=color,
                    fontsize=8,
                )
                continue
            docs = dual[f"{game}-{arm}"]
            rows = [d["rows"][1:] for d in docs]
            xs = np.median([[r["dual_s"] for r in run] for run in rows], axis=0)
            y = np.array([[r["exploitability_lower"] for r in run] for run in rows])
            if not np.isfinite(y).all() or y.min() <= 0:
                raise ValueError("Invalid log scale")
            ax.fill_between(xs, y.min(0), y.max(0), color=color, alpha=0.13, lw=0)
            ax.plot(
                xs,
                np.median(y, axis=0),
                color=color,
                marker=marker,
                ms=3,
                lw=1.4,
                label=LABEL[arm],
            )
        extra = output / "delayed/records.json"
        if game == "manipulation" and extra.is_file():
            runs = json.loads(extra.read_text())
            paths = [r["rows"][1:] for r in runs]
            xs = np.median([[r["dual_s"] for r in p] for p in paths], axis=0)
            ys = np.array([[r["exploitability_lower"] for r in p] for p in paths])
            ax.plot(
                xs, np.median(ys, axis=0), color="#744196", marker="^", ms=3, lw=1.4
            )
            ax.fill_between(xs, ys.min(0), ys.max(0), color="#744196", alpha=0.13, lw=0)
            ax.text(
                0.96,
                0.63,
                "Delayed feedback (lower)",
                color="#744196",
                ha="right",
                fontsize=8,
                transform=ax.transAxes,
            )
        runs = own[f"{game}-tree"]
        color = "#00796b"
        if game == "landing":
            paths = [run["rows"][1:] for run in runs]
            # Keep the common saved prefix and each seed's final checkpoint
            # if a slower machine hits the time cap before 2,000 updates.
            count = min(map(len, paths))
            paths = [path[: count - 1] + path[-1:] for path in paths]
            xs = np.median([[r["dual_s"] for r in run] for run in paths], axis=0)
            for field, style, label in [
                ("pair_lower", "--", "Ours, lower"),
                ("pair_upper", "-", "Ours, upper"),
            ]:
                ys = np.array([[r[field] for r in run] for run in paths])
                ax.plot(
                    xs, np.median(ys, axis=0), style, color=color, lw=1.45, label=label
                )
                ax.fill_between(xs, ys.min(0), ys.max(0), color=color, alpha=0.12, lw=0)
        else:
            xs = [run["rows"][-1]["dual_s"] for run in runs]
            ys = [run["rows"][-1]["pair_upper"] for run in runs]
            ax.scatter(
                np.median(xs),
                np.median(ys),
                marker="D",
                s=23,
                color=color,
                label="Ours, exact",
                clip_on=False,
                zorder=4,
            )
        ax.set_yscale("log")
        ax.set_xscale("symlog", linthresh=0.1)
        ax.set_xlim(-0.012, 25)
        ticks = {
            "hexner": [1e-4, 1e-2, 1],
            "landing": [0.1, 1, 10, 100, 1000],
            "flight-bullet": [1e-4, 1e-2, 1],
            "manipulation": [1e-8, 1e-6, 1e-4, 1e-2]
            if extra.is_file()
            else [1e-9, 1e-8, 1e-7],
        }[game]
        ax.set_yticks(ticks)
        ax.minorticks_off()
        ax.set_xticks([0, 0.1, 1, 5, 20], ["0", "0.1", "1", "5", "20"])
        ax.set_title(title, fontsize=10, pad=3)
        ax.grid(axis="y", alpha=0.22)
        ax.tick_params(labelsize=8)
        ax.spines[["right", "top"]].set_visible(False)
        if ax in axes[:, 0]:
            ax.set_ylabel("Exploitability", fontsize=9)
        if ax in axes[1]:
            ax.set_xlabel("P2 solve time (s)", fontsize=9)
    h, labels = axes.flat[0].get_legend_handles_labels()
    l, names = axes.flat[1].get_legend_handles_labels()
    fig.legend(
        h + l[-2:],
        [v + " (lower)" for v in labels[:2]] + [labels[2]] + names[-2:],
        loc="outside upper center",
        ncol=5,
        frameon=False,
        fontsize=8,
        columnspacing=1.25,
    )
    for suffix in ["pdf", "png"]:
        fig.savefig(output / f"cams_dual.{suffix}", dpi=190)
    plt.close(fig)


def tables(summary, output, dual=None, own=None):
    def fmt(val, upper):
        # Preserve the direction of the printed inequality at three significant figures.
        if val > 0:
            unit = 10.0 ** (np.floor(np.log10(val)) - 2)
            val = (np.ceil(val / unit) if upper else np.floor(val / unit)) * unit
        if val == 0:
            return "0"
        if val >= 0.001:
            return f"{val:.3g}" if val < 1000 else f"{val:.0f}"
        m, e = f"{val:.2e}".split("e")
        return m + r"\times10^{" + str(int(e)) + "}"

    table = []
    md = [
        "# Time and accuracy on four LQ games",
        "",
        "![P1 gap bounds over time](cams_cost.png)",
        "",
        "Medians over five independent training seeds. Upper and lower refer to bounds on P1 one-sided exploitability. Setup includes JIT or warm-up. Process peak includes the framework. The long-grid lower bounds include evaluation uncertainty as described in the [protocol](../../../docs/cams-comparison.md).",
        "",
        "Flight and TwoArmLift use the scalar reduction. In flight the initial Riccati upper bound is below the final sampled CAMS-MPC lower bound. In TwoArmLift an unrestricted yaw deviation gives infinite cost against every bounded P1. This is a property of the policy class. The finite search scores in the JSON files are feasible deviations only.",
        "",
        "| Game | Method | Setup (s) | Train (s) | Updates | ms/update | Peak MiB | Initial P1 | Final P1 |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for game, title in zip(GAMES, TITLES, strict=True):
        for arm in arms(game):
            s = summary[game + "-" + arm]
            fields = [
                title if arm == "tree" else "",
                ("Tree Riccati" if game in GAMES[:2] else "Scalar Riccati")
                if arm == "tree"
                else LABEL[arm],
                f"{s['setup_s']:.2f}",
                f"{s['seconds']:.2f}",
                str(s["updates"]),
                f"{s['ms_per_update']:.2f}",
                f"{s['rss_mib']:.0f}",
            ]
            sign = r"\leq" if arm == "tree" else r"\geq"
            upper = arm == "tree"
            bounds = [s["init"], s["median"]]
            tex = ["$" + sign + " " + fmt(value, upper) + "$" for value in bounds]
            if dual is not None:
                tag = game + "-" + arm
                runs = (own if upper else dual)[tag]
                last = [r["rows"][-1] for r in runs]
                seconds = np.median([r["dual_s"] for r in last])
                fields.append(f"{seconds:.4f}" if seconds < 0.1 else f"{seconds:.2f}")
                if upper:
                    high = np.median([r["pair_upper"] for r in last])
                    if game == "landing":
                        low = np.median([r["pair_lower"] for r in last])
                        tex.append(
                            "$[" + fmt(low, False) + ", " + fmt(high, True) + "]$"
                        )
                    else:
                        tex.append(r"$\leq " + fmt(high, True) + "$")
                else:
                    low = np.median([r["exploitability_lower"] for r in last])
                    tex.append(r"$\geq " + fmt(low, False) + "$")
            if s["unbounded_response"]:
                tex = [r"$+\infty$"] * len(tex)
            table.append(" & ".join(fields + tex) + r" \\")
            numbers = [
                fmt(value, upper).replace(r"\times10^{", "e").rstrip("}")
                for value in bounds[:2]
            ]
            labels = [f"{s['direction']} {v}" for v in numbers]
            if s["unbounded_response"]:
                labels = ["+∞", "+∞"]
            md.append("| " + " | ".join([title, *fields[1:7], *labels]) + " |")
        if game != GAMES[-1]:
            table.append(r"\midrule")
    md += [
        "",
        "## First recorded upper bound at or below each tolerance",
        "",
        "Tree Riccati only. Each entry gives the count out of five and median optimizer seconds among hits. Zero means the initial checkpoint already met the target. The two tightest tolerances were added after checking the TwoArmLift initialization.",
        "",
        "| Game | " + " | ".join(map(str, TARGETS)) + " |",
        "|---|---|---|---|---|---|",
    ]
    for game, title in zip(GAMES, TITLES, strict=True):
        vals = []
        for t in TARGETS:
            hits = [
                v
                for v in summary[game + "-tree"]["targets"][str(t)][
                    "first_upper_seconds"
                ]
                if v is not None
            ]
            vals.append(f"{len(hits)}/5 in {np.median(hits):.3g} s" if hits else "0/5")
        md.append("| " + " | ".join([title] + vals) + " |")
    md += [
        "",
        "## Runs ruled out at every measured checkpoint",
        "",
        "Number of CAMS runs whose P1 gap lower bound exceeded each tolerance at every saved checkpoint. The remaining runs are unresolved. A small lower bound cannot certify that a policy reached the tolerance. No claim is made about iterates between checkpoints.",
        "",
        "| Game | Method | " + " | ".join(map(str, TARGETS)) + " |",
        "|---|---|---|---|---|---|---|",
    ]
    for game, title in zip(GAMES, TITLES, strict=True):
        for arm in arms(game)[1:]:
            vals = [
                str(
                    sum(
                        summary[game + "-" + arm]["targets"][str(t)][
                            "excluded_at_all_saved_points"
                        ]
                    )
                )
                + "/5"
                for t in TARGETS
            ]
            md.append("| " + " | ".join([title, LABEL[arm]] + vals) + " |")
    if own is not None:
        md.extend(
            [
                "",
                "## Paired strategies",
                "",
                "![Pair exploitability for both solvers](cams_dual.png)",
                "",
                "![Unilateral gaps and their average](cams_gaps.png)",
                "",
                "[Per-seed deviations, NashConv and exploitability](deviations.csv) · [Interpretation of the estimates](../../../docs/cams-comparison.md#unilateral-deviations)",
                "",
                "Each method computes its own P2. See the [protocol and paired bounds](../../../docs/cams-comparison.md#pair-exploitability-at-the-final-checkpoint) for the timing conventions and the landing interval.",
            ]
        )
        if (output / "joint-costs.json").is_file():
            md.extend(
                [
                    "",
                    "We sum every joint path for Hexner and landing in the table and curves. The CSV marks each joint cost as enumerated or sampled. Enumerating a pair does not make the deviations best responses.",
                ]
            )
    (output / "README.md").write_text("\n".join(md) + "\n")
    (output / "rows.tex").write_text("\n".join(table) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("--collect", type=Path)
    p.add_argument(
        "--paired",
        action="store_true",
        help="Include the fresh dual runs from --collect",
    )
    p.add_argument(
        "--require-delayed",
        action="store_true",
        help="Require the TwoArmLift delayed-feedback runs included in the paper.",
    )
    p.add_argument(
        "--paper",
        action="store_true",
        help="Require delayed feedback and enumerated joint costs for the short games.",
    )
    args = p.parse_args()
    if (args.require_delayed or args.paper) and not (
        args.output / "delayed/records.json"
    ).is_file():
        p.error(
            "Copy delayed/records.json into the report folder for the paper figures"
        )
    if args.paired and not args.collect:
        p.error("--paired requires --collect")
    if args.paper and args.collect and not args.paired:
        p.error("Fresh paper results require both --collect and --paired")
    if args.paper and not args.collect:
        for source in ("joint-costs", "traces", "dual", "dual-three", "riccati"):
            if not (args.output / f"{source}.json").is_file():
                p.error(f"Missing {source}.json for the paper figures")
    output = args.output
    output.mkdir(exist_ok=True, parents=True)
    if args.collect:
        docs = collect(args.collect)
        (output / "traces.json").write_text(
            json.dumps(docs, indent=2, allow_nan=False) + "\n"
        )
        for k in ["replay", "validation"]:
            (output / f"{k}.json").write_bytes(
                (args.collect / f"{k}.json").read_bytes()
            )
        if args.paired:
            from .cams_collect_pairs import collect_pairs

            collect_pairs(args.collect, output, docs)
            if args.paper:
                from .cams_enumerate import collect as enumerate_short_games

                enumerate_short_games(args.collect, output)
    docs = json.loads((output / "traces.json").read_text())
    summary = summaries(docs)
    (output / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )
    for k, d in summary.items():
        if d["unbounded_response"]:
            print(k, "unrestricted P1 gap +inf (finite search scores in JSON)")
            continue
        print(
            k,
            " ".join(
                f"{d[x]:.4g}"
                for x in (
                    "init",
                    "median",
                    "mean",
                    "setup_s",
                    "seconds",
                    "ms_per_update",
                    "rss_mib",
                )
            ),
        )
    plot(docs, output)
    dual = own = None
    if (args.paired or not args.collect) and (output / "dual.json").exists():
        dual = json.loads((output / "dual.json").read_text())
        own = json.loads((output / "riccati.json").read_text())
        for tag, runs in docs.items():
            tree = tag.endswith("-tree")
            for run, row in zip(runs, (own if tree else dual)[tag], strict=True):
                last = run["rows"][-1]
                if (run["seed"], last["step"], last["checkpoint_sha256"]) != (
                    row["seed"],
                    row["step"],
                    row["primal_sha256"],
                ):
                    raise ValueError(f"Unmatched primal and dual for {tag}")
                if tree:
                    if abs(last["B"] - row["rows"][-1]["B"]) > 1e-10:
                        raise ValueError("Inconsistent response")
                    continue
                if row["pair_lower"] != row["rows"][-1]["exploitability_lower"]:
                    raise ValueError("Inconsistent pair bound")
        dual_plot(dual, output, own)
        from .cams_deltas import build

        build(output, own, dual, json.loads((output / "dual-three.json").read_text()))
    tables(summary, output, dual, own)
