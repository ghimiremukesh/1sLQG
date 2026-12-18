"""Compare deviations of each frozen pair on the same simultaneous grid."""

import csv
import json

import numpy as np

from .cams_inputs import GAMES, bounded_p1_response_unbounded

LABELS = ("Hexner", "Drone landing", "Coupled flight", "TwoArmLift")


def deltas(row, *, unbounded=False):
    if "delta1_estimate" in row:
        d1, d2 = row["delta1_estimate"], row["delta2_estimate"]
        nc = row["nashconv_estimate"]
        e = row["exploitability_estimate"]
    else:
        d1, d2 = row["p1_lower"], row["p2"]
        nc = row["nashconv_lower"]
        e = row["pair_lower"]
    if not np.isfinite([d1, d2, nc, e]).all() or min(d1, d2) < -1e-10:
        raise ValueError("Invalid unilateral deviation")
    np.testing.assert_allclose([d1 + d2, 2 * e], nc, rtol=1e-10, atol=1e-10)
    if unbounded:
        return np.array([d1, np.inf, np.inf, np.inf])
    return np.array([d1, d2, nc, e])


def format_value(v):
    if np.isposinf(v):
        return r"$+\infty$"
    if abs(v) < 1e-13:
        return r"$<10^{-13}$"
    value = f"{v:.3g}"
    if "e" in value:
        a, b = value.split("e")
        return "$" + a + r"\times10^{" + str(int(b)) + "}$"
    return value


def lower_values(values, digits):
    return [f"{x:.{digits}f}" for x in np.floor(values * 10**digits) / 10**digits]


def build(output, own, dual, three):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import LogLocator

    archive = output / "joint-costs.json"
    if archive.is_file():
        from .cams_enumerate import apply_records

        dual, three = apply_records(json.loads(archive.read_text()), dual, three)

    plt.rcParams["pdf.fonttype"] = 42
    fig, axes = plt.subplots(
        4, 3, figsize=(7.8, 6.0), sharex=True, layout="constrained"
    )
    lines = []
    cases = []
    for i, (game, title) in enumerate(zip(GAMES, LABELS, strict=True)):
        methods = [("Riccati", own[game + "-tree"], 0)]
        for mode, label in (("full", "CAMS-MPC"), ("sample", "Sampled CAMS-MPC")):
            tag = game + "-" + mode
            if tag not in dual:
                continue
            methods.extend([(label, dual[tag], 2), (label, three[tag], 3)])
        extra = output / "delayed/records.json"
        if game == "manipulation" and extra.is_file():
            methods.append(("Delayed feedback", json.loads(extra.read_text()), 2))
        for label, runs, width in methods:
            if [r["seed"] for r in runs] != list(range(5)):
                raise ValueError("Incomplete seed group")
            unbounded = (
                bool(width)
                and label != "Delayed feedback"
                and bounded_p1_response_unbounded(game)
            )
            values = []
            for run in runs:
                if width and run["atoms"] != width:
                    raise ValueError("Unexpected support")
                for k, row in enumerate(run["rows"]):
                    vals = deltas(row, unbounded=unbounded)
                    phase = "initial" if k == 0 else "dual"
                    cases.append(
                        [
                            game,
                            label,
                            width or "",
                            run["seed"],
                            phase,
                            row["primal_step"],
                            row["dual_step"],
                            row["dual_s"],
                            row.get("J", row.get("J_estimate")),
                            row["J_se"],
                            *vals,
                            "enumerated"
                            if row.get("joint_enumerated") or (not width and i < 2)
                            else "sampled",
                        ]
                    )
                initial = deltas(run["rows"][0], unbounded=unbounded)
                values.append([initial[3], *vals])
            avg = np.mean(values, axis=0)
            cells = [
                title if width == 0 else "",
                label,
                str(width or 1),
                # Round feasible deviations down, as in the landing stress test.
                *(
                    lower_values(avg, 3 if game == "hexner" else 2)
                    if width and runs[0]["rows"][-1].get("joint_enumerated")
                    else map(format_value, avg)
                ),
            ]
            lines.append(" & ".join(cells) + r" \\")
            if width == 3:
                continue
            color, marker = (
                ("#00796b", "D")
                if not width
                else (
                    ("#315b9a", "s")
                    if label.startswith("Sampled")
                    else ("#b64c19", "o")
                )
            )
            if label == "Delayed feedback":
                color, marker = "#744196", "^"
            paths = [r["rows"][1:] for r in runs]
            count = min(map(len, paths))
            paths = [p[: count - 1] + p[-1:] for p in paths]
            t = np.median([[r["dual_s"] for r in p] for p in paths], axis=0)
            y = np.mean(
                [[deltas(r, unbounded=unbounded) for r in p] for p in paths], axis=0
            )
            for ax, index in zip(axes[i], (0, 1, 3), strict=True):
                if unbounded and index != 0:
                    ax.text(
                        0.97,
                        0.53,
                        "Sampled CAMS-MPC: $+\\infty$",
                        transform=ax.transAxes,
                        ha="right",
                        color=color,
                        fontsize=7,
                    )
                    continue
                ax.plot(
                    t,
                    y[:, index],
                    marker=marker,
                    ms=4.4 if len(t) == 1 else 2.6,
                    lw=1.25,
                    color=color,
                    label=label,
                    clip_on=False,
                )
        if i < 3:
            lines.append(r"\midrule")
        axes[i, 0].set_ylabel(title, fontsize=8)
        for ax in axes[i]:
            ax.set_yscale("log")
            ax.set_xscale("symlog", linthresh=0.1)
            ax.set_xlim(-0.013, 26)
            ax.yaxis.set_major_locator(LogLocator(numticks=5))
            ax.set_xticks([0, 0.1, 1, 5, 20], ["0", "0.1", "1", "5", "20"])
            ax.tick_params(labelsize=7)
            ax.minorticks_off()
            ax.grid(axis="y", alpha=0.25)
            ax.spines[["top", "right"]].set_visible(False)
    for ax, label in zip(
        axes[0],
        (r"P1 deviation $\Delta_1$", r"P2 deviation $\Delta_2$", "Exploitability"),
        strict=True,
    ):
        ax.set_title(label, fontsize=9)
    for ax in axes[-1]:
        ax.set_xlabel("P2 solve time (s)", fontsize=8)
    h, l = axes[0, 0].get_legend_handles_labels()
    hh, ll = axes[-1, 0].get_legend_handles_labels()
    if "Delayed feedback" in ll:
        h.append(hh[-1])
        l.append(ll[-1])
    fig.legend(h, l, loc="outside upper center", frameon=False, ncol=len(h), fontsize=8)
    for ext in ("png", "pdf"):
        fig.savefig(
            output / ("cams_gaps." + ext),
            dpi=180,
            metadata={"CreationDate": None} if ext == "pdf" else None,
        )
    plt.close(fig)
    with (output / "deviations.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            [
                "game",
                "method",
                "cams_atoms",
                "seed",
                "phase",
                "p1_step",
                "p2_step",
                "p2_seconds",
                "J",
                "J_se",
                "delta1",
                "delta2",
                "nashconv",
                "exploitability",
                "joint_evaluation",
            ]
        )
        writer.writerows(cases)
    (output / "deltas.tex").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    folder = parser.parse_args().output
    build(
        folder,
        *(
            json.loads((folder / (name + ".json")).read_text())
            for name in ("riccati", "dual", "dual-three")
        ),
    )
