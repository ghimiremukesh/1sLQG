"""Matched simulator comparisons for the informed policy, from archived summaries."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter

ROOT = Path(__file__).resolve().parents[1] / "results" / "simultaneous"


def percent(numerator, denominator):
    """Ratio of paired means. Resample training seeds and starts independently."""
    n, m = numerator.shape
    numerator, denominator = np.broadcast_arrays(numerator, denominator)
    rng = np.random.default_rng(2026121312)
    a = rng.multinomial(n, np.full(n, 1 / n), size=10000) / n
    b = rng.multinomial(m, np.full(m, 1 / m), size=10000) / m

    def boot(values):
        return ((a @ values) * b).sum(1)

    den = boot(denominator)
    if not np.all(den > 0) or not denominator.mean() > 0:
        raise ValueError("Relative comparison has an unstable denominator")
    lo, hi = np.quantile(100 * boot(numerator) / den, [0.025, 0.975])
    return 100 * numerator.mean() / denominator.mean(), lo, hi


CARTPOLE_MODELS = ("lq", "original", "tangent", "native")


def cartpole(path, protocol):
    costs = {}
    contexts = {}
    immediate = {}
    with path.open() as stream:
        for r in csv.DictReader(stream):
            if r["kind"] not in ("net", "immediate") or r["arm"] not in CARTPOLE_MODELS:
                continue
            for k, v in protocol.items():
                if float(r[k]) != v:
                    raise ValueError("CartPole evaluation settings differ")
            i, j = int(r["seed"]), int(r["case"])
            if (r["kind"] == "immediate") != (i == -1):
                raise ValueError("An immediate disclosure policy has no fitted seed")
            target = immediate if i == -1 else costs
            key = r["arm"], i, j
            state = tuple(float(r[k]) for k in ("x0", "x1", "x2", "x3", "p0"))
            if key in target or contexts.setdefault(j, state) != state:
                raise ValueError("Unpaired CartPole data")
            trial = [float(r[f"cost_{t}"]) for t in range(2)]
            if (
                not np.isfinite([*state, *trial]).all()
                or float(r["cost"]) != max(trial)
                or any(
                    not 1 <= int(r[f"steps_{t}"]) <= protocol["budget"]
                    for t in range(2)
                )
                or float(r["early"]) != 0
                or any(not 0 <= float(r[k]) <= 1 for k in ("peak_u", "peak_v"))
            ):
                raise ValueError("Invalid CartPole response or evaluation budget")
            target[key] = float(r["cost"])
    if set(costs) != {
        (a, i, j) for a in CARTPOLE_MODELS for i in range(5) for j in range(64)
    }:
        raise ValueError("Unexpected CartPole observations")
    paired = {
        arm: np.array([[costs[arm, i, j] for j in range(64)] for i in range(5)])
        for arm in CARTPOLE_MODELS
    }
    # The clipped and box-constrained original models coincide on these starts.
    if not np.allclose(paired["lq"], paired["original"], atol=1e-14, rtol=0):
        raise ValueError("Show the bounded original LQ model separately")
    if set(immediate) != {(a, -1, j) for a in CARTPOLE_MODELS for j in range(64)}:
        raise ValueError("Incomplete immediate disclosure data")
    fixed = {
        arm: np.array([[immediate[arm, -1, j] for j in range(64)]])
        for arm in CARTPOLE_MODELS
    }
    return paired, fixed


def check_training(path):
    with path.open() as stream:
        final = [
            r
            for r in csv.DictReader(stream)
            if r["arm"] == "original" and int(r["iteration"]) == 5000
        ]
    if sorted(int(r["seed"]) for r in final) != list(range(5)) or any(
        int(r["active"]) != 0 or not 0 <= float(r["peak"]) < 1 for r in final
    ):
        raise ValueError("Check the claim of inactive training bounds")


def draw(output, root=ROOT):
    nav = json.loads((root / "navigation-control/summary.json").read_text())
    if nav["checks"]["response_gap"] > 1e-12 or nav["checks"]["replay_error"] > 1e-10:
        raise ValueError("Navigation response or replay mismatch")
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
            "font.size": 8,
            "pdf.fonttype": 42,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.6,
            "axes.edgecolor": "#404244",
            "text.color": "#202426",
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "xtick.major.size": 2.6,
            "ytick.major.size": 2.6,
            "mathtext.fontset": "dejavusans",
        }
    )
    fig, axes = plt.subplots(
        1, 3, figsize=(6.78, 2.26), gridspec_kw={"width_ratios": [1.15, 1, 1]}
    )
    fig.subplots_adjust(left=0.081, right=0.987, top=0.79, bottom=0.215, wspace=0.52)
    cost, info, cart = axes
    for ax, tag, title in zip(
        axes,
        "abc",
        ["Navigation", "P2’s belief about P1’s goal", "CartPole"],
        strict=True,
    ):
        ax.text(-0.22, 1.23, tag, transform=ax.transAxes, weight="bold", fontsize=10.5)
        ax.text(
            0.5,
            1.23,
            title,
            transform=ax.transAxes,
            ha="center",
            weight="bold",
            fontsize=8.3,
        )
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#dbdcda", lw=0.45)
    brown, teal = "#a64c2c", "#006d68"
    held = json.loads((root / "navigation-control/heldout.json").read_text())
    traces = {
        (r["arm"], r["seed"], r["swap"]): np.array(r["cost"])
        for r in held["traces"]
        if r["step"] == 5000
    }
    immediate = traces["immediate", -1, False]

    def series(arm, swap=False):
        return np.stack([traces[arm, i, swap] for i in range(5)])

    lq, box, adjusted = series("lq"), series("box"), series("lq", True)
    if lq.shape != (5, 100) or len(held["cases"]) != 100:
        raise ValueError("Unpaired navigation data")
    print(
        "Navigation increase in advantage over immediate revelation (%)",
        percent(lq - box, immediate - lq),
    )
    print(
        "Signaling share after changing controls (%)", percent(adjusted - box, lq - box)
    )
    final = {}
    for arm, color, marker, label in [
        ("lq", brown, "s", "Clipped LQ"),
        ("box", teal, "o", "Trained with bounds"),
    ]:
        rows = [
            r
            for r in nav["curves"]
            if r["arm"] == arm and not r["swap"] and r["step"] <= 5000
        ]
        steps = sorted({r["step"] for r in rows})
        if steps[-1] != 5000 or any(
            sorted(r["seed"] for r in rows if r["step"] == s) != list(range(5))
            for s in steps
        ):
            raise ValueError("Incomplete navigation comparison")
        scores = np.array([[r["cost"] for r in rows if r["step"] == s] for s in steps])
        final[arm] = scores[-1].mean()
        np.testing.assert_allclose(final[arm], series(arm).mean(), atol=1.0e-12, rtol=0)
        scores = immediate.mean() - scores
        x = np.log1p(steps)
        cost.fill_between(
            x, scores.min(1), scores.max(1), color=color, alpha=0.14, lw=0
        )
        style = {
            "color": color,
            "marker": marker,
            "ms": 3.3,
            "mec": "white",
            "mew": 0.35,
            "lw": 1.15,
        }
        cost.plot(x, scores.mean(1), label=label, **style)
        obs = np.mean([r["information"] for r in rows if r["step"] == 5000], 0)
        info.step(np.arange(1, 26), obs, where="post", **style)
    np.testing.assert_allclose(
        final["box"] - final["lq"],
        nav["comparisons"]["box_minus_lq"]["mean"],
        atol=1e-12,
    )
    from experiments.disclosure_schedule import navigation_costs

    cases = [(np.array(x), np.array(p)) for _, x, p, _ in held["cases"]]
    threshold = navigation_costs(20, cases, replay=True)
    if (box <= threshold).any():
        raise ValueError("Check the selected navigation disclosure rule")
    fixed = immediate.mean() - threshold.mean()
    cost.axhline(fixed, color="#353d4e", lw=0.95, ls=(0, (4, 2)), zorder=0)
    cost.text(0.06, fixed + 0.009, "Reveal on move 21", fontsize=7, color="#353d4e")
    ticks = [0, 10, 100, 1000, 5000]
    cost.set(
        xticks=np.log1p(ticks),
        xticklabels=["0", "10", "100", "1k", "5k"],
        xlabel="Training iteration",
        ylabel="Cost reduction",
        ylim=(-0.026, 0.176),
    )
    cost.axhline(0, lw=0.65, color="#55585a", ls="--")
    info.set(
        xlim=(17.75, 25.25),
        ylim=(-0.055, 1.055),
        yticks=np.arange(5) / 4,
        xticks=[18, 20, 22, 24, 25],
        xlabel="Navigation move",
        ylabel="Uncertainty reduced",
    )
    info.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    check_training(root / "cartpole-control/training.csv")
    results = {"net": [], "immediate": []}
    for key, scale in [("test", 1), ("triple", 3)]:
        data = json.loads((root / "cartpole-control" / f"{key}.json").read_text())
        if (
            data["protocol"]
            != {"scale": scale, "iteration": 5000, "budget": 40, "delta": 0.001}
            or data["replay"]["max_cost_error"] > 1e-11
        ):
            raise ValueError("Inconsistent CartPole protocol")
        costs, fixed = cartpole(
            root / "cartpole-control" / f"{key}.csv", data["protocol"]
        )
        for name in ("lq", "tangent"):
            rec = data["native_minus_" + name]
            lo, hi = -np.array(rec["interval"])[::-1]
            avg = -rec["mean"]
            if not 0 < lo <= avg <= hi or rec["pairs"] != 320:
                raise ValueError("Check log scale and paired sample size")
            np.testing.assert_allclose(
                avg,
                data[name]["cost"]["mean"] - data["native"]["cost"]["mean"],
                atol=1e-15,
                rtol=0,
            )
            difference = costs[name] - costs["native"]
            np.testing.assert_allclose(difference.mean(), avg, rtol=0, atol=1e-15)
            avg, lo, hi = percent(difference, costs[name])
            if not 0 < lo <= avg <= hi:
                raise ValueError("Relative log scale requires positive endpoints")
            print("CartPole reduction (%)", key, name, avg, lo, hi)
            if name == "tangent":
                results["net"].append((avg, lo, hi))
        results["immediate"].append(
            percent(fixed["tangent"] - fixed["native"], fixed["tangent"])
        )

    from experiments.cartpole_angle import summarize

    large = summarize(root / "cartpole-control" / "angle.csv")
    for kind, offset, color, sym, label in [
        ("net", -0.13, brown, "s", "Learned"),
        ("immediate", 0.13, "#465b83", "D", "Immediate"),
    ]:
        results[kind].append(
            (
                large[kind]["reduction_percent"],
                *large[kind]["paired_95_percent_interval"],
            )
        )
        avg, lo, hi = np.array(results[kind]).T
        if not np.all((0 < lo) & (lo <= avg) & (avg <= hi)):
            raise ValueError("Relative log scale requires positive endpoints")
        print("CartPole vs discrete LQ (%),", kind, avg, lo, hi)
        cart.errorbar(
            np.arange(3) + offset,
            avg,
            yerr=[avg - lo, hi - avg],
            fmt=sym,
            color=color,
            capsize=3.5,
            ms=3.4,
            lw=1,
            label=label,
        )
    cart.set(
        yscale="log",
        xticks=[0, 1, 2],
        xticklabels=["Original", "All ×3", "Angle ×6"],
        xlabel="Initial state range",
        xlim=(-0.43, 2.5),
        ylim=(1e-5, 0.12),
        yticks=[1e-5, 1e-4, 1e-3, 1e-2, 1e-1],
        ylabel="Cost reduction (%)",
    )
    for ax, anchor in [(cost, (0.325, 0.91)), (cart, (0.851, 0.91))]:
        h, l = ax.get_legend_handles_labels()
        fig.legend(
            h,
            l,
            ncol=2,
            loc="upper center",
            bbox_to_anchor=anchor,
            frameon=False,
            borderaxespad=0,
            handlelength=1.4,
            columnspacing=1.2,
            handletextpad=0.38,
            fontsize=7.3,
        )
    fig.savefig(
        output,
        dpi=200,
        metadata={"CreationDate": None} if Path(output).suffix == ".pdf" else None,
    )
    plt.close(fig)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    draw(cli.parse_args().output)
