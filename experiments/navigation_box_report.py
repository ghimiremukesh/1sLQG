"""Check matched navigation runs and summarize costs against bounded responses."""

import argparse
import json
from pathlib import Path

import numpy as np

from .cartpole_summary import paired
from .navigation_curves import STEPS


def summarize(root):
    cases = None
    counts = {
        "replayed_steps": 0,
        "response_gap": 0.0,
        "replay_error": 0.0,
        "evaluations": 0,
    }
    curves = []
    scores = {}
    traces = []
    resources = []
    signals = {}

    def read(folder, arm, seed, step, swap=False):
        nonlocal cases
        d = json.loads((root / folder / f"{arm}-{seed}.json").read_text())
        if (d["arm"], d["seed"], d["iteration"], d["delta"], d.get("swap", False)) != (
            arm,
            seed,
            step,
            0.001,
            swap,
        ):
            raise ValueError("Wrong evaluation metadata")
        rows = d["rows"]
        ids = [
            (r["case"], r["state"], r["prior"], r["unconstrained_minimum"])
            for r in rows
        ]
        if cases is None:
            cases = ids
        if cases != ids or [r[0] for r in ids] != list(range(1200000, 1200100)):
            raise ValueError("Unpaired test data")
        counts["evaluations"] += len(rows)
        counts["replayed_steps"] += len(rows) * 25 * d["leaves"]
        for key in ["response_gap", "replay_error"]:
            counts[key] = max(counts[key], max(r[key] for r in rows))
        if counts["response_gap"] > 1.0e-20 or counts["replay_error"] > 1.0e-11:
            raise ArithmeticError("Inaccurate response or simulator replay")

        def column(key):
            v = np.array([r[key] for r in rows])
            if not np.isfinite(v).all():
                raise ArithmeticError(key)
            return v

        z = column("posterior_variance_explained")
        if (
            z.shape != (100, 25)
            or z.min() < -1e-12
            or z.max() > 1 + 1e-12
            or np.diff(z).min() < -1.0e-12
        ):
            raise ValueError("Invalid information profile")
        if swap:
            np.testing.assert_array_equal(z, signals[arm, seed])
        elif step == 5000:
            signals[arm, seed] = z
        nominal = column("primal")
        excess = nominal - column("unconstrained_minimum")
        if (arm == "lq" and not swap or arm == "analytical") and excess.min() < -1e-10:
            raise ArithmeticError("Below the LQ optimum")
        if arm == "analytical":
            np.testing.assert_allclose(excess, 0.0, atol=1e-12, rtol=0.0)
        cost = column("cost")
        curves.append(
            dict(
                arm=arm,
                seed=seed,
                step=step,
                swap=swap,
                leaves=d["leaves"],
                cost=cost.mean(),
                primal=nominal.mean(),
                information=z.mean(0).tolist(),
                **{k: column(k).mean() for k in ("clipped", "shifts", "active")},
            )
        )
        if step >= 5000:
            traces.append(
                {
                    "arm": arm,
                    "seed": seed,
                    "step": step,
                    "swap": swap,
                    "cost": cost.tolist(),
                    "primal": nominal.tolist(),
                }
            )
        return cost

    for arm in ("lq", "box"):
        for seed in range(5):
            for stage, batch, start, end in [
                ("net", 4, 0, 5000),
                ("refined", 8, 5000, 6000),
            ]:
                with np.load(
                    root / stage / f"{arm}-{seed}.npz", allow_pickle=False
                ) as a:
                    if (
                        a["arm"],
                        a["seed"],
                        a["batch"],
                        a["iteration"][0],
                        a["iteration"][-1],
                        a["branching"],
                    ) != (arm, seed, batch, start, end, 0.03):
                        raise ValueError("Wrong training setup")
                    if stage == "net":
                        previous = a["validation"][-1]
                        paths = a["paths"]
                    else:
                        np.testing.assert_array_equal(previous, a["validation"][0])
                        np.testing.assert_array_equal(paths, a["paths"])
                    resources.append(
                        {
                            "arm": arm,
                            "seed": seed,
                            "stage": stage,
                            "seconds": float(a["seconds"][-1]),
                            "peak_bytes": int(a["peak_bytes"]),
                            "validation_gradient": float(a["gradient"][-1]),
                            "residual": float(a["residual"].max()),
                            "gap": float(a["duality_gap"].max()),
                        }
                    )
        for it in STEPS:
            scores[arm, it] = np.stack(
                [read(f"curves/{it}", arm, s, it) for s in range(5)]
            )
        scores[arm, 6000] = np.stack([read("repeat", arm, s, 6000) for s in range(5)])
        scores[arm, "swap"] = np.stack(
            [read("swap/5000", arm, s, 5000, True) for s in range(5)]
        )
    refs = {arm: read("eval", arm, -1, 5000) for arm in ("pool", "immediate")}
    refs["analytical"] = read("repeat", "analytical", -1, 6000)
    lq, box = scores["lq", 5000], scores["box", 5000]
    np.testing.assert_array_equal(scores["lq", 0], scores["box", 0])
    comparisons = {
        "box_minus_lq": paired(box - lq),
        "change_control_only": paired(scores["lq", "swap"] - lq),
        "change_signals_only": paired(scores["box", "swap"] - lq),
        "change_signals_after_control": paired(box - scores["lq", "swap"]),
        "refined": paired(scores["box", 6000] - scores["lq", 6000]),
        **{f"box_minus_{k}": paired(box - v) for k, v in refs.items()},
    }
    return {
        "checks": counts,
        "comparisons": comparisons,
        "curves": curves,
        "resources": resources,
    }, {"cases": cases, "traces": traces}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    summary, rows = summarize(args.root)
    for name, data in [("summary", summary), ("heldout", rows)]:
        (args.output / f"{name}.json").write_text(
            json.dumps(data, allow_nan=False, indent=2) + "\n"
        )
    print(summary["checks"])
    for k, v in summary["comparisons"].items():
        print(k, v["mean"], v["interval"], v["negative"])
