"""Collect checked landing sweeps and regenerate the tables without JAX."""

import argparse
import json
from pathlib import Path
from statistics import mean, median

from .landing_sweep import ARMS, GRID, SCREEN, TEST, select_table


def load(path):
    return json.loads(path.read_text())


def collect(root, out, game):
    import numpy as np
    import torch

    from .landing_clip import clipped
    from .landing_match import LOWER, UPPER
    from .landing_sweep_score import read, select

    torch.set_num_threads(1)
    feedback = select(root)
    table = select_table(game, root)
    g = read(game)
    assert float(g["hi"]) == UPPER and float(g["lo"]) == LOWER
    out.mkdir(exist_ok=True, parents=True)
    for phase in ["screen", "test"]:
        replay = load(root / f"replay-{phase}.json")
        docs = {}
        if phase == "screen":
            ids = {
                f"{a}-{i}-{s}": (a, i, s)
                for a in ARMS
                for i in range(len(GRID))
                for s in SCREEN
            }
        else:
            ids = {f"tree-{s}": ("tree", None, s) for s in TEST}
            for a in ARMS:
                for s in TEST:
                    ids[f"{a}-{s}"] = (a, feedback[a], s)
                    if table[a] != feedback[a]:
                        ids[f"{a}-table-{s}"] = (a, table[a], s)
        assert set(replay) == {k for k, v in ids.items() if v[0] != "tree"}
        for key, (arm, i, seed) in ids.items():
            f = root / phase / key
            d = load(f / "score.json")
            rows = d["rows"]
            last = rows[-1]
            assert d["seed"] == seed and d["game"] == "landing"
            if phase == "test":
                assert rows[0]["step"] == 0 and last["time"] >= 20
            if arm == "tree":
                d["clipped"] = clipped(f, g)
            else:
                scale, width, a, b = GRID[i]
                assert (
                    scale,
                    width,
                    0.003 * a,
                    0.01 * b,
                    0 if arm == "full" else 256,
                ) == (d["scale"], d["width"], d["lr_p1"], d["lr_p2"], d["samples"])
                result = load(f / "nominal.json")
                assert (
                    result["valid"]
                    and result["sep"] > 0
                    and result["gradient_inf"] < 1e-7
                )
                np.testing.assert_allclose(
                    result["pair"], last["pair"], atol=1e-9, rtol=1e-10
                )
                assert replay[key]["count"] == 2 * len(rows)
                for r in rows:
                    assert r["min_separation"] > 0
                    assert r["lower"] == max(r["unrestricted"], r["box"]) - UPPER
                d.update(table=result, replay=replay[key], config=i)
            docs[key] = d
        (out / f"{phase}.json").write_text(
            json.dumps(docs, indent=2, allow_nan=False) + "\n"
        )


def defaults(official, out, game):
    import numpy as np
    import torch

    from .landing_nominal import nominal, read

    torch.set_num_threads(1)
    g = read(game)
    data = {}
    out.mkdir(exist_ok=True, parents=True)
    for arm in ARMS:
        for seed in range(5):
            f = official / f"landing-{arm}-{seed}"
            d = load(f / "score.json")
            row = d["rows"][-1]
            assert d["scale"] == 14 and d["width"] == 32 and d["seed"] == seed
            w = read(f"{f}/{row['step']}.npz")
            table = nominal(g, w, d["scale"])
            assert table["valid"]
            np.testing.assert_allclose(
                table["pair"], row["pair"], atol=1e-9, rtol=1e-10
            )
            data[f.name] = {
                "table": table,
                "feedback_lower": row["lower"],
                "box_lower": load(f / "bounded.json")["lower"],
                "step": row["step"],
            }
    (out / "defaults.json").write_text(
        json.dumps(data, indent=2, allow_nan=False) + "\n"
    )


def report(out):
    screen = load(out / "screen.json")
    test = load(out / "test.json")
    lines = [
        "# Nominal landing sensitivity",
        "",
        "The P1 gap is the worst simultaneous response cost less the unrestricted game value. Each feedback entry is a feasible lower bound. Table entries use simultaneous quadratic elimination, displaying the upper endpoint rounded to nearest (interval width below 1e-8 before rounding).",
        "",
        "## Screening",
        "",
        "Means across seeds 10 and 11 after 512 updates. Rate factors multiply 0.003 for P1 and 0.01 for P2. Full enumerates 1,024 paths. Sample draws 256 per update.",
        "",
        "| ID | Scale | Width | P1 factor | P2 factor | Full feedback | Full table | Sample feedback | Sample table |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    def cell(d, t):
        return d["table"]["upper"] if t else d["rows"][-1]["lower"]

    def metric(a, i, t):
        return mean(cell(screen[f"{a}-{i}-{s}"], t) for s in SCREEN)

    for i, cfg in enumerate(GRID):
        lines.append(
            "| "
            + " | ".join(map(str, (i, *cfg)))
            + " | "
            + " | ".join(f"{metric(a, i, t):.5g}" for a in ARMS for t in (False, True))
            + " |"
        )
    lines += [
        "",
        "## Confirmation",
        "",
        "Each deployment selects its smallest screening mean independently. Smaller feedback bounds can also reflect weaker responses. Both deployments are scored at the same final weights for each selected setting. Entries are medians over seeds 20–24 after 20 optimizer seconds. The box column limits only the P2 deviation to ±14. Wins count seeds where the table upper endpoint falls below the feedback lower bound.",
        "",
        "| Solver | Selected by | ID | Steps | Feedback | Box | Table | Wins |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for a in ARMS:
        seen = set()
        for t in (False, True):
            i = min(range(len(GRID)), key=lambda j: metric(a, j, t))
            if i in seen:
                continue
            seen.add(i)
            key = a + ("-table" if t else "")
            group = [test[f"{key}-{s}"] for s in TEST]
            assert all(d["config"] == i for d in group)
            steps = median(d["rows"][-1]["step"] for d in group)
            vals = [
                median(cell(d, False) for d in group),
                median(d["rows"][-1]["box_lower"] for d in group),
                median(cell(d, True) for d in group),
            ]
            wins = sum(cell(d, True) < cell(d, False) for d in group)
            lines.append(
                f"| {a} | {'table' if t else 'feedback'} | {i} | {steps} | "
                + " | ".join(f"{v:.6g}" for v in vals)
                + f" | {wins}/5 |"
            )
    lines += [
        "",
        "## Riccati command sensitivity",
        "",
        "We clipped the final P1 commands after fitting and kept the probabilities fixed. This measures sensitivity to clipping. The deployed policies were never optimized subject to these limits.",
        "",
        "| P1 limit | Minimum gap | Median gap | Maximum gap |",
        "|---|---:|---:|---:|",
    ]
    for cap in ["None", "3", "14", "64"]:
        vals = [test[f"tree-{s}"]["clipped"][cap]["upper"] for s in TEST]
        lines.append(
            f"| {cap} | {min(vals):.6g} | {median(vals):.6g} | {max(vals):.6g} |"
        )
    if (out / "defaults.json").exists():
        original = load(out / "defaults.json")
        lines += [
            "",
            "## Original landing fits",
            "",
            "These are the original seeds 0–4, each evaluated twice at the same final weights. Only the P1 deployment changes. See [paired records](defaults.json).",
            "",
            "| Solver | Median feedback lower bound | Median table gap | Table below feedback bound |",
            "|---|---:|---:|---:|",
        ]
        for arm in ARMS:
            group = [original[f"landing-{arm}-{s}"] for s in range(5)]
            feedback = median(x["feedback_lower"] for x in group)
            tab = median(x["table"]["upper"] for x in group)
            wins = sum(x["table"]["upper"] < x["feedback_lower"] for x in group)
            lines.append(f"| {arm} | {feedback:.6g} | {tab:.6g} | {wins}/5 |")
    checks = [
        d["replay"] for docs in [screen, test] for d in docs.values() if "replay" in d
    ]
    lines += [
        "",
        f"For screening and confirmation we replayed {sum(r['count'] for r in checks)} response costs with the upstream loss. Maximum absolute discrepancy was {max(r['max_error'] for r in checks):.3g}.",
        "",
        "[Protocol and commands](../../../docs/cams-comparison.md) · [Screen records](screen.json) · [Confirmation records](test.json)",
        "",
    ]
    (out / "README.md").write_text("\n".join(lines))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--collect", type=Path)
    p.add_argument("--game", type=Path)
    p.add_argument("--official", type=Path)
    args = p.parse_args()
    if args.collect:
        if not args.game:
            p.error("--collect requires --game")
        collect(args.collect, args.out, args.game)
    if args.official:
        if not args.game:
            p.error("--official requires --game")
        defaults(args.official, args.out, args.game)
    report(args.out)
