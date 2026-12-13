"""Validate and summarize P1-only training traces against simultaneous responses."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from oslqg_bench.lq.primal_response import best_response

from .drone_landing import DroneLanding
from .landing_pair import verify
from .lq_audit import hexner
from .p1_common import NAMES
from .p1_homing import probabilities


def replay_homing(game, trace, directory):
    """Verify every saved signaling tree against the original unbounded game."""
    x, p, k = game.default_initial_state(), game.default_prior(), game.cfg.K
    with np.load(directory / "checkpoints.npz") as ck:
        for j, a, row in zip(ck["update"], ck["logits"], trace["rows"], strict=True):
            if j != row["update"]:
                raise ValueError("Mismatched checkpoint")
            alpha = probabilities(torch.from_numpy(a), k)
            result = best_response(game, alpha, x, p, trace["separation"])
            np.testing.assert_allclose(
                [result.primal, result.value],
                [row["primal"], row["br_p2"]],
                atol=2e-12,
                rtol=0,
            )


def report(root):
    torch.set_num_threads(1)
    landing = verify()
    doc = {}
    for name in ["hexner", "landing", *NAMES]:
        traces = []
        game = {"hexner": lambda: hexner(10), "landing": DroneLanding}.get(name)
        for seed in range(5):
            folder = root / f"{name}-{seed}"
            record = json.loads((folder / "trace.json").read_text())
            if (
                record["game"] != name
                or record["seed"] != seed
                or record["separation"] != 0.001
            ):
                raise ValueError(f"Unexpected trace at {folder}")
            if game:
                replay_homing(game(), record, folder)
            traces.append(record)
        if name == "hexner":
            lo = hi = -2880 / 6413
        elif name == "landing":
            lo, hi = landing["lower"], landing["upper"]
        else:
            lo = traces[0]["lower"]
            hi = None
            if any(r["lower"] != lo for r in traces):
                raise ValueError("Inconsistent lower bounds")
        iters = [r["update"] for r in traces[0]["rows"]]
        if iters != (list(range(0, 2001, 25)) if game else list(range(301))):
            raise ValueError("Unexpected training schedule")
        for t in traces:
            if [r["update"] for r in t["rows"]] != iters:
                raise ValueError("Inconsistent training schedules")

        def field(key, traces=traces):
            return np.array([[r[key] for r in t["rows"]] for t in traces])

        B = field("br_p2")
        if not np.isfinite(B).all() or B.min() < lo - 1e-10:
            raise ArithmeticError("Invalid response trace")
        gaps = B - lo
        entry = {
            "horizon": traces[0]["horizon"],
            "tau": traces[0]["tau"],
            "initial": game().default_initial_state().tolist()
            if game
            else traces[0]["initial"],
            "prior": [0.5, 0.5] if game else traces[0]["prior"],
            "value_lower": lo,
            "value_upper": hi,
            "seeds": list(range(5)),
            "metric": "exact_gap" if name == "hexner" else "gap_upper",
            "update": iters,
            "br_p2": B.tolist(),
            "primal": field("primal").tolist(),
            "grad_inf": field("grad_inf").tolist(),
            "train_seconds": [r["train_s"] for r in traces],
            "wall_seconds": [r["wall_s"] for r in traces],
            "process_peak_rss_bytes": [r["process_peak_rss_bytes"] for r in traces],
        }
        if not game:
            entry["held_out_gap_upper"] = [
                [r["gap_upper"] for r in t["held_out"]] for t in traces
            ]
            entry["test_seed"] = traces[0]["test_seed"]
        doc[name] = entry
        print(
            name,
            "initial mean, final min/mean/max",
            gaps[:, 0].mean(),
            gaps[:, -1].min(),
            gaps[:, -1].mean(),
            gaps[:, -1].max(),
            flush=True,
        )
    return doc


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    results = report(args.root)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(results, allow_nan=False, indent=2) + "\n")
