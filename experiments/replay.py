"""Recompute Figure 1d, Figure 7 and the neural rows of Table 1 from saved policies."""

import argparse
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from shutil import copyfile

import numpy as np
import torch

from .hexner_pair import best_response, hexner, probabilities, score_pairs

DATA = Path(__file__).resolve().parents[1] / "results/simultaneous"


def compare_rows(actual, expected, name):
    """Match by checkpoint, rejecting missing, repeated and nonfinite entries."""
    def index(rows):
        result = {}
        for row in rows:
            key = (row["step"], row.get("seed"))
            if key in result:
                raise ValueError(f"{name}: duplicate checkpoint {key}")
            result[key] = row
        return result

    fresh, stored = index(actual), index(expected)
    if not stored or fresh.keys() != stored.keys():
        raise ValueError(f"{name}: checkpoint mismatch")
    for key, row in fresh.items():
        ref = stored[key]
        if row.keys() != ref.keys():
            raise ValueError(f"{name}: field mismatch at {key}")
        for field, value in row.items():
            if not math.isfinite(value) or not math.isclose(
                value, ref[field], rel_tol=1e-11, abs_tol=1e-11
            ):
                raise ValueError(f"{name} {key} {field}: got {value}, expected {ref[field]}")
    print(f"{name}: verified {len(fresh)} paired records")


@torch.no_grad()
def check_hexner():
    folder = DATA / "hexner"
    scores = json.loads((DATA / "p1/traces.json").read_text())["hexner"]
    paired = json.loads((folder / "paired-initialization.json").read_text())
    g = hexner(10)
    x, p = g.default_initial_state(), g.default_prior()
    if scores["seeds"] != list(range(5)) or paired["seed"] != 0:
        raise ValueError("Unexpected Hexner seed set")
    steps = list(range(0, 2001, 25))
    np.testing.assert_array_equal(scores["update"], steps)
    np.testing.assert_array_equal(scores["initial"], x)
    np.testing.assert_array_equal(scores["prior"], p)
    for seed, expected in zip(scores["seeds"], scores["br_p2"], strict=True):
        with np.load(folder / f"p1-{seed}.npz", allow_pickle=False) as ck:
            np.testing.assert_array_equal(ck["update"], steps)
            trees = dict(zip(steps, ck["logits"], strict=True))
        actual = [
            best_response(g, probabilities(torch.from_numpy(z), 10), x, p, 1e-3).value
            for z in trees.values()
        ]
        np.testing.assert_allclose(actual, expected, atol=1e-11, rtol=0, equal_nan=False)
        if seed == paired["seed"]:
            paired_trees = trees
            recorded = dict(zip(steps, actual, strict=True))
    print(f"Hexner: verified {len(steps) * len(scores['seeds'])} P1 response costs")

    with np.load(folder / "p2-0.npz", allow_pickle=False) as ck:
        np.testing.assert_array_equal(ck["update"], np.arange(0, 1501, 100))
        states = {key: torch.from_numpy(ck[key]) for key in ck.files if key != "update"}

    def load_actor(step):
        return {key: weights[step // 100] for key, weights in states.items()}

    result = score_pairs(g, x, p, paired["seed"], paired_trees, recorded, load_actor)
    for field in ("seed", "x", "prior", "value"):
        np.testing.assert_allclose(result[field], paired[field], atol=1e-12, rtol=0)
    compare_rows(result["rows"], paired["rows"], "Hexner")


def check_neural():
    from .one_pair import evaluate

    with TemporaryDirectory() as tmp:
        for path in (DATA / "one").glob("*.npz"):
            copyfile(path, Path(tmp) / path.name)
        for game in ("cartpole", "landing", "flight-landing"):
            evaluate(Path(tmp), game, check=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hexner-only", action="store_true")
    args = parser.parse_args()
    check_hexner()
    if not args.hexner_only:
        check_neural()
