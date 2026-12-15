"""Evaluate neural P1 using two independent simultaneous P2 deviation searches."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

from .cams_score import enumerate_cost, read, score, search
from .cams_witness import bounded
from .landing_sweep import ARMS, GRID, SCREEN, TEST


def measure(folder, games, screen):
    doc = json.loads((folder / "train.json").read_text())
    if "scale" not in doc:
        score(folder, games)
        return
    g = read(games / "landing.npz")
    scale = doc["scale"]
    if not screen:
        from .landing_nominal import evaluate

        evaluate(folder, g)
    records = []
    for row in doc["rows"][-1:] if screen else doc["rows"]:
        step = row["step"]
        checkpoint = folder / f"{step}.npz"
        weights = read(checkpoint)
        raw, witness = search(g, weights, scale)
        boxed, plan = bounded(g, weights, scale, witness, cap=14.0)
        b, _, dist = enumerate_cost(g, weights, scale, plan, True)
        np.testing.assert_allclose(b, boxed, atol=1e-9, rtol=0)
        mult = torch.cat([plan.new_full((2**k, 1), np.sqrt(2**k)) for k in range(10)])
        if (plan * mult).abs().max() > 14.0 + 1e-10 or dist <= 0:
            raise ArithmeticError("Infeasible bounded response")
        if step == 0 and doc["samples"] == 0:
            np.testing.assert_allclose(
                raw["pair"], doc["initial"], atol=1e-8, rtol=1e-9
            )
        np.save(folder / f"unrestricted-{step}.npy", witness.numpy())
        np.save(folder / f"box-{step}.npy", plan.numpy())
        hi = g["hi"].item()
        records.append(
            dict(
                **row,
                sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                pair=raw["pair"],
                unrestricted=raw["B"],
                max_component=raw["max_control"],
                box=b,
                box_lower=b - hi,
                lower=max(raw["B"], b) - hi,
                min_separation=min(dist, raw["sep"]),
            )
        )
    doc["rows"] = records
    (folder / "score.json").write_text(
        json.dumps(doc, allow_nan=False, indent=2) + "\n"
    )
    print(folder.name, records[-1]["lower"], records[-1]["box_lower"], flush=True)


def select(root):
    winners = {}
    for arm in ARMS:
        bounds = []
        for i, (scale, width, a, b) in enumerate(GRID):
            vals = []
            for seed in SCREEN:
                d = json.loads(
                    (root / "screen" / f"{arm}-{i}-{seed}" / "score.json").read_text()
                )
                assert (
                    d["seed"],
                    d["width"],
                    d["scale"],
                    d["lr_p1"],
                    d["lr_p2"],
                    d["samples"],
                ) == (
                    seed,
                    width,
                    scale,
                    0.003 * a,
                    0.01 * b,
                    0 if arm == "full" else 256,
                )
                assert d["rows"][-1]["step"] == 512
                vals.append(d["rows"][-1]["lower"])
            bounds.append(np.mean(vals))
        winners[arm] = int(np.argmin(bounds))
    choice = root / "selection.json"
    if choice.exists():
        if json.loads(choice.read_text()) != winners:
            raise ValueError("Selection changed")
    else:
        choice.write_text(json.dumps(winners, indent=2) + "\n")
    return winners


def process(root, games, phase, follow):
    screen = phase == "screen"
    names = (
        [f"{a}-{i}-{s}" for i in range(len(GRID)) for s in SCREEN for a in ARMS]
        if screen
        else [f"{a}-{s}" for s in TEST for a in (*ARMS, "tree")]
    )
    if not screen:
        table = json.loads((root / "table-selection.json").read_text())
        chosen = json.loads((root / "selection.json").read_text())
        names.extend(
            f"{a}-table-{s}" for a in ARMS if table[a] != chosen[a] for s in TEST
        )
    while True:
        done = 0
        for name in names:
            f = root / phase / name
            if (f / "score.json").is_file():
                done += 1
            elif (f / "train.json").is_file():
                measure(f, games, screen)
                done += 1
        if done == len(names):
            if screen:
                print(select(root))
            return
        if not follow:
            raise RuntimeError(f"{done}/{len(names)} complete")
        time.sleep(3)


if __name__ == "__main__":
    torch.set_num_threads(1)
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("games", type=Path)
    p.add_argument("phase", choices=("screen", "test"))
    p.add_argument("--follow", action="store_true")
    args = p.parse_args()
    process(**vars(args))
