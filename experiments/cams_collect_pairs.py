"""Collect both solvers' timed policies without relying on the paper's trained weights."""

import hashlib
import json
import shutil

import numpy as np
import torch

from .cams_riccati import ROOT, evaluate
from .landing_neural_certificate import generate as generate_certificate


def cams_record(folder, trial, endpoint, atoms=2):
    run = json.loads((folder / "dual.json").read_text())
    for key in ("game", "seed", "scale", "samples"):
        if run[key] != trial[key]:
            raise ValueError(f"Mismatched {key} for {folder.name}")
    rows = json.loads((folder / "scored.json").read_text())
    if [r["target"] for r in rows] != [0, 0, 0.1, 0.5, 1, 2, 5, 10, 15, 20]:
        raise ValueError(f"Missing paired checkpoint for {folder.name}")
    for j, row in enumerate(rows):
        pr = trial["rows"][0 if j == 0 else -1]
        dr = run["rows"][max(j - 1, 0)]
        if (row["primal_step"], row["dual_step"], row["dual_s"]) != (
            pr["step"],
            dr["step"],
            dr["time"],
        ):
            raise ValueError(f"Unmatched checkpoint for {folder.name}")
        if abs(row["p2_deviation_estimate"] + row["J_estimate"] - pr["B"]) > 1e-10:
            raise ValueError(f"Stale response score for {folder.name}")
    if run.get("atoms", 3) != atoms:
        raise ValueError("Incorrect CAMS-MPC dual width")
    with np.load(folder / "dual-20.npz") as weights:
        if weights["dual/root_mu"].shape[0] != atoms:
            raise ValueError("Checkpoint width mismatch")
    shutil.copyfile(folder / "dual-20.npz", endpoint)
    return {
        "atoms": atoms,
        "seed": trial["seed"],
        "step": pr["step"],
        "dual_step": dr["step"],
        "primal_sha256": pr["checkpoint_sha256"],
        "dual_sha256": hashlib.sha256(endpoint.read_bytes()).hexdigest(),
        "rows": rows,
        "setup": run["setup"],
        "initial_coordinates": json.loads((folder / "start.json").read_text()),
        "pair_lower": rows[-1]["exploitability_lower"],
    }


def collect_pairs(root, output, traces):
    torch.set_num_threads(1)
    cams, original, ours = {}, {}, {}
    for name in ("endpoints", "dual", "dual-three", "riccati"):
        (output / name).mkdir(exist_ok=True)
    for tag, trials in traces.items():
        for trial in trials:
            seed, game = trial["seed"], trial["game"]
            name = f"{tag}-{seed}"
            folder = root / "official" / name
            endpoint = output / "endpoints" / f"{name}.npz"
            shutil.copyfile(folder / f"{trial['rows'][-1]['step']}.npz", endpoint)
            if not tag.endswith("-tree"):
                rec = cams_record(
                    root / "dual" / name, trial, output / "dual" / endpoint.name
                )
                cams.setdefault(tag, []).append(rec)
                old = cams_record(
                    root / "dual-three" / name,
                    trial,
                    output / "dual-three" / endpoint.name,
                    3,
                )
                if rec["initial_coordinates"] != old["initial_coordinates"]:
                    raise ValueError(
                        "The support comparison must use the same initial coordinates"
                    )
                original.setdefault(tag, []).append(old)
                continue
            shutil.copyfile(folder / "0.npz", output / "riccati" / f"{game}-{seed}.npz")
            if game == "landing":
                src = root / "landing-dual" / str(seed)
                dest = output / "riccati" / str(seed)
                dest.mkdir(exist_ok=True)
                with (
                    np.load(src / "landing.npz") as fresh,
                    np.load(ROOT / "one/landing.npz") as expected,
                ):
                    for key in expected.files:
                        np.testing.assert_allclose(
                            fresh[key], expected[key], atol=1e-11, rtol=1e-11
                        )
                for file in ("landing-net.npz", "landing-audit.npz", "train.json"):
                    shutil.copyfile(src / file, dest / file)
                generate_certificate(seed, folder=dest)
        if tag.endswith("-tree"):
            ours[tag] = evaluate(game, trials, base=output)
    for file, data in (
        ("riccati.json", ours),
        ("dual.json", cams),
        ("dual-three.json", original),
    ):
        (output / file).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
