"""Collect and independently replay the delayed-feedback TwoArmLift comparison."""

import argparse
import json
import tempfile
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch

from oslqg_bench.lq.security import HistoryPolicy, SequenceGame

from .cams_dual_score import audit, complete_information
from .cams_dual_start import initial
from .cams_inputs import ROOT, export
from .cams_score import prefix_floor, read, sample_cost
from .fit_security import problem

BASE = ROOT / "cams-lq"
TARGETS = [0, 0, 0.1, 0.5, 1, 2, 5, 10, 15, 20]


def curvature(game, x):
    """Verify strict negative V curvature after U_k = W_k - V_{k-1}.

    Hold W fixed to compute this matrix. Even when W adapts to V, bounded W
    makes all mixed terms at most linear in the norm of V, uniformly in W.
    """
    seq = SequenceGame.condense(game, x)
    assert seq.du == seq.dv
    n = seq.steps * seq.du
    D = -np.eye(n, k=-seq.du)
    M = np.vstack([D, np.eye(n), np.zeros((1, n))])
    vv = M.T @ seq.matrix @ M
    np.linalg.cholesky(-vv)
    return np.linalg.eigvalsh(vv).max(axis=1)


def copy_weights(source, path):
    with np.load(source) as f:
        np.savez_compressed(path, **f)
    return sha256(path.read_bytes()).hexdigest()


def collect(work, out):
    """Keep both endpoints and the full trace. Store only deterministic bounds."""
    out.mkdir(parents=True, exist_ok=True)
    records = []
    for seed in range(5):
        name = f"manipulation-sample-{seed}"
        a, b = work / "official" / name, work / "dual" / name
        pr = json.loads((a / "score.json").read_text())
        du = json.loads((b / "dual.json").read_text())
        rows = json.loads((b / "scored.json").read_text())
        for run in (pr, du):
            assert (run["seed"], run["samples"], run["game"], run["scale"]) == (
                seed,
                256,
                "manipulation",
                3,
            )
            assert run["rows"][-1]["time"] >= 20
        assert du["delayed"] and du["atoms"] == 2
        assert [r["target"] for r in rows] == TARGETS
        for j, row in enumerate(rows):
            p, d = pr["rows"][-1 if j else 0], du["rows"][max(0, j - 1)]
            assert row["primal_step"] == p["step"] and row["dual_step"] == d["step"]
            assert (
                abs(
                    row["B_lower"]
                    - p["prefix_lower"]
                    - float(read(work / "games/manipulation.npz")["hi"])
                )
                < 1e-10
            )
            row["B_estimate"], row["B_se"] = p["B"], p["se"]
            tail = row.pop("tail")
            row["L_estimate"], row["L_se"] = tail["L_empirical"], tail["L_se"]
        for j in (0, -1):
            row = rows[j]
            key = f"{seed}-{row['target']}.npz"
            row["primal_sha256"] = copy_weights(
                a / f"{row['primal_step']}.npz", out / f"p1-{key}"
            )
            row["dual_sha256"] = copy_weights(
                b / f"dual-{row['target']}.npz", out / f"p2-{key}"
            )
        # Dual step zero was initialized for the trained primal. At joint
        # initialization use the coordinates of the untrained primal instead.
        records.append(
            {
                "seed": seed,
                "atoms": 2,
                "primal_setup": pr["setup"],
                "dual_setup": du["setup"],
                "coordinates": json.loads((b / "start.json").read_text()),
                "rows": rows,
            }
        )
    (out / "records.json").write_text(
        json.dumps(records, allow_nan=False, indent=2) + "\n"
    )


@torch.no_grad()
def verify(folder):
    with tempfile.TemporaryDirectory() as temp:
        export(Path(temp))
        g = read(Path(temp) / "manipulation.npz")
    game = problem("manipulation")[0]
    eigen = curvature(game, g["x"].numpy())
    print("Largest eigenvalue by type", eigen)
    with np.load(BASE / "manipulation.npz") as data:
        policy = HistoryPolicy(data["offset"], data["gain"])
    records = json.loads((folder / "records.json").read_text())
    assert [r["seed"] for r in records] == list(range(5))
    steps = [complete_information(g, i) for i in (0, 1)]
    for seed, run in enumerate(records):
        assert [r["target"] for r in run["rows"]] == TARGETS
        for j in (0, 9):
            row = run["rows"][j]
            key = f"{seed}-{row['target']}.npz"
            a, b = folder / f"p1-{key}", folder / f"p2-{key}"
            assert sha256(a.read_bytes()).hexdigest() == row["primal_sha256"]
            assert sha256(b.read_bytes()).hexdigest() == row["dual_sha256"]
            w, d = read(a), read(b)
            assert w["a/delayed"].item() and d["dual/root_mu"].shape[0] == 2
            z = initial(g, w, 3, seed)
            torch.testing.assert_close(z, z.new_tensor(run["coordinates"][int(j > 0)]))
            torch.testing.assert_close(d["phat"], z.new_tensor(run["coordinates"][1]))
            d["phat"] = z
            pr = sample_cost(g, w, 3, policy, 70000 + seed, game)
            pr["lower"] = pr["prefix_lower"] = prefix_floor(
                g, w, 3, policy, game
            ) - float(g["hi"])
            result = audit(g, w, d, 3, 97000 + seed * 100 + j, pr, steps, 8192)
            tail = result.pop("tail")
            result.update(
                B_estimate=pr["B"],
                B_se=pr["se"],
                L_estimate=tail["L_empirical"],
                L_se=tail["L_se"],
            )
            for field, value in result.items():
                np.testing.assert_allclose(
                    value, row[field], atol=1e-9, rtol=1e-7, err_msg=field
                )
    for j in (0, 1, 9):
        for field in (
            "primal_step",
            "dual_step",
            "delta1_estimate",
            "delta2_estimate",
            "nashconv_estimate",
            "exploitability_estimate",
            "exploitability_lower",
        ):
            values = [r["rows"][j][field] for r in records]
            print(
                j,
                field,
                "mean",
                np.mean(values),
                "median",
                np.median(values),
                "min",
                min(values),
            )


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collect", type=Path)
    parser.add_argument("--folder", type=Path, default=BASE / "delayed")
    args = parser.parse_args()
    if args.collect:
        collect(args.collect, args.folder)
    verify(args.folder)
