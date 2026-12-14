"""Audit the complete matched response panels before any aggregation.

Rows share trained networks across scenarios and priors. Only seed
means enter the descriptive paired interval, conditional on these scenes.
No within-panel resampling can support inference to a reset population.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.stats import t

from oslqg_bench.rollout import scenario

from .flight_compare import PANEL


def verify(folder, checkpoints, game, method, step):
    records = []
    seen = {}
    for i, (seed, s, p) in enumerate(PANEL):
        path = folder / f"{method}-{i}.npz"
        with np.load(path, allow_pickle=False) as f:
            row = json.loads(f["meta"].item())
            if seed not in seen:
                ck = checkpoints / f"step-{seed}-{step}.pt"
                seen[seed] = hashlib.sha256(ck.read_bytes()).hexdigest()
            expected = (seed, s, p, scenario(s)[0], step, seen[seed])
            if (
                tuple(
                    row[k]
                    for k in ("seed", "scenario", "prior", "reset", "step", "sha")
                )
                != expected
            ):
                raise ValueError(f"Checkpoint or panel mismatch in {path}")
            u, v = f["u"], f["v"]
            if any(
                a.ndim != 2 or not np.isfinite(a).all() or abs(a).max() > 1
                for a in (u, v)
            ):
                raise ArithmeticError(f"Invalid commands in {path}")
            if game == "manipulation":
                if (
                    method != "lq"
                    or row["index"] != i
                    or u.shape[1] != 4
                    or v.shape[1] != 4
                ):
                    raise ValueError(f"Unexpected lift metadata in {path}")
                import torch

                from oslqg_bench.tasks import make_task

                from .lift_native import lq_policy

                task = make_task(game)
                file = checkpoints / f"step-{seed}-{step}.pt"
                ck = torch.load(file, weights_only=True, map_location="cpu")
                with np.load(
                    checkpoints.parent.parent / "resets" / f"{s}.npz"
                ) as reset:
                    if int(reset["reset"]) != row["reset"]:
                        raise ValueError("Incorrect reset")
                    law = lq_policy(task, ck, reset["x"], [p, 1 - p], seed, step)
                if (len(u), len(v)) != (len(law.edges), len(law.parents)):
                    raise ValueError("Incomplete lift tree")
                state = f["states"]
                if state.shape != (len(u), 12) or not np.isfinite(state).all():
                    raise ValueError("Invalid trajectory")
                ids = np.array(
                    [
                        [law.edges[h[: k + 1]] for k in range(task.steps)]
                        for h in law.paths
                    ]
                )
                parents = np.array(
                    [[law.index[h[:k]] for k in range(task.steps)] for h in law.paths]
                )
                X = state[ids[:, -1]]

                def cost(k, a=u[ids], b=v[parents], task=task, X=X):
                    stage = (
                        task.dt
                        * 0.5
                        * (
                            (a @ task.R[k] * a).sum((1, 2))
                            - (b @ task.S[k] * b).sum((1, 2))
                        )
                    )
                    return (
                        stage
                        + (0.5 * (X @ task.Q[k]) * X).sum(-1)
                        + X @ task.q[k]
                        + task.c[k]
                    )

                costs = np.stack([cost(k) for k in (0, 1)], 1)
                np.testing.assert_allclose(costs, f["costs"], atol=1e-12, rtol=0)
                scores = row["scores"]
                best = float(f["score"])
                np.testing.assert_allclose(
                    (costs * law.mass).sum(), best, atol=1e-12, rtol=0
                )
                if len(scores) != 13:
                    raise ValueError("Wrong lift response budget")
            else:
                if (
                    (row["game"], row["method"], row["budget"]) != (game, method, 12)
                    or u.shape[1] != 3
                    or v.shape[1] != 3
                ):
                    raise ValueError(f"Panel mismatch in {path}")
                rng = np.random.default_rng([551134, seed, s, int(p * 100)])
                np.testing.assert_array_equal(
                    f["initial"], rng.uniform(-0.03, 0.03, v.shape)
                )
                scores = [row["zero"]] + [r["cost"] for r in row["evaluations"]]
                best = row["score"]
                if not 2 <= len(scores) <= 13:
                    raise ValueError("Wrong flight response budget")
            if not np.isfinite(scores).all() or max(scores) != best:
                raise ValueError(f"Invalid response in {path}")
            records.append([scores[0], best])
    return np.asarray(records)


def summarize(a, b):
    if (
        a.shape != b.shape
        or a.shape != (len(PANEL), 2)
        or not np.isfinite([a, b]).all()
    ):
        raise ValueError("Two complete panels required")
    seeds = np.array([s for s, _, _ in PANEL])
    d = np.stack([(a - b)[seeds == s].mean(0) for s in np.unique(seeds)])
    mu = d.mean(0)
    half = t.ppf(0.975, len(d) - 1) * d.std(0, ddof=1) / np.sqrt(len(d))
    return {
        "lq_minus_native_by_seed": d.tolist(),
        "mean": mu.tolist(),
        "lower": (mu - half).tolist(),
        "upper": (mu + half).tolist(),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "game", choices=["flight-landing", "flight-bullet", "manipulation"]
    )
    parser.add_argument("folder", type=Path)
    parser.add_argument("checkpoints", type=Path)
    parser.add_argument("--native", nargs=2, type=Path)
    parser.add_argument("--step", type=int, default=200)
    args = parser.parse_args()
    a = verify(args.folder, args.checkpoints, args.game, "lq", args.step)
    data = {"game": args.game, "verified": len(a)}
    if args.native:
        b = verify(*args.native, args.game, "native", args.step)
        data.update(columns=["zero", "empirical response"], **summarize(a, b))
    print(json.dumps(data, allow_nan=False))
