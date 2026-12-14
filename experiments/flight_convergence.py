"""Audit frozen ordered training objectives. No original-game gap is inferred.

Use multiple panel directories for results computed on different workers.
Every seed, step, reset and prior is required. Duplicate cases must agree.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from oslqg_bench.rollout import scenario

from .flight_panel import load
from .landing_full import state

CASES = tuple((i, p) for i in range(930001, 930005) for p in (0.25, 0.5, 0.75))


def training_resets(seeds, stop):
    for seed in seeds:
        for k in range(stop):
            rng = np.random.default_rng([seed, k, 9807])
            for _ in range(2):
                yield int(rng.integers(2**31))
                rng.choice([0.25, 0.5, 0.75])


def read(panels, method, seed, step, case, digest, numel):
    i, p = case
    key = f"{method}-{seed}-{step}-{i}-{int(p * 100)}.pt"
    paths = [d / key for d in panels if (d / key).is_file()]
    if not paths:
        raise FileNotFoundError(key)
    expected = (method, seed, step, i, scenario(i)[0], p)
    results = []
    for path in paths:
        data = torch.load(path, map_location="cpu", weights_only=True)
        row, g = data["row"], data["gradient"]
        got = tuple(
            row[k] for k in ("method", "seed", "step", "scenario", "reset", "prior")
        )
        if got != expected or data["sha256"] != digest:
            raise ValueError(f"Mismatched record {path}")
        if (
            g.shape != (numel,)
            or g.dtype != torch.float64
            or not torch.isfinite(g).all()
        ):
            raise ValueError(f"Invalid gradient {path}")
        if not (
            np.isfinite(row["cost"])
            and 0 <= row["binding_or_exceeded"] <= 1 + 1e-12
            and row["seconds"] > 0
            and np.isfinite(row["seconds"])
            and 0 <= row["residual"] < np.inf
        ):
            raise ValueError(f"Invalid diagnostics {path}")
        if method == "native" and not (
            0 < row["margin"] < np.inf
            and 0 <= row["state_error"] <= 1e-10
            and 0 <= row["path_error"] <= 1e-10
        ):
            raise ValueError(f"Invalid native record {path}")
        if results:
            np.testing.assert_allclose(
                results[0][0]["cost"], row["cost"], rtol=0, atol=1e-10
            )
            torch.testing.assert_close(results[0][1], g, rtol=1e-8, atol=1e-10)
        results.append((row, g))
    return results[0]


@torch.no_grad()
def audit(folder, panels, method, seeds, steps):
    if (
        not seeds
        or not steps
        or len(set(seeds)) != len(seeds)
        or steps != sorted(set(steps))
    ):
        raise ValueError("Expected distinct seeds and increasing checkpoints")
    resets = {scenario(i)[0] for i, _ in CASES}
    if len(resets) != 4 or not resets.isdisjoint(training_resets(seeds, max(steps))):
        raise ValueError("Validation resets overlap")
    previous = {}
    for k in steps:
        summaries = []
        for s in seeds:
            signals, model, digest = load(folder, method, s, k)
            numel = sum(v.numel() for v in model.parameters())
            records = [read(panels, method, s, k, c, digest, numel) for c in CASES]
            rows, gradients = zip(*records, strict=True)
            grads = torch.stack(gradients)
            costs = np.array([r["cost"] for r in rows])
            x = torch.stack([state(r["reset"]) for r in rows])
            priors = torch.tensor([[p, 1 - p] for _, p in CASES], dtype=x.dtype)
            masses = torch.stack(
                [
                    signals.masses(z, p)
                    for z, p in zip(model(x, priors), priors, strict=True)
                ]
            )
            torch.testing.assert_close(masses.sum(1), priors, rtol=0, atol=1e-12)
            # With binary types, the total mass of the less likely type on
            # each path is the minimum classification error at the final move.
            error = masses.min(2).values.sum(1)
            row = {
                "seed": s,
                "cost": float(costs.mean()),
                "mean_grad_norm": grads.mean(0).norm().item(),
                "rms_grad": grads.square().sum(1).mean().sqrt().item(),
                "terminal_type_error": error.mean().item(),
                "binding_or_exceeded": float(
                    np.mean([r["binding_or_exceeded"] for r in rows])
                ),
                "max_residual": max(r["residual"] for r in rows),
            }
            if method == "native":
                row.update(
                    min_margin=min(r["margin"] for r in rows),
                    max_replay_error=max(
                        max(r["state_error"], r["path_error"]) for r in rows
                    ),
                )
            if s in previous:
                old, law = previous[s]
                diff = costs - old
                tv = (masses - law).abs().sum((1, 2)) / 2
                row.update(
                    mean_change=float(diff.mean()),
                    improved=int((diff < 0).sum()),
                    max_abs_change=float(abs(diff).max()),
                    mean_law_tv=tv.mean().item(),
                )
            previous[s] = (costs, masses)
            summaries.append(row)
        yield {
            "method": method,
            "step": k,
            "observations": len(seeds) * len(CASES),
            "mean_cost": float(np.mean([r["cost"] for r in summaries])),
            "mean_seed_gradient_norm": float(
                np.mean([r["mean_grad_norm"] for r in summaries])
            ),
            "seeds": summaries,
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("method", choices=["lq", "box", "native"])
    parser.add_argument("panels", type=Path, nargs="+")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(5)))
    parser.add_argument("--steps", type=int, nargs="+", default=[0, 50, 100, 150, 200])
    args = parser.parse_args()
    torch.set_num_threads(1)
    for row in audit(args.folder, args.panels, args.method, args.seeds, args.steps):
        print(json.dumps(row, allow_nan=False), flush=True)
