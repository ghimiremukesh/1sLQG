"""Rescore the same P1 strategies under the two observation rules.

The original Riccati policies were trained in the ordered primal game.
Both costs use best responses to those frozen policies. Neither response
is the independently trained P2 strategy used in the paired comparison.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from oslqg_bench.lq.primal_response import _encoded_offsets

from .landing_disclosure import primal_floors
from .landing_match import (
    LOWER,
    UPPER,
    DroneLanding,
    direct,
    fixed_tree,
    initial_logits,
    ordered_controls,
    probabilities,
    score,
)
from .landing_pair import ordered_floor, read, upper

FOLDER = Path(__file__).resolve().parents[1] / "results/simultaneous/landing-match"


@torch.no_grad()
def evaluate(z, commands=None):
    """Recompute both worst costs with the same encoded P1 accelerations."""
    g = DroneLanding()
    p, x = g.default_prior(), g.default_initial_state()
    a = probabilities(z, g.cfg.K)
    result = score(g, z, commands)
    _, _, ordered = fixed_tree(g, a, p)
    if commands is None:
        result["nominal"] = float(ordered.value_at_root(x))
    else:
        if commands.shape != (1023, 2, 6):
            raise ValueError("Expected an edge table for both players")
        for k in range(g.cfg.K):
            ordered.K_u[k].zero_()
            ordered.kappa_u[k] = commands[2**k - 1 : 2 ** (k + 1) - 1, :, :3]
    # Tracking is separable. Encoding P1 cannot affect the posterior given
    # the label, the opponent's dynamics or the cost of its own trajectory.
    # Thus the nominal P2 command per edge remains an ordered best response.
    original = ordered_controls(g, ordered)
    ordered.kappa_u[:] = _encoded_offsets(g, ordered, x, 1e-3)
    encoded = ordered_controls(g, ordered)
    torch.testing.assert_close(original[..., 3:], encoded[..., 3:], rtol=0, atol=1e-12)
    if not ((encoded[:, 0, :3] - encoded[:, 1, :3]).norm(dim=-1) > 1e-3).all():
        raise ValueError("The encoded actions are not distinguishable")
    result["ordered"] = float(direct(g, z, encoded))
    if commands is None and not -1e-9 <= result["ordered"] - result["nominal"] <= 4e-5:
        raise ValueError("Check the cost of encoding")
    likelihood = z[0].softmax(-1)
    result["error"] = float(0.5 * likelihood.min(0).values.sum())
    result["site2"] = sorted((likelihood[1] / likelihood.sum(0)).tolist())
    return result


def checkpoint(stem, tag, step):
    """Read a released endpoint or select it by update from a fresh run."""
    snapshot = stem.with_name(f"{stem.name}-{tag}.npz")
    if snapshot.is_file():
        with np.load(snapshot, allow_pickle=False) as data:
            if int(data["step"]) != step:
                raise ValueError("Saved landing checkpoint is at a different update")
            return [
                torch.from_numpy(data[k]) for k in ("param0", "param1") if k in data
            ]
    with np.load(stem.with_suffix(".npz"), allow_pickle=False) as data:
        j = np.flatnonzero(data["steps"] == step).item()
        return [torch.from_numpy(data[k][j]) for k in ("param0", "param1") if k in data]


def endpoint(root, seed, arm="riccati", group="full", tag="2000"):
    """Check the recorded policy, its initialization and both objective values."""
    from .landing_report import load

    stem = root / group / f"{arm}-{seed}"
    manifest, rows = load(root, group, arm, seed)
    if manifest["limits"][-1] != 20 or tag not in ("20s", "2000"):
        raise ValueError("Unexpected landing budget")
    step = 2000 if tag == "2000" else manifest["milestones"][-1]
    row = rows[step]
    if tag == "20s" and row["seconds"] < 20:
        raise ValueError("Timing marker precedes the budget")
    args = checkpoint(stem, tag, step)
    if len(args) != (2 if arm == "joint" else 1):
        raise ValueError("Wrong number of parameter arrays")
    z = args[0]
    result = evaluate(*args)
    np.testing.assert_allclose(result["B"], row["B"], atol=1e-10, rtol=0)
    np.testing.assert_allclose(
        z[0].softmax(-1).numpy(), row["opening"], atol=1e-12, rtol=0
    )
    game = DroneLanding()
    z0 = initial_logits(game, seed, False)
    table = None
    if arm == "joint":
        _, _, solution = fixed_tree(
            game, probabilities(z0, game.cfg.K), game.default_prior()
        )
        table = ordered_controls(game, solution)
    init = score(game, z0, table)
    np.testing.assert_allclose(init["B"], rows[0]["B"], atol=1e-10, rtol=0)
    return z, result


def grid(root=FOLDER):
    """Recompute the learning-rate sensitivity without using P2's trained commands."""
    from .landing_report import ARMS

    for group, arm in ARMS:
        rate = 0.03 if group == "full" else float(group.removeprefix("rate-"))
        for tag in ("2000", "20s"):
            rows = [endpoint(root, seed, arm, group, tag)[1] for seed in range(5)]
            costs = [r["ordered"] for r in rows]
            gaps = [r["gap_upper"] for r in rows]
            yield {
                "method": arm,
                "command_lr": rate if arm == "joint" else None,
                "budget": tag,
                "mean_primal": float(np.mean(costs)),
                "mean_gap": float(np.mean(gaps)),
                "range": [min(gaps), max(gaps)],
            }


def compare(root=FOLDER):
    """Return mean costs for each ordering and the independent reference policy."""
    mass, plans, *_ = read()
    ref = float(upper(mass, plans))
    out = {
        "reference": {
            "ordered": float(upper(mass, plans, observe_current=True)),
            "B": ref,
        }
    }
    if not LOWER < ref <= UPPER:
        raise ArithmeticError("Check the simultaneous reference")
    rows = [endpoint(root, i)[1] for i in range(5)]
    out["riccati"] = {
        k: np.mean([r[k] for r in rows], axis=0).tolist() for k in rows[0]
    }
    out["worst_ordered"] = max(r["ordered"] for r in rows)
    out["worst_deployed"] = max(r["B"] for r in rows)
    out["best_primal_date"] = float(min(primal_floors()))
    out["ordered_floor"] = float(ordered_floor())
    if not 0 < out["riccati"]["ordered"] - out["ordered_floor"] < 0.000044:
        raise ValueError("Check the ordered optimization residual")
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=FOLDER)
    parser.add_argument(
        "--grid", action="store_true", help="Include all joint Adam steps"
    )
    args = parser.parse_args()
    torch.set_num_threads(1)
    result = compare(args.folder)
    if args.grid:
        result["sensitivity"] = list(grid(args.folder))
    print(json.dumps(result, indent=2, allow_nan=False))
