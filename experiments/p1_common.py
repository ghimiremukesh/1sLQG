"""Reproduce full-horizon primal training and trace a frozen P1's simultaneous gap."""

import argparse
import json
import resource
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from oslqg_bench.experiment import restore
from oslqg_bench.full_horizon import FullHorizonPlanner, coefficients
from oslqg_bench.lq.amortized_security import CommonPolicy
from oslqg_bench.lq.primal_response import common_response
from oslqg_bench.lq.security import SequenceGame
from oslqg_bench.tasks import make_task

from .amortized_security import TEST, contexts
from .fit_security import problem

ROOT = Path(__file__).resolve().parents[1] / "results/simultaneous"
NAMES = ("navigation", "flight-bullet", "manipulation")


def reference(name, x, p):
    """Evaluate a previously saved feasible P2 solely for a numerical lower bound."""
    policy = CommonPolicy.load(ROOT / "amortized" / f"{name}.npz")(x, p).p2
    game, _, _ = problem(name)
    seq = SequenceGame.condense(game, x)
    return float(p @ seq.best_response(policy)[0])


def run(name, seed, output, archive=None):
    torch.set_num_threads(1)
    task = make_task(name)
    torch.manual_seed(seed)
    model = FullHorizonPlanner(task, task.steps, 64, "cpu")
    g = model.game
    data = coefficients(g, task.steps)
    doc = json.loads((ROOT / "simulators" / f"{name}.json").read_text())
    x = g.A.new_tensor(doc["initial"])
    p = g.A.new_tensor(doc["prior"])
    lower = reference(name, x.numpy(), p.numpy())
    np.testing.assert_allclose(lower, doc["rows"][-1]["br_p1"], rtol=0, atol=1e-10)
    opt = torch.optim.Adam(model.parameters(), lr=0.02)
    rows = []
    start = perf_counter()
    train = 0.0
    for j in range(301):
        t = perf_counter()
        opt.zero_grad(set_to_none=True)
        loss = model.training_loss()
        loss.backward()
        grad = max(a.grad.abs().max().item() for a in model.parameters())
        train += perf_counter() - t
        with torch.no_grad():
            s = model.strengths()
            B = common_response(g, s, x, p, data=data)
            if not np.isfinite([loss.item(), B, grad]).all() or B < lower - 1e-10:
                raise ArithmeticError(f"Invalid checkpoint at {j}")
            rows.append(
                {
                    "update": j,
                    "primal": model.value(x, p, s).item(),
                    "training_loss": loss.item(),
                    "grad_inf": grad,
                    "br_p2": B,
                    "gap_upper": B - lower,
                    "strengths": s.tolist(),
                }
            )
        if j < 300:
            t = perf_counter()
            opt.step()
            train += perf_counter() - t
    elapsed = perf_counter() - start
    if archive:
        ck, old = restore(archive, "cpu")
        assert ck["config"]["seed"] == seed and ck["config"]["task"] == name
        assert len(ck["updates"]) == 300
        for key, w in model.state_dict().items():
            torch.testing.assert_close(old.state_dict()[key], w, rtol=0, atol=1e-12)
        np.testing.assert_allclose(
            [r["training_loss"] for r in rows[:-1]],
            [r["mean_variance_coefficient"] for r in ck["updates"]],
            atol=1e-12,
            rtol=0,
        )
    held_out = []
    for y, b in zip(*contexts(name, 64, TEST), strict=True):
        L = reference(name, y, b)
        B = common_response(g, s, g.A.new_tensor(y), g.A.new_tensor(b), data=data)
        if not np.isfinite([L, B]).all() or B < L - 1e-10:
            raise ArithmeticError("Held-out response check failed")
        held_out.append(
            {
                "initial": y.tolist(),
                "prior": b.tolist(),
                "br_p2": B,
                "lower": L,
                "gap_upper": B - L,
            }
        )
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    result = {
        "game": name,
        "seed": seed,
        "horizon": task.steps,
        "tau": task.dt,
        "separation": 1e-3,
        "initial": x.tolist(),
        "prior": p.tolist(),
        "lower": lower,
        "rows": rows,
        "held_out": held_out,
        "test_seed": TEST,
        "wall_s": elapsed,
        "train_s": train,
        "archive_matched": bool(archive),
        "process_peak_rss_bytes": rss if sys.platform == "darwin" else rss * 1024,
    }
    output.mkdir(parents=True, exist_ok=True)
    (output / "trace.json").write_text(
        json.dumps(result, allow_nan=False, indent=2) + "\n"
    )
    print(name, seed, lower, rows[-1]["gap_upper"], elapsed, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=NAMES)
    parser.add_argument("seed", type=int)
    parser.add_argument("output", type=Path)
    parser.add_argument("--archive", type=Path)
    run(**vars(parser.parse_args()))
