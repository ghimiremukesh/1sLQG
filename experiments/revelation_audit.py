"""Check a saved policy against all deterministic revelation times at the same root."""

import argparse
from pathlib import Path

import numpy as np
import torch

from oslqg_bench.engines import make_engine
from oslqg_bench.experiment import checkpoint_id, restore, save_json
from oslqg_bench.rollout import scenario
from oslqg_bench.tasks import make_task


@torch.no_grad()
def compare(model, x, p):
    state, prior = [model.game.A.new_tensor(a) for a in (x, p)]
    depth = model.depth
    value, plan = model.objective(x, p, depth, want_plan=True)
    actions, _ = plan.choices(0, 0, state)
    costs = []
    for t in range(depth + 1):
        alpha = torch.full_like(plan.alpha, 0.5)
        if t < depth:
            alpha[t] = torch.eye(2, device=alpha.device)
        costs.append(float(model._inner(alpha, model.index, state, prior, False)))
    return {
        "learned": float(value),
        "reveal_at": costs,
        "best_move": int(np.argmin(costs)) + 1,
        "excess": float(value) - min(costs),
        "max_command": float(np.abs(actions).max()),
    }


def audit(args):
    task = make_task(args.task)
    engine = make_engine(task)
    states = []
    try:
        for i in range(args.start, args.start + args.scenarios):
            reset, p, k, *_ = scenario(i)
            states.append((i, engine.reset(reset, k).copy(), p))
    finally:
        engine.close()
    rows = []
    hashes = []
    for seed in range(5):
        path = args.original / f"seed-{seed}/policies/riccati.pt"
        hashes.append(checkpoint_id(path))
        ck, m = restore(path, "cpu")
        assert ck["config"]["task"] == args.task and ck["config"]["seed"] == seed
        assert (
            ck["config"]["method"] == "riccati" and ck["config"]["signal"] == "learned"
        )
        assert len(ck["updates"]) == 300 and m.depth == 4
        for i, x, p in states:
            rows.append(dict(seed=seed, scenario=i, **compare(m, x, p)))
    save_json(args.output, {"task": args.task, "checkpoints": hashes, "rows": rows})
    print(
        args.task,
        len(rows),
        np.mean([r["learned"] for r in rows]),
        np.mean([r["reveal_at"] for r in rows], axis=0),
        np.mean([r["excess"] for r in rows]),
        np.bincount([r["best_move"] for r in rows]),
        sum(r["max_command"] > 1 for r in rows),
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--original", type=Path, required=True)
    ap.add_argument("--task", required=True)
    ap.add_argument("--start", type=int, default=900000)
    ap.add_argument("--scenarios", type=int, default=30)
    ap.add_argument("--output", type=Path, required=True)
    torch.set_num_threads(1)
    audit(ap.parse_args())
