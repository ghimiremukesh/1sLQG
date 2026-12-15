"""Measure the manuscript's actual Torch planners in a fresh process per start."""

import argparse
import json
import resource
import sys
from pathlib import Path
from time import perf_counter as clock

import numpy as np
import torch

from oslqg_bench.full_horizon import FullHorizonPlanner
from oslqg_bench.lq.primal_response import fixed_tree
from oslqg_bench.tasks import make_task

from .fit_security import problem
from .p1_homing import initial_logits, probabilities


def train(game, output, seed):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    start = clock()
    name = game.stem
    with np.load(game) as d:
        x, p = torch.from_numpy(d["x"]), torch.from_numpy(d["p"])
        k = int(d["K"])
    if k == 10:
        g, _, _ = problem(name)
        z = initial_logits(g, seed, False).requires_grad_()
        params = [z]

        def loss():
            _, _, sol = fixed_tree(g, probabilities(z, k), p)
            return sol.value_at_root(x)

        def export():
            return {"logits": z.detach().numpy()}
    else:
        model = FullHorizonPlanner(make_task(name), k, 64, "cpu")
        params = list(model.parameters())
        loss = model.training_loss

        def export():
            return {"strengths": model.strengths().detach().numpy()}

    opt = torch.optim.Adam(params, lr=0.03 if k == 10 else 0.02)
    initial = loss()
    initial.backward()
    setup = clock() - start
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    step = 0
    elapsed = 0.0
    for deadline in [0, 0.01, 0.025, 0.05, 0.1, 0.2, 0.3, 0.5, 1, 2, 5, 10, 15, 20]:
        while elapsed < deadline and (k == 10 or step < 300):
            before = clock()
            opt.zero_grad(set_to_none=True)
            obj = loss()
            obj.backward()
            opt.step()
            elapsed += clock() - before
            if not np.isfinite(obj.item()):
                raise ArithmeticError(step)
            step += 1
        if not rows or rows[-1]["step"] != step:
            rows.append({"time": elapsed, "step": step})
            np.savez(output / f"{step}.npz", **export())
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (
        1 if sys.platform == "darwin" else 1024
    )
    record = {
        "game": name,
        "seed": seed,
        "rows": rows,
        "initial": initial.item(),
        "setup": setup,
        "peak": peak,
        "parameters": sum(w.numel() for w in params),
    }
    (output / "train.json").write_text(json.dumps(record, indent=2) + "\n")
    print(name, seed, step, elapsed, peak, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("game", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, required=True)
    train(**vars(parser.parse_args()))
