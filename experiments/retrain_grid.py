"""Train one full-horizon P1 seed from scratch and check the released checkpoints."""

import argparse
from pathlib import Path

import numpy as np
import torch

from oslqg_bench.full_horizon import FullHorizonPlanner
from oslqg_bench.lq.flight_tree import FlightTree, initialization
from oslqg_bench.lq.ordered_effort import OrderedEffort
from oslqg_bench.tasks import make_task

from .joint import COMMON, ROOT, problem
from .p1_homing import initial_logits, probabilities, fixed_tree

UPDATES = {**{key: 300 for key in COMMON}, "cartpole": 2000, "flight-landing": 5000, "landing": 2000}


def train(name, seed, output, stop=None):
    """Use the paper's parameterization for each grid. References only enter the audit."""
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    with np.load(ROOT / f"{name}-p1.npz") as archive:
        steps = archive["steps"]
        reference = archive[f"s{seed}"]
        x, p = map(torch.from_numpy, (archive["x"], archive["p"]))
    if stop is not None:
        if stop not in steps:
            raise ValueError(f"Select a saved update from {steps}")
        steps = steps[steps <= stop]
    else:
        assert steps[-1] == UPDATES[name]
    if name in COMMON:
        task = make_task(name)
        model = FullHorizonPlanner(task, task.steps, 64, "cpu")
        opt = torch.optim.Adam(model.parameters(), lr=0.02)
    else:
        if name == "cartpole":
            solver = OrderedEffort(make_task(name))
            z = torch.randn(1, solver.K, dtype=torch.float64) * 0.1
        elif name == "flight-landing":
            task = make_task(name)
            tree = FlightTree(task, initialization(task.steps, seed, 0.1))
            z = torch.randn(1, tree.count, 2, 2, dtype=x.dtype) * .15 + x.new_tensor([1.5, -1.5])
        else:
            game = problem(name)[0]
            z = initial_logits(game, seed, False)
        opt = torch.optim.Adam([z.requires_grad_()], lr=0.03)

    snapshots = []
    for i in range(int(steps[-1]) + 1):
        if i in steps:
            with torch.no_grad():
                w = model.strengths() if name in COMMON else z if name == "landing" else z[0]
                snapshots.append(w.numpy().copy())
        if i == steps[-1]:
            break
        opt.zero_grad(set_to_none=True)
        if name in COMMON:
            model.training_loss().backward()
        elif name == "cartpole":
            direction = torch.nn.functional.normalize(x[None], dim=-1)
            value = solver.evaluate(direction.numpy(), p[None].numpy(), z.detach().numpy())
            z.backward(torch.from_numpy(value.gradient))
            torch.nn.utils.clip_grad_norm_([z], 1., error_if_nonfinite=True)
        elif name == "flight-landing":
            tree.evaluate(x[None], p[None], z).mean().backward()
        else:
            _, _, solution = fixed_tree(game, probabilities(z, game.cfg.K), p)
            solution.value_at_root(x).backward()
        opt.step()
    output.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(output / f"{name}-{seed}.npz", steps=steps, parameters=snapshots)
    # The comparison is deliberately after export so numerical drift can be inspected.
    np.testing.assert_allclose(snapshots, reference[:len(steps)], atol=1e-7, rtol=1e-6)
    print(name, seed, "verified through update", steps[-1])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=sorted(UPDATES))
    parser.add_argument("seed", type=int, choices=range(5))
    parser.add_argument("output", type=Path)
    parser.add_argument("--stop", type=int)
    train(**vars(parser.parse_args()))
