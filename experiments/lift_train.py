"""Paired full-horizon neural P1 training at native TwoArmLift resets."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn

from oslqg_bench.lq.binary_signals import BinarySignals
from oslqg_bench.lq.lift_linear import LiftLinear
from oslqg_bench.rollout import scenario
from oslqg_bench.tasks import make_task


class LiftSignals(nn.Module):
    def __init__(self, count):
        super().__init__()
        self.register_buffer("mean", torch.zeros(12))
        self.register_buffer("scale", torch.ones(12))
        self.layers = nn.Sequential(
            nn.Linear(14, 64),
            nn.SiLU(),
            nn.Linear(64, 64),
            nn.SiLU(),
            nn.Linear(64, 2 * count),
        )
        with torch.no_grad():
            self.layers[-1].bias.add_(3.0)

    def forward(self, x, p):
        z = self.layers(torch.cat(((x - self.mean) / self.scale, p), -1)).reshape(
            len(x), -1, 2
        )
        return torch.stack((z, -z), -1) * 0.5


def batch(folder, i):
    rows = []
    for sid in (940001 + 2 * i, 940002 + 2 * i):
        with np.load(folder / f"{sid}.npz") as a:
            seed, p, *_ = scenario(sid)
            if seed != int(a["reset"]) or not np.array_equal(p, a["p"]):
                raise ArithmeticError("Reset identity mismatch")
            rows.append((a["x"], p))
    return tuple(torch.from_numpy(np.stack(b)) for b in zip(*rows, strict=True))


def train(source, output, seed, updates):
    method = "lq"
    torch.manual_seed(seed)
    task = make_task("manipulation")
    s = BinarySignals(task.steps, seed, 0.03)
    solver = LiftLinear(task, s.paths)
    model = LiftSignals(len(s.histories)).double()
    stats = torch.cat([batch(source, i)[0] for i in range(32)])
    model.mean.copy_(stats.mean(0))
    sd = stats.std(0)
    model.scale.copy_(torch.where(sd > 1e-9, sd, 1.0))
    opt = torch.optim.Adam(model.parameters(), lr=0.001)
    folder = output / method
    folder.mkdir(exist_ok=True, parents=True)

    def path(k):
        return folder / f"step-{seed}-{k}.pt"

    def save(k, record):
        f = path(k)
        if f.exists():
            raise FileExistsError(f)
        tmp = f.with_suffix(".tmp")
        torch.save(
            {
                "game": task.name,
                "method": method,
                "paths": s.paths,
                "seed": seed,
                "step": k,
                "model": model.state_dict(),
                "optimizer": opt.state_dict(),
                "record": record,
            },
            tmp,
        )
        tmp.replace(f)

    finished = sorted(
        int(f.stem.split("-")[-1]) for f in folder.glob(f"step-{seed}-*.pt")
    )
    first = 0
    if finished:
        first = finished[-1]
        data = torch.load(path(first), weights_only=True)
        if finished != list(range(first + 1)) or (
            data["game"],
            data["method"],
            data["paths"],
            data["seed"],
            data["step"],
        ) != (task.name, method, s.paths, seed, first):
            raise ValueError("Inconsistent checkpoints")
        model.load_state_dict(data["model"])
        opt.load_state_dict(data["optimizer"])
    else:
        save(0, {})
    for k in range(first, updates):
        start = perf_counter()
        x, p = batch(source, k)
        m = torch.stack([s.masses(z, b) for z, b in zip(model(x, p), p, strict=True)])
        rows = [
            solver.solve(a, w)
            for a, w in zip(x.numpy(), m.detach().numpy(), strict=True)
        ]
        costs, err, peak = zip(*rows, strict=True)
        loss = (m * torch.from_numpy(np.stack(costs))).sum() / len(x)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(
            model.parameters(), 1.0, error_if_nonfinite=True
        )
        opt.step()
        row = {
            "method": method,
            "seed": seed,
            "step": k + 1,
            "value": loss.item(),
            "residual": float(max(err)),
            "peak": float(max(peak)),
            "active": 0,
            "grad": float(grad),
            "seconds": perf_counter() - start,
        }
        line = json.dumps(row, allow_nan=False)
        save(k + 1, row)
        print(line, flush=True)


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("resets", type=Path)
    a.add_argument("output", type=Path)
    a.add_argument("--updates", type=int, default=200)
    a.add_argument("--seeds", type=int, nargs="+", default=list(range(5)))
    args = a.parse_args()
    torch.set_num_threads(1)
    for seed in args.seeds:
        train(args.resets, args.output, seed, args.updates)
