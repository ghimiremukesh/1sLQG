"""Train the 30-move flight approach in the original primal logit coordinates."""

import argparse
import json
import resource
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn

from oslqg_bench.lq.flight_tree import FlightTree, initialization
from oslqg_bench.tasks import make_task

from .landing_full import state
from .lq_private import setup

ROOT = Path(__file__).resolve().parents[1] / "results/simultaneous"


class FlightSignals(nn.Module):
    def __init__(self, count, bias):
        super().__init__()
        self.register_buffer(
            "center",
            torch.tensor([-0.32, -0.55, 0.75, 0.32, -0.55, 0.75], dtype=torch.float64),
        )
        self.layers = nn.Sequential(
            nn.Linear(8, 64),
            nn.SiLU(),
            nn.Linear(64, 64),
            nn.SiLU(),
            nn.Linear(64, 2 * count),
        )
        with torch.no_grad():
            self.layers[-1].bias.add_(bias)

    def forward(self, x, p):
        position = torch.cat([x[:, :3], x[:, 6:9]], 1)
        features = torch.cat([(position - self.center) / 0.04, p], 1)
        z = self.layers(features).reshape(len(x), -1, 2)
        return torch.stack([z, -z], -1) * 0.5


def batch(seed, i):
    rng = np.random.default_rng([seed, i, 9807])
    x, p = [], []
    for _ in range(16):
        x.append(state(int(rng.integers(2**31))))
        p0 = rng.choice([0.25, 0.5, 0.75])
        p.append([p0, 1 - p0])
    return torch.stack(x), torch.tensor(p, dtype=torch.float64)


def run(
    seed, output, updates=5000, network=False, bias=3.0, branching=0.1, interval=50
):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    name = "flight-landing"
    task = make_task(name)
    s = FlightTree(task, initialization(task.steps, seed, branching))
    _, x, p = setup(name)
    doc = json.loads((ROOT / "simulators/flight-landing.json").read_text())
    np.testing.assert_array_equal(x, doc["initial"])
    np.testing.assert_array_equal(p, doc["prior"])
    lower = doc["rows"][-1]["br_p1"]
    x, p = x[None], p[None]
    if network:
        model = FlightSignals(s.count, bias).double()
        opt = torch.optim.Adam(model.parameters(), lr=0.001)
    else:
        z = torch.randn(1, s.count, 2, 2, dtype=x.dtype) * 0.15 + x.new_tensor(
            [bias / 2, -bias / 2]
        )
        z.requires_grad_()
        opt = torch.optim.Adam([z], lr=0.03)
    rows = []
    checkpoints = []
    train_s = 0.0
    start = perf_counter()
    for i in range(updates + 1):
        begin = perf_counter()
        opt.zero_grad(set_to_none=True)
        if network:
            X, P = batch(seed, i)
            logits = model(X, P)
        else:
            X, P, logits = x, p, z
        objective = s.evaluate(X, P, logits).mean()
        objective.backward()
        parameters = opt.param_groups[0]["params"]
        grad = max(t.grad.abs().max().item() for t in parameters)
        if network:
            nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True)
        train_s += perf_counter() - begin
        if i % interval == 0 or i == updates:
            with torch.no_grad():
                pred = model(x, p) if network else z
                br = s.evaluate(x, p, pred, 0.001)
                B = br.simultaneous.item()
                if B < lower - 1e-10 or not np.isfinite(B + grad):
                    raise ArithmeticError("Simultaneous lower bound violation")
                rows.append(
                    {
                        "update": i,
                        "primal": br.primal.item(),
                        "training_loss": objective.item(),
                        "grad_inf": grad,
                        "br_p2": B,
                        "gap_upper": B - lower,
                        "encoder": br.encoding.item(),
                        "variance": br.innovation[0].tolist(),
                    }
                )
                checkpoints.append(pred[0].numpy().copy())
                if i % 500 == 0 or i == updates:
                    print(
                        seed,
                        i,
                        round(train_s, 3),
                        br.primal.item(),
                        B - lower,
                        grad,
                        flush=True,
                    )
        if i < updates:
            begin = perf_counter()
            opt.step()
            train_s += perf_counter() - begin
    wall_s = perf_counter() - start
    output.mkdir(exist_ok=True, parents=True)
    if network:
        torch.save(model.state_dict(), output / "network.pt")
    np.savez_compressed(
        output / "checkpoints.npz",
        logits=np.array(checkpoints),
        levels=np.concatenate(s.levels),
        widths=s.widths,
    )
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    result = {
        "game": name,
        "seed": seed,
        "horizon": task.steps,
        "tau": task.dt,
        "separation": 0.001,
        "network": network,
        "bias": bias,
        "branching": branching,
        "rows": rows,
        "initialized": s.count,
        "train_s": train_s,
        "wall_s": wall_s,
        "peak_bytes": rss if sys.platform == "darwin" else 1024 * rss,
        "lower": lower,
    }
    (output / "trace.json").write_text(
        json.dumps(result, allow_nan=False, indent=2) + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed", type=int)
    parser.add_argument("output", type=Path)
    parser.add_argument("--updates", type=int, default=5000)
    parser.add_argument("--interval", type=int, default=50)
    parser.add_argument("--network", action="store_true")
    parser.add_argument("--bias", type=float, default=3.0)
    parser.add_argument("--branching", type=float, default=0.1)
    run(**vars(parser.parse_args()))
