"""Convergence panel for frozen P1 networks. No opponent fitting or ranking.

Each record evaluates one ordered objective in its own training model.
All native leaves are independently replayed at the original reset.
"""

import argparse
import hashlib
import io
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from oslqg_bench.lq.binary_signals import BinarySignals
from oslqg_bench.lq.flight_box import FlightBox
from oslqg_bench.rollout import scenario

from .flight_native import FlightSignals
from .flight_train import solve, tree, verify
from .landing_full import state


def load(folder, method, seed, step):
    path = folder / f"step-{seed}-{step}.pt"
    if method not in ("lq", "box", "native") or min(seed, step) < 0:
        raise ValueError("Invalid method, seed or step")
    raw = path.read_bytes()
    data = torch.load(io.BytesIO(raw), weights_only=True, map_location="cpu")
    signals = BinarySignals(30, seed, 0.03)
    signals.game = data.get("game", "flight-bullet")
    if signals.game not in ("flight-bullet", "flight-landing"):
        raise ValueError("Invalid game")
    if (data["seed"], data["step"], data["paths"]) != (seed, step, signals.paths):
        raise ValueError("Checkpoint mismatch")
    if step and data["record"].get("method", "native") != method:
        raise ValueError("Incorrect method")
    model = FlightSignals(len(signals.histories), 3.0).double()
    model.load_state_dict(data["model"])
    if not all(torch.isfinite(t).all() for t in model.state_dict().values()):
        raise ValueError("Nonfinite checkpoint")
    return signals, model.eval(), hashlib.sha256(raw).hexdigest()


def evaluate(model, signals, scenario_id, p, method, device):
    start = perf_counter()
    reset = scenario(scenario_id)[0]
    x = state(reset)
    prior = torch.tensor([p, 1 - p], dtype=torch.float64)
    logits = model(x[None], prior[None])[0]
    masses = signals.masses(logits, prior)
    m = masses.detach().numpy()
    seed = signals.seed
    if method == "native":
        r, info = solve(seed, x.numpy(), m, device, game=signals.game)
        n, cost, e, c, seconds = verify(
            seed, reset, m, r, np.arange(len(m)), signals.game
        )
        if n != len(m) or abs(cost - r.cost) > 1e-10:
            raise ArithmeticError("Incomplete native check")
        info.update(state_error=e, path_error=c, replay_s=seconds)
    else:
        r = FlightBox(tree(seed, signals.game)).solve(
            x.numpy(), m, limit=1.0 if method == "box" else np.inf
        )
        cost = r.value
        info = {"residual": r.residual, "iterations": r.iterations}
    active = np.max(np.abs(np.c_[r.u, r.v]), axis=1) >= 1.0
    rate = m.sum(1) @ active[tree(seed, signals.game).trace].mean(1)
    (masses * torch.from_numpy(r.path_cost)).sum().backward()
    grad = torch.cat([v.grad.flatten() for v in model.parameters()]).detach()
    model.zero_grad(set_to_none=True)
    if not torch.isfinite(grad).all():
        raise ArithmeticError("Invalid signaling gradient")
    info.update(
        scenario=scenario_id,
        reset=reset,
        prior=p,
        cost=cost,
        binding_or_exceeded=float(rate),
        seconds=perf_counter() - start,
    )
    return info, grad


def run(args):
    torch.set_num_threads(1)
    args.output.mkdir(exist_ok=True, parents=True)
    for step in args.steps:
        for seed in args.seeds:
            signals, model, digest = load(args.folder, args.method, seed, step)
            rows = []
            gradients = []
            for k in range(930001, 930005):
                for p in [0.25, 0.5, 0.75]:
                    index = f"{args.method}-{seed}-{step}-{k}-{int(100 * p)}"
                    path = args.output / (index + ".pt")
                    if path.exists():
                        result = torch.load(path, map_location="cpu", weights_only=True)
                        if result["sha256"] != digest:
                            raise ValueError("Source checkpoint changed")
                        row, grad = result["row"], result["gradient"]
                    else:
                        row, grad = evaluate(
                            model, signals, k, p, args.method, args.device
                        )
                        row.update(seed=seed, step=step, method=args.method)
                        line = json.dumps(row, allow_nan=False)
                        tmp = path.with_suffix(".tmp")
                        torch.save(
                            {"row": row, "gradient": grad, "sha256": digest}, tmp
                        )
                        tmp.replace(path)
                        print(line, flush=True)
                    rows.append(row)
                    gradients.append(grad)
            print(
                "panel",
                args.method,
                seed,
                step,
                np.mean([r["cost"] for r in rows]),
                torch.stack(gradients).mean(0).norm().item(),
                flush=True,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("method", choices=["lq", "box", "native"])
    parser.add_argument("--device", type=int)
    parser.add_argument("--steps", type=int, nargs="+", default=[0, 50, 100, 150, 200])
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(5)))
    run(parser.parse_args())
