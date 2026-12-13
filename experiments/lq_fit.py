"""Check learned policies against independent optima. CPU diagnostics only."""

import argparse
import json
from pathlib import Path

import torch
from torch import nn

from oslqg_bench.experiment import checkpoint_id, restore

from .lq_audit import DT, hexner, reference
from .timing import all_branches, bound, corrections, terms


def fit(d, reveal, seed, full):
    k = len(d)
    torch.manual_seed(seed)
    if full:
        param = nn.Parameter(0.1 * torch.randn(2**k - 1, 2, dtype=DT))
        opt = torch.optim.Adam([param], lr=0.1)
        prior = d.new_full((2,), 0.5)

        def value():
            root = all_branches(param, prior, d, reveal)
            return root, root
    else:
        net = nn.Sequential(nn.Linear(k, 64), nn.SiLU(), nn.Linear(64, 1)).double()
        t = torch.eye(k, dtype=DT)
        opt = torch.optim.Adam(net.parameters(), lr=0.02)

        def value():
            v = corrections(net(t).flatten().sigmoid(), d, reveal)
            return v.mean(), v[-1] / 4

    trace = {}
    steps = 1000 if full else 300
    for i in range(steps + 1):
        opt.zero_grad()
        loss, root = value()
        if i in (0, 100, 300, steps):
            trace[i] = root.item()
        if i < steps:
            loss.backward()
            opt.step()
    # Compute the independent bound only after training.
    target = bound(d, reveal).item() / 4
    return {i: v - target for i, v in trace.items()}


def audit_hexner(full):
    for k in [10, 12, 14, 16, 18] if full else [10, 12, 14, 16, 18, 25, 50, 100]:
        game = hexner(k)
        x, p = game.default_initial_state(), game.default_prior()
        (P, r, c, _, _, d), reveal = terms(game)
        base = 0.5 * x @ P[-1] @ x + p @ (r[-1] @ x + c[-1])
        _, wp, ws = reference(k)
        for timing, b, w in [("primal", d * 0, wp), ("simultaneous", reveal, ws)]:
            rows = [fit(d, b, i, full) for i in range(1 if full else 5)]
            torch.testing.assert_close(
                base + bound(d, b) / 4, w.min(), atol=1e-12, rtol=0
            )
            yield {
                "k": k,
                "timing": timing,
                "optimal_value": w.min().item(),
                "index": w.argmin().item(),
                "gap": rows,
            }


def audit_saved(root):
    for name in ["navigation", "flight-bullet", "manipulation"]:
        for seed in range(5):
            ck, m = restore(root / name / f"{seed}.pt", "cpu")
            assert (
                ck["config"]["seed"] == seed
                and m.task.name == name
                and m.depth == m.task.steps
            )
            (*_, d), r = terms(m.game)
            t = m.strengths().detach().square()
            for timing, b in [("primal", d * 0), ("simultaneous", r)]:
                v = corrections(t, d, b)[-1]
                index = (b - d.cumsum(0)).argmin()
                extra = {}
                if timing == "simultaneous":
                    extra["refit_gap"] = fit(d, b, seed, False)
                yield dict(
                    task=name,
                    k=len(d),
                    seed=seed,
                    timing=timing,
                    checkpoint=checkpoint_id(root / name / f"{seed}.pt"),
                    **extra,
                    gap=((v - bound(d, b)) / 4).item(),
                    index=len(d) - 1 - index.item()
                    if (b - d.cumsum(0)).min() < 0
                    else None,
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--saved", type=Path)
    group.add_argument("--full", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    for row in audit_saved(args.saved) if args.saved else audit_hexner(args.full):
        print(json.dumps(row), flush=True)
