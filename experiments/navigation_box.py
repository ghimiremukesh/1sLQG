"""Matched navigation networks with the original MPE reset distribution."""

import argparse
import resource
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn

from oslqg_bench.engines import make_engine
from oslqg_bench.lq.binary_signals import BinarySignals
from oslqg_bench.lq.navigation_box import NavigationBox
from oslqg_bench.rollout import scenario
from oslqg_bench.tasks import make_task


class Network(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(10, 64),
            nn.SiLU(),
            nn.Linear(64, 64),
            nn.SiLU(),
            nn.Linear(64, 4 * n),
        )
        with torch.no_grad():
            self.layers[-1].bias.reshape(-1, 2).add_(torch.tensor([1.5, -1.5]))

    def forward(self, x, p):
        return self.layers(torch.cat((x, p), dim=-1)).reshape(*x.shape[:-1], -1, 2, 2)


def cases(start, n):
    engine = make_engine(make_task("navigation"))
    X, P = [], []
    try:
        for seed in range(start, start + n):
            reset, p, kind, *_ = scenario(seed)
            x = engine.reset(reset, kind)
            np.testing.assert_array_equal(x, engine.reset(reset, 1 - kind))
            X.append(x)
            P.append(p)
    finally:
        engine.close()
    return torch.from_numpy(np.array(X)), torch.from_numpy(np.array(P))


def batch(seed, i, size):
    rng = np.random.default_rng([seed, i, 20261213])
    x = np.zeros((size, 8))
    x[:, [0, 1, 4, 5]] = rng.uniform(-1.0, 1.0, (size, 4))
    p = rng.choice([0.25, 0.5, 0.75], size=size)
    return torch.tensor(x), torch.tensor(np.c_[p, 1 - p])


def objective(net, signals, t, x, p, bounded):
    z = net(x, p)
    values = []
    limit = 1.0 if bounded else np.inf
    residual = gap = 0.0
    for j in range(len(x)):
        m = signals.masses(z[j], p[j])
        a, b = [
            t.tracking(x[j].numpy(), m.detach().numpy(), i, limit=limit) for i in (1, 2)
        ]
        residual = max(residual, a.residual, b.residual)
        gap = max(gap, a.gap + b.gap)
        values.append((torch.tensor(a.prices - b.prices) * m).sum())
    return torch.stack(values), residual, gap


def fit(output, seed, arm, updates=5000, size=4, branching=0.03, refine=None):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    if arm not in ("lq", "box") or updates < 0 or size < 1:
        raise ValueError("Invalid protocol")
    output.mkdir(parents=True, exist_ok=True)
    s = BinarySignals(25, seed, branching)
    t = NavigationBox(s.paths)
    net = Network(len(s.histories)).double()
    offset = 0
    if refine is not None:
        with np.load(refine / f"{arm}-{seed}.npz", allow_pickle=False) as old:
            np.testing.assert_array_equal(old["paths"], t.paths)
            offset = int(old["iteration"][-1])
        net.load_state_dict(
            torch.load(
                refine / f"{arm}-{seed}-{offset}.pt",
                map_location="cpu",
                weights_only=True,
            )
        )
    opt = torch.optim.Adam(net.parameters(), lr=0.001 if refine is None else 0.0001)
    schedule = (
        torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, T_max=max(1, updates), eta_min=1.0e-6
        )
        if refine is not None
        else None
    )
    bounded = arm == "box"
    validation = cases(900000, 16)
    elapsed = residual = gap = 0.0
    record = {
        k: []
        for k in (
            "iteration",
            "validation",
            "gradient",
            "seconds",
            "residual",
            "duality_gap",
        )
    }
    updates += offset
    for i in range(offset, updates + 1):
        if i in (offset, 1, 10, 50, 100, updates) or i % 250 == 0:
            opt.zero_grad()
            val, *_ = objective(net, s, t, *validation, bounded)
            val.mean().backward()
            g = nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
            for k, v in zip(
                record,
                (i, val.detach().numpy(), g.item(), elapsed, residual, gap),
                strict=True,
            ):
                record[k].append(v)
            print(
                arm,
                seed,
                i,
                round(elapsed, 3),
                val.detach().mean().item(),
                g.item(),
                residual,
                gap,
                flush=True,
            )
            torch.save(net.state_dict(), output / f"{arm}-{seed}-{i}.pt")
        if i == updates:
            break
        start = perf_counter()
        opt.zero_grad()
        loss, r, d = objective(net, s, t, *batch(seed, i, size), bounded)
        loss.mean().backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        if schedule is not None:
            schedule.step()
        elapsed += perf_counter() - start
        residual = max(residual, r)
        gap = max(gap, d)
    np.savez_compressed(
        output / f"{arm}-{seed}.npz",
        **record,
        seed=seed,
        arm=arm,
        batch=size,
        offset=offset,
        branching=branching,
        paths=t.paths,
        peak_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        * (1 if sys.platform == "darwin" else 1024),
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("output", type=Path)
    ap.add_argument("arm", choices=["lq", "box"])
    ap.add_argument("seed", type=int)
    ap.add_argument("--updates", type=int, default=5000)
    ap.add_argument("--refine", type=Path)
    ap.add_argument("--size", type=int, default=4)
    args = ap.parse_args()
    fit(**vars(args))
