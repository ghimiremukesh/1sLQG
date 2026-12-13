"""Full-grid conditional signaling networks for matched CartPole models."""

import argparse
import resource
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn

from oslqg_bench.lq.cartpole_signals import Signals, envelope

from .amortized_security import TEST, contexts
from .cartpole_tree import ARMS


class Network(nn.Module):
    """Each output indexes a distinct time, history, type and label."""

    def __init__(self, n):
        super().__init__()
        self.features = nn.Sequential(
            nn.Linear(22, 64),
            nn.SiLU(),
            nn.Linear(64, 64),
            nn.SiLU(),
            nn.Linear(64, 4 * n),
        )
        with torch.no_grad():
            self.features[-1].bias.reshape(-1, 2).add_(torch.tensor([1.5, -1.5]))

    def forward(self, x, p):
        # Fixed training range preserves the magnitude required by the plant.
        d = x / 0.05
        features = torch.cat(
            [d, p, (d.unsqueeze(-1) * d.unsqueeze(-2)).flatten(-2)], -1
        )
        return self.features(features).reshape(*x.shape[:-1], -1, 2, 2)


def training_batch(seed, i, batch):
    rng = np.random.default_rng([seed, i, 3425])
    x = np.zeros((batch, 4))
    p = np.zeros((batch, 2))
    for j in range(batch):
        x[j] = rng.uniform(-0.05, 0.05, 4)
        p[j, 0] = rng.choice([0.25, 0.5, 0.75])
        p[j, 1] = 1 - p[j, 0]
    return torch.from_numpy(x), torch.from_numpy(p)


def loss(net, s, t, x, p):
    z = net(x, p)
    values = []
    max_residual = peak = active = 0
    for y, q, row in zip(x, p, z, strict=True):
        value, r = envelope(t, y.numpy(), s.masses(row, q), tol=1.0e-12)
        values.append(value)
        max_residual = max(max_residual, r.residual)
        peak = max(peak, abs(r.variables[:, 4:6]).max())
        active += r.active
    return torch.stack(values), max_residual, peak, active


def train(output, arm, seed, *, updates=5000, batch=2, branching=0.03, lr=0.001):
    if updates < 0 or batch < 1 or arm not in ARMS:
        raise ValueError("Invalid protocol")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    s = Signals(seed, branching)
    t = s.physical(arm)
    net = Network(len(s.histories)).double()
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    start = perf_counter()
    validation = tuple(map(torch.from_numpy, contexts("cartpole", 16, 2026121309)))
    with torch.no_grad():
        loss(net, s, t, *validation)
    setup = perf_counter() - start
    active = 0
    peak = residual = seconds = 0.0
    record = {
        key: []
        for key in (
            "iteration",
            "validation",
            "gradient",
            "seconds",
            "peak",
            "active",
            "residual",
        )
    }
    for i in range(updates + 1):
        if i in {0, 10, 50, 100, updates} or i % 250 == 0:
            values, *_ = loss(net, s, t, *validation)
            opt.zero_grad()
            values.mean().backward()
            g = nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
            for key, value in zip(
                record,
                (i, values.detach().numpy(), g.item(), seconds, peak, active, residual),
                strict=True,
            ):
                record[key].append(value)
            print(
                arm,
                seed,
                i,
                round(seconds, 3),
                values.detach().mean().item(),
                g.item(),
                peak,
                active,
                flush=True,
            )
            torch.save(net.state_dict(), output / f"{arm}-{seed}-{i}.pt")
        if i == updates:
            break
        start = perf_counter()
        opt.zero_grad()
        values, r, u, n = loss(net, s, t, *training_batch(seed, i, batch))
        values.mean().backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        active += n
        peak = max(peak, u)
        residual = max(residual, r)
        seconds += perf_counter() - start
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    np.savez_compressed(
        output / f"{arm}-{seed}.npz",
        **record,
        arm=arm,
        seed=seed,
        branching=branching,
        lr=lr,
        batch=batch,
        paths=np.array(s.paths),
        setup=setup,
        peak_bytes=rss * (1 if sys.platform == "darwin" else 1024),
        test_seed=TEST,
    )


def load(path, iteration):
    path = Path(path)
    with np.load(path, allow_pickle=False) as d:
        s = Signals(int(d["seed"]), float(d["branching"]))
        np.testing.assert_array_equal(s.paths, d["paths"])
        t = s.physical(str(d["arm"]))
        j = np.flatnonzero(d["iteration"] == iteration).item()
        net = Network(len(s.histories)).double()
        net.load_state_dict(
            torch.load(
                path.with_name(f"{path.stem}-{iteration}.pt"),
                map_location="cpu",
                weights_only=True,
            )
        )
        net.eval()
        validation = tuple(map(torch.from_numpy, contexts("cartpole", 16, 2026121309)))
        with torch.no_grad():
            values, *_ = loss(net, s, t, *validation)
            np.testing.assert_allclose(
                values.numpy(), d["validation"][j], rtol=0, atol=1.0e-12
            )
    return net, s, t


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("output", type=Path)
    ap.add_argument("arm", choices=ARMS)
    ap.add_argument("seed", type=int)
    ap.add_argument("--updates", type=int, default=5000)
    ap.add_argument("--batch", type=int, default=2)
    a = ap.parse_args()
    torch.set_num_threads(1)
    train(a.output, a.arm, a.seed, updates=a.updates, batch=a.batch)
