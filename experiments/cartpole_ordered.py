"""Full 50-decision CartPole primal training and independent response bounds."""

import argparse
import resource
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn

from oslqg_bench.lq.ordered_effort import OrderedEffort
from oslqg_bench.planners import StateDirection
from oslqg_bench.tasks import make_task

from .amortized_security import TEST, contexts
from .lq_private import INITIAL


class Signals(nn.Module):
    def __init__(self, K, quadratic=False):
        super().__init__()
        self.norm = StateDirection()
        self.quadratic = quadratic
        self.net = nn.Sequential(
            nn.Linear(22 if quadratic else 6, 64),
            nn.SiLU(),
            nn.Linear(64, 64),
            nn.SiLU(),
            nn.Linear(64, K),
        )

    def forward(self, x, p):
        d = self.norm(x)
        features = [d, p]
        if self.quadratic:
            features.append(4 * (d.unsqueeze(-1) * d.unsqueeze(-2)).flatten(-2))
        return self.net(torch.cat(features, -1))


def run(seed, output, direct=False, updates=2000, quadratic=False, test_seed=TEST):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    solver = OrderedEffort(make_task("cartpole"))
    K = solver.K
    if direct:
        X = np.array([INITIAL["cartpole"]])
        p = np.array([[0.5, 0.5]])
        params = nn.Parameter(torch.randn(len(X), K, dtype=torch.float64) * 0.1)
        opt = torch.optim.Adam([params], lr=0.03)
    else:
        X, p = contexts("cartpole", 64, test_seed)
        net = Signals(K, quadratic).double()
        opt = torch.optim.Adam(net.parameters(), lr=0.001)
    xs, ps = map(torch.from_numpy, (X, p))
    record = {
        key: []
        for key in ("iteration", "logits", "primal", "lower", "gradient", "seconds")
    }
    elapsed = 0
    for i in range(updates + 1):
        if i in {0, 1, 5, 10, 20, 50, 100, 200, 300, updates} or i % 250 == 0:
            with torch.no_grad():
                z = (params if direct else net(xs, ps)).numpy().copy()
                e = solver.evaluate(X, p, z)
                lower = np.array(
                    [solver.witness(x, p[k], e, k)[0] for k, x in enumerate(X)]
                )
                row = (
                    i,
                    z,
                    e.value,
                    lower,
                    np.linalg.norm(e.gradient, axis=1),
                    elapsed,
                )
                for key, item in zip(record, row, strict=True):
                    record[key].append(item)
                print(
                    seed,
                    i,
                    elapsed,
                    e.value.mean(),
                    (e.value - lower).mean(),
                    (e.value - lower).max(),
                    flush=True,
                )
        if i == updates:
            break
        start = perf_counter()
        opt.zero_grad()
        if direct:
            x, q, z = xs, ps, params
        else:
            rng = np.random.default_rng([seed, i, 3425])
            batch = []
            for _ in range(16):
                state = rng.uniform(-0.05, 0.05, 4)
                first = rng.choice([0.25, 0.5, 0.75])
                batch.append((state, [first, 1 - first]))
            x, q = [torch.from_numpy(np.array(b)) for b in zip(*batch)]
            z = net(x, q)
        e = solver.evaluate(
            nn.functional.normalize(x, dim=-1).numpy(), q.numpy(), z.detach().numpy()
        )
        z.backward(torch.from_numpy(e.gradient / len(x)))
        nn.utils.clip_grad_norm_(
            [params] if direct else net.parameters(), 1.0, error_if_nonfinite=True
        )
        opt.step()
        elapsed += perf_counter() - start
    output.mkdir(parents=True, exist_ok=True)
    stem = output / f"{'direct' if direct else 'net'}-{seed}"
    if not direct:
        torch.save(net.state_dict(), stem.with_suffix(".pt"))
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    np.savez_compressed(
        stem.with_suffix(".npz"),
        seed=seed,
        X=X,
        p=p,
        direct=direct,
        quadratic=quadratic,
        test_seed=test_seed,
        peak_bytes=rss if sys.platform == "darwin" else 1024 * rss,
        **record,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed", type=int)
    parser.add_argument("output", type=Path)
    parser.add_argument("--direct", action="store_true")
    parser.add_argument("--updates", type=int, default=2000)
    parser.add_argument("--quadratic", action="store_true")
    parser.add_argument("--test-seed", type=int, default=TEST)
    run(**vars(parser.parse_args()))
