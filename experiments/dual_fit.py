"""Fit initial dual targets and splits against exact matrix-derived branch losses.

The reported residuals concern a single backup with an optimal continuation.
They are not exploitability of the repeatedly executed learned policy.
"""

import argparse
import json
from pathlib import Path
from time import perf_counter

import torch

from oslqg_bench.lq.dual_actor import DualActor, branch_loss
from oslqg_bench.lq.dual_binary import backward

from .amortized_security import COMMON, TEST, TRAIN, contexts
from .fit_security import problem


def dataset(name, count, seed):
    return tuple(torch.from_numpy(x) for x in contexts(name, count, seed))


def objective(actor, stages, x, p, k, z=None):
    if k == 0:
        z = actor.root(x, p)
    elif z is None:
        raise ValueError("An inherited dual target is required")
    val, *rest = branch_loss(actor, stages[k], k, x, z)
    if k == 0:
        val = val - (z * p).sum(-1)
    return val, rest


@torch.no_grad()
def check(actor, stages, x, p, targets):
    z = actor.root(x, p)
    root = stages[0]
    opt = root.support(x, p)
    shortfall, _ = root.pure(x, z)
    init_error = shortfall + ((opt - z) * p).sum(-1)
    residuals = []
    for k, st in enumerate(stages):
        y = z if not k else targets[k]
        exact, _ = st.pure(x, y)
        val, w, split, _ = branch_loss(actor, st, k, x, y)
        torch.testing.assert_close(
            (w[..., None] * split).sum(-2), y, atol=1e-11, rtol=1e-11
        )
        residuals.append(val - exact)
    errors = torch.stack(residuals)
    if not torch.isfinite(errors).all() or min(init_error.min(), errors.min()) < -1e-9:
        raise ArithmeticError("Invalid optimality residual")
    return {
        "root_mean": float(init_error.mean()),
        "root_max": float(init_error.max()),
        "split_mean": float(errors.mean()),
        "split_max": float(errors.max()),
    }


def fit(name, directory, seed, updates):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    g, _, _ = problem(name)
    stages = backward(g)
    nx = len(g.A)
    train_x, train_p = dataset(name, 1024, TRAIN)
    x, p = dataset(name, 64, TEST)
    actor = DualActor(nx, 2, len(stages)).double()
    # Fixed normalization and off-path targets from the primitives, without
    # using optimal commands, supports or analytical value functions.
    Q, q, c = [
        torch.as_tensor(getattr(g, k), dtype=torch.double) for k in ("Q", "q", "c")
    ]
    costs = 0.5 * torch.einsum("bi,tij,bj->bt", train_x, Q, train_x) + train_x @ q.T + c
    actor.normalize_from(train_x, costs)
    targets = (
        torch.randn(
            len(stages),
            len(x),
            2,
            dtype=x.dtype,
            generator=torch.Generator().manual_seed(TEST),
        )
        * actor.dual_scale
    )
    opt = torch.optim.Adam(actor.parameters(), lr=0.003)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, updates, eta_min=1e-5)
    directory.mkdir(parents=True, exist_ok=True)
    rng = torch.Generator().manual_seed(seed + 771)
    start = perf_counter()
    for k in range(updates + 1):
        if k == 0 or k % 100 == 0 or k == updates:
            rec = check(actor, stages, x, p, targets)
            rec.update(name=name, step=k, seed=seed, seconds=perf_counter() - start)
            path = directory / f"{name}-{seed}-{k}.pt"
            with path.open("xb") as f:
                torch.save(
                    {
                        "model": actor.state_dict(),
                        "optimizer": opt.state_dict(),
                        "schedule": schedule.state_dict(),
                        "rng": rng.get_state(),
                        "record": rec,
                    },
                    f,
                )
            print(json.dumps(rec, allow_nan=False), flush=True)
        if k == updates:
            break
        idx = torch.randint(len(train_x), (128,), generator=rng)
        a, b = train_x[idx], train_p[idx]
        loss = objective(actor, stages, a, b, 0)[0]
        if len(stages) > 1:
            t = 1 + k % (len(stages) - 1)
            z = torch.randn(b.shape, dtype=b.dtype, generator=rng) * actor.dual_scale
            loss = loss + objective(actor, stages, a, b, t, z)[0]
        opt.zero_grad(set_to_none=True)
        loss.mean().backward()
        torch.nn.utils.clip_grad_norm_(actor.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        schedule.step()


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("output", type=Path)
    a.add_argument("--games", choices=COMMON, nargs="+", default=COMMON)
    a.add_argument("--seed", type=int, default=0)
    a.add_argument("--updates", type=int, default=1500)
    args = a.parse_args()
    for game in args.games:
        fit(game, args.output, args.seed, args.updates)
