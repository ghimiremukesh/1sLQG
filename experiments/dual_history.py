"""Matrix-only learning over varying public states, priors and off-path targets.

Internal validation of full-horizon lower backups. The sampled shortfalls
are local checks. They cannot certify security at all histories.
"""

import argparse
import json
from pathlib import Path

import torch

from oslqg_bench.lq.dual_actor import DualActor, branch_loss
from oslqg_bench.lq.dual_columns import ColumnActor
from oslqg_bench.lq.dual_exchange import initialize, solve
from oslqg_bench.lq.dual_scalar import backward

from .dual_mixed import shift_game


def samples(g, k, n, rng):
    x = torch.zeros(n, len(g.A), dtype=torch.double)
    A, B, D = [torch.tensor(a) for a in (g.A, g.B1, g.B2)]
    for _ in range(k):
        u = torch.randn(n, B.size(1), generator=rng, dtype=x.dtype)
        v = torch.randn(n, D.size(1), generator=rng, dtype=x.dtype)
        x = x @ A.T + u @ B.T + v @ D.T
    # Include the zero-deviation state as well as independent continuous deviations.
    x[0] = 0
    z = torch.randn(n, len(g.Q), generator=rng, dtype=x.dtype)
    z[0] = 0
    p = torch.rand(n, len(g.Q), generator=rng, dtype=x.dtype)
    p[0] = 1
    return x, z, p / p.sum(-1, keepdim=True)


@torch.no_grad()
def check(g, stages, actor):
    rng = torch.Generator().manual_seed(44301)
    report = []
    for k, st in enumerate(stages):
        x, z, p = samples(g, k, 16, rng)
        if isinstance(actor, ColumnActor):
            loss, w, y, v = actor(st, k, x, z if k else p)
            if k:
                torch.testing.assert_close((w[:, :, None] * y).sum(1), z)
            else:
                z = torch.zeros_like(z)
        else:
            if not k:
                z = actor.root(x, p)
            loss, w, y, v = branch_loss(actor, st, k, x, z)
            torch.testing.assert_close((w[:, :, None] * y).sum(1), z)
        gap = []
        for a, t, b, l in zip(
            x.numpy(), z.numpy(), p.numpy(), loss.numpy(), strict=True
        ):
            oracle = st.pricing(a)
            if k:
                exact = solve(oracle, t, tol=1e-8, vertices=True)
                err = l - exact.upper
            else:
                err = l - b @ t + initialize(oracle, b).lower
            if err < -2e-8:
                raise ArithmeticError("Inconsistent dual upper bound")
            gap.append(float(err))
        report.append(
            {
                "mean": sum(gap) / len(gap),
                "max": max(gap),
                "zero": gap[0],
                "weights": w[0].tolist(),
                "actions": v[0].tolist(),
            }
        )
    return report


def train(
    out, seed, steps, *, interior=False, separate=False, spread=False, columns=False
):
    g = shift_game()
    stages = backward(g)
    torch.manual_seed(seed)
    actor = DualActor(
        len(g.A), len(g.Q), len(stages), interior=interior, separate=separate
    ).double()
    if columns:
        torch.manual_seed(seed)
        actor = ColumnActor(len(g.A), len(g.Q), len(stages)).double()
    if spread:
        actor.spread_initial_offsets(len(g.Q) ** 0.5)
    opt = torch.optim.Adam(actor.parameters(), lr=0.003)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=1e-6)
    rng = torch.Generator().manual_seed(seed + 8500)
    for j in range(steps + 1):
        if j % 100 == 0 or j == steps:
            report = check(g, stages, actor)
            with (out / f"history-{seed}-{j}.pt").open("xb") as f:
                torch.save(
                    {
                        "columns": columns,
                        "spread": spread,
                        "interior": interior,
                        "separate": separate,
                        "model": actor.state_dict(),
                        "optimizer": opt.state_dict(),
                        "scheduler": schedule.state_dict(),
                        "rng": rng.get_state(),
                        "report": report,
                    },
                    f,
                )
            print(
                json.dumps({"step": j, "report": report}, allow_nan=False), flush=True
            )
        if j == steps:
            break
        k = j % len(stages)
        x, z, p = samples(g, k, 12, rng)
        opt.zero_grad(set_to_none=True)
        if columns:
            loss, *_ = actor(stages[k], k, x, z if k else p)
        else:
            if k == 0:
                z = actor.root(x, p)
            loss, *_ = branch_loss(actor, stages[k], k, x, z)
            if k == 0:
                loss = loss - (p * z).sum(-1)
        loss.mean().backward()
        torch.nn.utils.clip_grad_norm_(actor.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        schedule.step()


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("output", type=Path)
    a.add_argument("--steps", type=int, default=2000)
    a.add_argument("--seed", type=int, default=0)
    a.add_argument("--interior", action="store_true")
    a.add_argument("--separate", action="store_true")
    a.add_argument("--spread", action="store_true")
    a.add_argument("--columns", action="store_true")
    args = a.parse_args()
    if args.columns and (args.spread or args.interior or args.separate):
        a.error("Choose a single actor")
    args.output.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(1)
    train(
        args.output,
        args.seed,
        args.steps,
        interior=args.interior,
        separate=args.separate,
        spread=args.spread,
        columns=args.columns,
    )
