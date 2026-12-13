"""Directly optimize one signaling tree for a single state and prior. No network."""

import argparse

import torch

from oslqg_bench.engines import make_engine
from oslqg_bench.experiment import save_json
from oslqg_bench.lq.outer_opt.amortized_alpha import primal_objective_from_alpha
from oslqg_bench.lq.tree.indexing import FullIaryTreeIndexer
from oslqg_bench.rollout import scenario
from oslqg_bench.tasks import PlanningGame, make_task


def solve(task_name, index, steps, seeds, bullet_substeps=False):
    task = make_task(task_name, bullet_substeps=bullet_substeps)
    reset, p, kind, *_ = scenario(index)
    engine = make_engine(task)
    try:
        x = engine.reset(reset, kind).copy()
    finally:
        engine.close()
    game = PlanningGame(task, 4, "cpu").double()
    game.dtype = torch.float64
    tree = FullIaryTreeIndexer(2, 4)
    state = game.A.new_tensor(x)
    prior = game.A.new_tensor(p)

    def record(alpha):
        loss, details = primal_objective_from_alpha(
            game, alpha, tree, state, prior, return_details=True
        )
        sol = details["riccati_solution"]
        raw = sol.K_u[0][0] @ state + sol.kappa_u[0][0]
        return {
            "value": float(loss.detach()),
            "alpha": alpha[0, 0].tolist(),
            "posterior": details["belief_tree"].beliefs[1].tolist(),
            "raw": raw.tolist(),
            "mean_control": (alpha[0, 0] @ raw).tolist(),
        }

    shape = (4, tree.max_nodes_per_depth, 2, 2)
    pooled = state.new_full(shape, 0.5)
    reveal = pooled.clone()
    reveal[0, 0] = torch.eye(2)
    result = {
        "task": task_name,
        "bullet_substeps": bullet_substeps,
        "scenario": index,
        "x": x.tolist(),
        "prior": p.tolist(),
        "immediate": record(reveal),
        "pooled": record(pooled),
        "runs": [],
    }
    for seed in range(seeds):
        generator = torch.Generator().manual_seed(seed)
        z = (
            0.1 * torch.randn(shape, generator=generator, dtype=game.dtype)
        ).requires_grad_()
        opt = torch.optim.Adam([z], lr=0.05)
        curve = {}
        for i in range(steps + 1):
            alpha = z.softmax(-1)
            if i in (0, 50, 100, 300, steps):
                curve[i] = record(alpha.detach())
            if i < steps:
                opt.zero_grad()
                loss = primal_objective_from_alpha(game, alpha, tree, state, prior)
                loss.backward()
                opt.step()
        result["runs"].append(
            {"seed": seed, "curve": curve, "alpha": alpha.detach().tolist()}
        )
        print(
            task_name,
            seed,
            result["immediate"]["value"],
            result["pooled"]["value"],
            curve[steps]["value"],
            curve[steps]["alpha"],
            flush=True,
        )
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--task",
        choices=[
            "cartpole",
            "navigation",
            "flight-bullet",
            "flight-landing",
            "manipulation",
        ],
        required=True,
    )
    ap.add_argument(
        "--scenario",
        type=int,
        default=next(i for i in range(900000, 900030) if scenario(i)[1][0] == 0.5),
    )
    ap.add_argument("--bullet-substeps", action="store_true")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--updates", type=int, default=900)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    torch.set_num_threads(1)
    save_json(
        args.output,
        solve(args.task, args.scenario, args.updates, args.seeds, args.bullet_substeps),
    )
