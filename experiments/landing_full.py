"""Full-duration public-branch LQ games with type-dependent terminal weights."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from torch import nn

from oslqg_bench.engines import flight_starts
from oslqg_bench.experiment import checkpoint_id, save_json
from oslqg_bench.rollout import scenario
from oslqg_bench.tasks import PlanningGame, make_task

from .cartpole_full import GRIDS, SCENARIOS, SEEDS, SignalingNet, held_task, summarize
from .lq_audit import DT, FullIaryTreeIndexer, primal
from .lq_private import informed, lower
from .timing import simultaneous


def game(k):
    if k not in GRIDS:
        raise ValueError("Expected five or ten decisions")
    task = held_task(make_task("flight-landing"), k)
    g = PlanningGame(task, k, "cpu").double()
    g.dtype = DT
    for key in ("A", "B1", "B2", "R", "S", "Q", "q", "c"):
        getattr(g, key).copy_(torch.tensor(getattr(task, key), dtype=DT))
    assert np.isclose(g.cfg.T, 3) and not torch.equal(g.Q[0], g.Q[1])
    return g


def state(spawn):
    return torch.tensor(
        np.c_[flight_starts(spawn), np.zeros((2, 3))].flatten(), dtype=DT
    )


class InitialPositions(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer(
            "center", torch.tensor([-0.32, -0.55, 0.75, 0.32, -0.55, 0.75], dtype=DT)
        )

    def forward(self, x):
        # Initial velocities are zero. Rescale only the policy inputs.
        return (torch.cat([x[:3], x[6:9]]) - self.center) / 0.04


class LandingNet(SignalingNet):
    def __init__(self, k):
        super().__init__(k)
        self.norm = InitialPositions()
        self.net[0] = nn.Linear(8, 64)


def train(g, idx, seed):
    torch.manual_seed(seed)
    model = LandingNet(g.cfg.K).double()
    opt = torch.optim.Adam(model.parameters(), lr=0.001)
    start = monotonic()
    for update in range(300):
        rng = np.random.default_rng([seed, update, 9807])
        opt.zero_grad()
        for _ in range(16):
            x = state(int(rng.integers(2**31)))
            prob = rng.choice([0.25, 0.5, 0.75])
            p = x.new_tensor([prob, 1 - prob])
            loss = primal(g, model(x, p), idx, x, p) / 16
            loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        if update in (0, 9) or (update + 1) % 50 == 0:
            print(
                "K",
                g.cfg.K,
                "seed",
                seed,
                "update",
                update + 1,
                "seconds",
                round(monotonic() - start, 2),
                flush=True,
            )
    return model


@torch.no_grad()
def evaluate(g, idx, model):
    P, r, c = informed(g)[-1]
    rows = []
    for i in SCENARIOS:
        spawn, prior, *_ = scenario(i)
        x = state(spawn)
        p = x.new_tensor(prior)
        alpha = model(x, p)
        val = primal(g, alpha, idx, x, p).item()
        sim = simultaneous(g, alpha, x, p)[0].item()
        immediate = (p @ (0.5 * (P @ x) @ x + r @ x + c)).item()
        pool = primal(g, alpha.new_full(alpha.shape, 0.5), idx, x, p).item()
        lo = lower(g, x, p).item()
        if min(val, sim, immediate, pool) < lo - 1e-10:
            raise ArithmeticError(f"Lower bound failed at scenario {i}")
        rows.append(
            {
                "i": i,
                "primal": val,
                "transfer": sim,
                "immediate": immediate,
                "pool": pool,
                "lower": lo,
                "separation": abs(alpha[0, 0, 0, 0] - alpha[0, 0, 1, 0]).item(),
            }
        )
    return rows


def run(job):
    root, k, seed, replay = job
    torch.set_num_threads(1)
    g = game(k)
    idx = FullIaryTreeIndexer(2, k)
    path = root / f"k{k}-seed{seed}.pt"
    cfg = {
        "task": "flight-landing",
        "objective": "primal",
        "K": k,
        "T": 3.0,
        "seed": seed,
        "updates": 300,
        "contexts": 16,
    }
    if not replay and not path.exists():
        model = train(g, idx, seed)
        tmp = path.with_suffix(".part")
        torch.save({**cfg, "weights": model.state_dict()}, tmp)
        tmp.replace(path)
    ck = torch.load(path, map_location="cpu", weights_only=True)
    if not all(ck.get(key) == value for key, value in cfg.items()):
        raise ValueError(f"Wrong checkpoint configuration in {path}")
    model = LandingNet(k).double()
    model.load_state_dict(ck["weights"])
    return {
        "k": k,
        "seed": seed,
        "sha256": checkpoint_id(path),
        "rows": evaluate(g, idx, model.eval()),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("--replay", action="store_true")
    ap.add_argument("--workers", type=int, choices=range(1, 9), default=1)
    args = ap.parse_args()
    args.root.mkdir(parents=True, exist_ok=True)
    jobs = [(args.root, k, s, args.replay) for k in reversed(GRIDS) for s in SEEDS]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        records = list(pool.map(run, jobs))
    summary = summarize(records, seconds=3.0)
    for row in summary:
        trials = [r for d in records if d["k"] == row["k"] for r in d["rows"]]
        row["better_than_immediate"] = sum(r["primal"] < r["immediate"] for r in trials)
        for field in ("primal", "pool", "immediate"):
            row["mean_" + field] = float(np.mean([r[field] for r in trials]))
    save_json(args.root / "landing-scores.json", {"summary": summary, "runs": records})
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
