"""Train and replay complete fixed-duration CartPole signaling trees on CPU."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn.functional import pad

from oslqg_bench.experiment import save_json
from oslqg_bench.planners import StateDirection
from oslqg_bench.rollout import scenario
from oslqg_bench.tasks import PlanningGame, make_task

from .lq_audit import DT, FullIaryTreeIndexer, primal
from .lq_private import informed, lower
from .timing import simultaneous

GRIDS = (5, 10)
SEEDS = range(5)
SCENARIOS = range(1200000, 1200100)


def held_task(task, k):
    """Compose native LQ transitions under a constant joint input per interval."""
    if k <= 0 or task.steps % k:
        raise ValueError("The decision grid must divide the native grid exactly.")
    n = task.nx
    m = task.nu
    h = task.steps // k
    aug = np.eye(n + 2 * m)
    aug[:n] = np.c_[task.A, task.B1, task.B2]
    transition = np.linalg.matrix_power(aug, h)
    return replace(
        task,
        steps=k,
        dt=h * task.dt,
        A=transition[:n, :n],
        B1=transition[:n, n : n + m],
        B2=transition[:n, n + m :],
    )


def game(k):
    if k not in GRIDS:
        raise ValueError("Unsupported CartPole grid")
    task = held_task(make_task("cartpole"), k)
    g = PlanningGame(task, k, "cpu").double()
    g.dtype = DT
    for a in ["A", "B1", "B2", "Q", "q", "c", "R", "S"]:
        getattr(g, a).copy_(torch.tensor(getattr(task, a), dtype=DT))
    assert g.cfg.T == 2.0
    return g


class SignalingNet(nn.Module):
    """One binary log odds for each type and public history, from the initial context."""

    def __init__(self, k):
        super().__init__()
        self.k = k
        self.norm = StateDirection()
        self.net = nn.Sequential(
            nn.Linear(6, 64),
            nn.SiLU(),
            nn.Linear(64, 64),
            nn.SiLU(),
            nn.Linear(64, (2**k - 1) * 2),
        )

    def forward(self, x, p):
        z = self.net(torch.cat((self.norm(x), p), dim=-1)).reshape(-1, 2)
        a = torch.stack([z, -z], dim=-1).mul(0.5).softmax(-1)
        return torch.stack(
            [
                pad(v, (0, 0, 0, 0, 0, 2**self.k - len(v)))
                for v in a.split([2**i for i in range(self.k)])
            ]
        )


def train(g, idx, seed):
    torch.manual_seed(seed)
    model = SignalingNet(g.cfg.K).double()
    opt = torch.optim.Adam(model.parameters(), lr=0.001)
    for update in range(300):
        rng = np.random.default_rng([seed, update, 3425])
        opt.zero_grad()
        for _ in range(16):
            x = g.A.new_tensor(rng.uniform(-0.05, 0.05, 4))
            prob = rng.choice([0.25, 0.5, 0.75])
            p = g.A.new_tensor([prob, 1 - prob])
            # Homogeneity permits direction weighting in training only.
            loss = primal(g, model(x, p), idx, model.norm(x), p) / 16
            loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
    return model


@torch.no_grad()
def evaluate(g, idx, model):
    P, r, c = informed(g)[-1]
    rows = []
    for i in SCENARIOS:
        spawn, prior, *_ = scenario(i)
        x = g.A.new_tensor(np.random.default_rng(spawn).uniform(-0.05, 0.05, 4))
        p = g.A.new_tensor(prior)
        alpha = model(x, p)
        val = primal(g, alpha, idx, x, p).item()
        # Re-solve controls with the same split law and a single P2 move per parent.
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
        "task": "cartpole",
        "objective": "primal",
        "K": k,
        "T": g.cfg.T,
        "seed": seed,
        "updates": 300,
        "contexts": 16,
    }
    if not replay:
        model = train(g, idx, seed)
        with path.open("xb") as f:
            torch.save(dict(**cfg, weights=model.state_dict()), f)
    ck = torch.load(path, map_location="cpu", weights_only=True)
    if not all(ck.get(key) == value for key, value in cfg.items()):
        raise ValueError(f"Wrong checkpoint configuration in {path}")
    model = SignalingNet(k).double()
    model.load_state_dict(ck["weights"])
    rows = evaluate(g, idx, model.eval())
    return {
        "k": k,
        "seed": seed,
        "sha256": sha256(path.read_bytes()).hexdigest(),
        "rows": rows,
    }


def summarize(records, seconds=2.0):
    summary = []
    for k in GRIDS:
        rows = [r for d in records if d["k"] == k for r in d["rows"]]
        gaps = np.array([r["primal"] - r["lower"] for r in rows])
        diff = np.array([r["primal"] - r["immediate"] for r in rows])
        summary.append(
            {
                "k": k,
                "seconds": seconds,
                "seeds": len(SEEDS),
                "contexts": len(SCENARIOS),
                "mean_gap_bound": float(gaps.mean()),
                "max_gap_bound": float(gaps.max()),
                "mean_vs_immediate": float(diff.mean()),
                "max_abs_vs_immediate": float(abs(diff).max()),
                "min_root_separation": min(r["separation"] for r in rows),
                "better_than_pooling": sum(r["primal"] < r["pool"] for r in rows),
            }
        )
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument(
        "--replay", action="store_true", help="Load all ten existing checkpoints"
    )
    ap.add_argument("--workers", type=int, choices=range(1, 9), default=1)
    args = ap.parse_args()
    if not args.replay:
        args.root.mkdir(parents=True, exist_ok=False)
    jobs = [(args.root, k, s, args.replay) for k in reversed(GRIDS) for s in SEEDS]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        records = list(pool.map(run, jobs))
    summary = summarize(records)
    save_json(args.root / "cartpole-scores.json", {"summary": summary, "runs": records})
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
