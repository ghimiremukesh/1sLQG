"""Diagnostics for the full and reduced Hexner trees. No simulator or re-solving."""

import argparse
import json
import resource
import sys
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import torch

from oslqg_bench.lq.config.base_config import GameConfig
from oslqg_bench.lq.games.hexner_game import HexnerGame
from oslqg_bench.lq.outer_opt.amortized_alpha import (
    AmortizedAlphaConfig,
    AmortizedAlphaParam,
)
from oslqg_bench.lq.outer_opt.amortized_alpha import (
    primal_objective_from_alpha as primal,
)
from oslqg_bench.lq.tree.indexing import FullIaryTreeIndexer

ROOT = Path(__file__).resolve().parents[1]
DT = torch.float64


def hexner(k):
    return HexnerGame(GameConfig(K=k, T=1.0, dtype=DT, device="cpu"))


def reference(k):
    """Unit posterior-mean innovation costs, indexed by P1's move. Last entry = privacy."""
    dt = 1 / k
    b = (k - torch.arange(k, dtype=DT) - 0.5) * dt**2
    tail = torch.cat([b.square().flip(0).cumsum(0).flip(0), b.new_zeros(1)])
    r = b.new_tensor([0.05, 0.025, 0.1]) * dt
    d = r / (r + tail[:, None])
    return d[0], d[:, 1] - d[:, 2], torch.cat([d[:-1, 1] - d[1:, 2], b.new_zeros(1)])


def evaluate(game, alpha, x, p):
    k = game.cfg.K
    d, wp, ws = reference(k)
    z = x.reshape(2, 4)
    error = z[:, :2] + z[:, 2:] - torch.stack([p.new_zeros(()), p[1] - p[0]])
    base = (error.square() * d[torch.tensor([[0, 1], [0, 2]])]).sum(1)
    base = base[0] - base[1]
    loss, info = primal(
        game, alpha, FullIaryTreeIndexer(2, k), x, p, return_details=True
    )
    bt = info["belief_tree"]
    increments = []
    for j in range(k):
        change = bt.beliefs[j + 1][:, 1] - bt.beliefs[j][:, 1].repeat_interleave(2)
        increments.append(4 * bt.lambda_node[j + 1] @ change.square())
    increments.append(4 * bt.lambda_node[-1] @ bt.beliefs[-1].prod(1))
    w = torch.stack(increments)
    torch.testing.assert_close(w.sum(), 4 * p.prod(), atol=1e-9, rtol=0)
    torch.testing.assert_close(loss, base + w @ wp, atol=1e-9, rtol=0)
    return {
        "primal_value": loss.item(),
        "primal_gap": (w @ (wp - wp.min())).item(),
        "simultaneous_branch_gap": (w @ (ws - ws.min())).item(),
        "variance": w.tolist(),
    }


@torch.no_grad()
def checkpoints(path):
    game = hexner(10)
    x, p = game.default_initial_state(), game.default_prior()
    manifest = json.loads((ROOT / "results/simultaneous/hexner/run.json").read_text())
    ck = ROOT / manifest["checkpoint"]
    assert sha256(ck.read_bytes()).hexdigest() == manifest["checkpoint_sha256"]
    logits = torch.load(ck, map_location="cpu", weights_only=True)["alpha_state_dict"][
        "logits"
    ]
    out = {"direct": evaluate(game, logits.double().softmax(-1), x, p)}
    if path:
        m = AmortizedAlphaParam(
            FullIaryTreeIndexer(2, 10),
            8,
            2,
            AmortizedAlphaConfig((64,), "silu"),
            dtype=DT,
        )
        state = torch.load(path, map_location="cpu", weights_only=True)
        m.load_state_dict(state["model_state_dict"])
        m.eval()
        out["sha256"] = sha256(path.read_bytes()).hexdigest()
        out["amortized"] = evaluate(game, m.single_alpha(x, p), x, p)
        g = torch.Generator().manual_seed(20261212)
        rows = []
        for _ in range(64):
            y = x.clone()
            y[[0, 1, 4, 5]] += 0.8 * torch.rand(4, generator=g, dtype=DT) - 0.4
            q = 0.05 + 0.9 * torch.rand((), generator=g, dtype=DT)
            prior = torch.stack([q, 1 - q])
            rows.append(evaluate(game, m.single_alpha(y, prior), y, prior))
        for name in ("primal_gap", "simultaneous_branch_gap"):
            v = x.new_tensor([row[name] for row in rows])
            out[name] = {
                "count": len(rows),
                "mean": v.mean().item(),
                "max": v.max().item(),
            }
    return out


def benchmark(k):
    game = hexner(k)
    idx = FullIaryTreeIndexer(2, k)
    torch.manual_seed(0)
    t = perf_counter()
    logits = torch.randn((k, 2**k, 2, 2), dtype=DT, requires_grad=True)
    loss = primal(game, logits.softmax(-1), idx)
    loss.backward()
    elapsed = perf_counter() - t
    assert torch.isfinite(logits.grad).all()
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return {
        "k": k,
        "seconds": elapsed,
        "peak_MiB": rss / (2**20 if sys.platform == "darwin" else 1024),
        "value": loss.item(),
        "gradient_norm": logits.grad.norm().item(),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--amortized", type=Path)
    parser.add_argument("--benchmark", type=int)
    args = parser.parse_args()
    torch.set_num_threads(1)
    print(
        json.dumps(
            benchmark(args.benchmark) if args.benchmark else checkpoints(args.amortized)
        )
    )
