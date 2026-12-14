"""Replay a learned column policy from the original shift register.

Only lower-game deviation probes. A finite menu gives an upper estimate
of P2 security, never a certificate. At each stage the informed player
can choose a command after observing the current physical announcement.
"""

import argparse
import json
from pathlib import Path

import torch

from oslqg_bench.lq.dual_columns import ColumnActor
from oslqg_bench.lq.dual_scalar import backward

from .dual_mixed import shift_game


@torch.no_grad()
def run(actor, g, stages, paths, p, identity):
    A, B, D, R, S, Q, q, c = [
        torch.tensor(getattr(g, k), dtype=torch.double)
        for k in ("A", "B1", "B2", "R", "S", "Q", "q", "c")
    ]

    # Deduplicate prefixes of the finite deviation menu. P1 can choose
    # different completions following different public observations.
    def visit(k, x, latent, commands):
        if k == len(stages):
            return 0.5 * x @ Q @ x + q @ x + c
        public = {}
        for reach, z in latent:
            _, w, y, v = actor(
                stages[k], k, x[None], z[None], include_identity=identity
            )
            for j in range(len(w[0])):
                if w[0, j] == 0:
                    continue
                key = tuple(v[0, j].tolist())
                public.setdefault(key, []).append((reach * w[0, j], y[0, j]))
        expected = torch.zeros(len(p), dtype=x.dtype)
        for key, group in public.items():
            action = x.new_tensor(key)
            prob = sum(w for w, _ in group)
            values = []
            for a in sorted({seq[0] for seq in commands}):
                u = x.new_tensor([a])
                costs = 0.5 * g.cfg.tau * (u @ R @ u - action @ S @ action)
                nxt = A @ x + B @ u + D @ action
                posterior = [(w / prob, y - costs) for w, y in group]
                future = visit(
                    k + 1, nxt, posterior, [seq[1:] for seq in commands if seq[0] == a]
                )
                values.append(costs + future)
            expected += prob * torch.stack(values).min(0).values
        return expected

    return visit(0, A.new_zeros(A.size(0)), [(1.0, p)], paths)


def test_menu(directory, seed, step):
    torch.set_num_threads(1)
    g = shift_game()
    stages = backward(g)
    actor = ColumnActor(len(g.A), len(g.Q), len(stages)).double()
    ck = torch.load(directory / f"history-{seed}-{step}.pt", weights_only=True)
    if not ck["columns"]:
        raise ValueError("Expected a frozen column model")
    actor.load_state_dict(ck["model"])
    actor.eval()
    paths = [(0.0,) * 4] + [
        tuple(a if i == k else 0.0 for i in range(4))
        for k in range(4)
        for a in (-2.0, -1.0, -0.5, -0.125, 0.125, 0.5, 1.0, 2.0)
    ]
    for a in (0.25, 0.5, 0.75):
        p = torch.tensor([a, 1 - a], dtype=torch.double)
        r = run(actor, g, stages, paths, p, False)
        adjusted = run(actor, g, stages, paths, p, True)
        print(
            json.dumps(
                {
                    "seed": seed,
                    "prior": a,
                    "cost": float(p @ r),
                    "with_identity": float(p @ adjusted),
                    "typewise": r.tolist(),
                    "reference": -0.5 + 0.75 * abs(1 - 2 * a),
                },
                allow_nan=False,
            ),
            flush=True,
        )


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("folder", type=Path)
    a.add_argument("--seed", type=int, required=True)
    a.add_argument("--step", type=int, default=2000)
    args = a.parse_args()
    test_menu(args.folder, args.seed, args.step)
