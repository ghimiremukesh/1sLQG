"""Replay the nominal three-dimensional landing game on the full primal tree."""

import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch

from oslqg_bench.lq.config.base_config import GameConfig
from oslqg_bench.lq.games.base_lq_game import BaseLQGame
from oslqg_bench.lq.outer_opt.amortized_alpha import (
    AmortizedAlphaConfig,
    AmortizedAlphaParam,
    primal_objective_from_alpha,
)
from oslqg_bench.lq.tree.indexing import FullIaryTreeIndexer

from . import coupled_tree as ct

DATA = Path(__file__).resolve().parents[1] / "docs/results/landing-nominal.npz"


class DroneLanding(BaseLQGame):
    """Each drone has state (position, velocity) and held acceleration."""

    def __init__(self):
        cfg = GameConfig(
            dx1=6,
            dx2=6,
            du=3,
            dv=3,
            K=10,
            T=1.0,
            dtype=torch.float64,
            device="cpu",
            u_min=-14,
            u_max=14,
            v_min=-14,
            v_max=14,
        )
        super().__init__(cfg)
        eye = torch.eye(3, dtype=self.dtype)
        A = torch.eye(6, dtype=self.dtype)
        A[:3, 3:] = cfg.tau * eye
        B = torch.cat([0.5 * cfg.tau**2 * eye, cfg.tau * eye])
        zero = torch.zeros_like(B)
        self.register_buffer("_A", torch.block_diag(A, A))
        self.register_buffer("_B1", torch.cat([B, zero]))
        self.register_buffer("_B2", torch.cat([zero, B]))
        for name, diag in [("_R", [0.025, 0.0125, 0.025]), ("_S", [0.01, 0.02, 0.01])]:
            self.register_buffer(name, torch.diag(eye.new_tensor(diag)).repeat(2, 1, 1))
        D = eye.new_tensor([[1, 20, 20, 20, 20, 20], [20, 1, 20, 20, 20, 20]])
        targets = eye.new_tensor([[-1, -1, 0, 0, 0, 0], [1, 1, 0, 0, 0, 0]])
        signed = 2 * torch.cat([D, -D], dim=1)
        self.register_buffer("_Q", torch.diag_embed(signed))
        self.register_buffer("_q", -signed * targets.repeat(1, 2))
        self.register_buffer("_c", eye.new_zeros(2))

    def default_initial_state(self):
        return self.A.new_tensor([-1, 0, 1, 0, 0, 0, 1, 0, 1, 0, 0, 0])

    def default_prior(self):
        return self.A.new_full((2,), 0.5)


@torch.no_grad()
def extract(path, output):
    game = DroneLanding()
    idx = FullIaryTreeIndexer(2, game.cfg.K)
    model = AmortizedAlphaParam(
        idx, 12, 2, AmortizedAlphaConfig((64,), "silu"), dtype=game.dtype
    )
    state = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(state["model_state_dict"])
    model.eval()
    z = model.forward_logits(game.default_initial_state(), game.default_prior())[0]
    packed = torch.cat([a[: 2**k] for k, a in enumerate(z)])
    # Keep only one log odds per type at each actual history.
    with output.open("xb") as handle:
        np.savez_compressed(
            handle,
            log_odds=(packed[:, :, 0] - packed[:, :, 1]).numpy(),
            checkpoint_sha256=sha256(path.read_bytes()).hexdigest(),
            step=state["meta"]["step"],
        )


@torch.no_grad()
def audit(path=DATA):
    g = DroneLanding()
    n = g.cfg.K
    idx = FullIaryTreeIndexer(2, n)
    with np.load(path, allow_pickle=False) as doc:
        logits = np.stack([doc["log_odds"], np.zeros_like(doc["log_odds"])], axis=-1)
    if logits.shape != (2**n - 1, 2, 2):
        raise ValueError("Expected log odds at every internal history.")
    a = g.A.new_full((n, 2**n, 2, 2), 0.5)
    pooled = a.clone()
    immediate = a.clone()
    immediate[0, 0] = torch.eye(2)
    for k, level in enumerate(
        torch.from_numpy(logits).softmax(-1).split([2**i for i in range(n)])
    ):
        a[k, : len(level)] = level
    result = {
        name: primal_objective_from_alpha(g, policy, idx).item()
        for name, policy in [
            ("learned", a),
            ("immediate", immediate),
            ("pooled", pooled),
        ]
    }
    # Check the complete learned tree independently using the NumPy recursion.
    data = ct.Game(
        *(v.numpy() for v in (g.A, g.B1, g.B2, g.R, g.S, g.Q, g.q, g.c)), g.cfg.tau, n
    )
    root = ct.build_tree(data, logits, g.default_prior().numpy())
    other = ct.value(root, g.default_initial_state().numpy())
    np.testing.assert_allclose(result["learned"], other, atol=1e-10, rtol=0)
    return result


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.checkpoint:
        if not args.output:
            parser.error("Specify a fresh --output path for extraction.")
        extract(args.checkpoint, args.output)
    print(audit(args.output or DATA))
