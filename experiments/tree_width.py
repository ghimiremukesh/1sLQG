"""Standalone two-move test of the tree solver with variable width.

Use W prototype labels for two payoff types. The example stores the last
two P2 commands and the final P1 command in a linear shift register.
"""

from math import sqrt

import torch

from oslqg_bench.lq.config.base_config import GameConfig
from oslqg_bench.lq.games.base_lq_game import BaseLQGame
from oslqg_bench.lq.outer_opt.amortized_alpha import primal_objective_from_alpha
from oslqg_bench.lq.tree.indexing import FullIaryTreeIndexer


class WidthGame(BaseLQGame):
    def __init__(self):
        super().__init__(
            GameConfig(I=2, dx1=2, dx2=4, du=2, dv=2, K=2, T=2, dtype=torch.float64)
        )
        eye = torch.eye(6, dtype=self.dtype)
        A = torch.zeros_like(eye)
        A[4:, 2:4] = eye[:2, :2]
        self.register_buffer("_A", A)
        self.register_buffer("_B1", eye[:, :2])
        self.register_buffer("_B2", eye[:, 2:4])
        self.register_buffer(
            "_R", torch.diag_embed(eye.new_tensor([[0.5, 1.5], [1.5, 0.5]]))
        )
        self.register_buffer("_S", eye[:2, :2].repeat(2, 1, 1))
        Q = torch.zeros_like(eye)
        Q[4, 0], Q[4, 1] = 1.0, -1.0
        self.register_buffer("_Q", (Q + Q.T).repeat(2, 1, 1))
        self.register_buffer(
            "_q",
            eye.new_tensor([[m, m, m * sqrt(8 / 3), 0, -2 / 3, m] for m in (-1, 1)]),
        )
        self.register_buffer("_c", eye.new_zeros(2))

    def default_prior(self):
        return self.A.new_full((2,), 0.5)

    def default_initial_state(self):
        return self.A.new_zeros(6)


def tree(game, conditional):
    """Pool on move one. Each row of conditional splits one type on move two."""
    row = game.A.new_tensor(conditional)
    if (
        row.ndim != 2
        or row.shape[0] != 2
        or not torch.all(row >= 0)
        or not torch.allclose(row.sum(1), game.A.new_ones(2))
    ):
        raise ValueError("Expected one probability row for each of the two types")
    idx = FullIaryTreeIndexer(row.shape[1], game.cfg.K)
    alpha = game.A.new_zeros((idx.K, idx.max_nodes_per_depth, game.I, idx.I))
    alpha[0, 0, :, 0] = 1
    alpha[1, : idx.node_count(1)] = row
    return idx, alpha


def closed_form(m, t):
    """Optimized last edge, indexed by posterior mean and P2's first command."""
    d = 1 - m**2 / 4
    return m**2 * (4 / 3 - 1 / d) + t[0] * (m**2 / d - 2 / 3) + t[1] * m - t[0] ** 2 / d


if __name__ == "__main__":
    game = WidthGame()
    for name, conditional in [
        ("Pool", [[1], [1]]),
        ("Reveal", [[1, 0], [0, 1]]),
        ("Three labels", [[0.5, 0.5, 0], [0, 0.5, 0.5]]),
    ]:
        idx, alpha = tree(game, conditional)
        value = primal_objective_from_alpha(game, alpha, idx)
        print(f"{name:12} ordered cost {float(value):.10f}")
