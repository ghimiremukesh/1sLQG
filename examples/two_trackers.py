"""Train a small signaling tree and score a simultaneous pair on CPU."""

import torch

from experiments.hexner_pair import informed_infimum, rollout
from experiments.p1_homing import probabilities
from oslqg_bench.lq import GameConfig
from oslqg_bench.lq.dual_pure import PurePolicy
from oslqg_bench.lq.games.base_lq_game import BaseLQGame
from oslqg_bench.lq.primal_response import best_response, fixed_tree


class Trackers(BaseLQGame):
    """Two positions, one command per player, and a target known only to P1."""

    def __init__(self):
        super().__init__(GameConfig(dx1=1, dx2=1, du=1, dv=1, K=3, T=1., dtype=torch.float64))
        eye = torch.eye(2, dtype=self.dtype)
        self.register_buffer("_A", eye)
        self.register_buffer("_B1", self.cfg.tau * eye[:, :1])
        self.register_buffer("_B2", self.cfg.tau * eye[:, 1:])
        self.register_buffer("_R", eye.new_full((2, 1, 1), 0.2))
        self.register_buffer("_S", eye.new_full((2, 1, 1), 0.8))
        # Terminal cost (x1 - target)^2 - (x2 - target)^2, target = -1 or 1.
        self.register_buffer("_Q", eye.new_tensor([[2., 0.], [0., -2.]]).repeat(2, 1, 1))
        self.register_buffer("_q", eye.new_tensor([[2., -2.], [-2., 2.]]))
        self.register_buffer("_c", eye.new_zeros(2))

    def default_initial_state(self):
        return self.A.new_tensor([-0.25, 0.25])

    def default_prior(self):
        return self.A.new_tensor([0.5, 0.5])


def run():
    torch.set_num_threads(1)
    torch.manual_seed(0)
    g = Trackers()
    x, p = g.default_initial_state(), g.default_prior()
    depth = g.cfg.K
    # An independent two-label distribution per internal node and type.
    logits = torch.nn.Parameter(0.1 * torch.randn(2**depth - 1, 2, 2, dtype=g.dtype))
    opt = torch.optim.Adam([logits], lr=0.1)
    p2 = PurePolicy(g)
    low = informed_infimum(g, p2, x, p).item()
    for step in range(101):
        alpha = probabilities(logits, depth)
        beliefs, _, solution = fixed_tree(g, alpha, p)
        primal = solution.value_at_root(x)
        if step in (0, 100):
            # P2 must choose one command before seeing the current signal.
            response = best_response(g, alpha.detach(), x, p)
            cost = rollout(g, alpha.detach(), response, x, p, p2).item()
            high = response.value
            assert low - 1e-10 <= cost <= high + 1e-10
            print(f"Step {step}: P1 gap {cost-low:.6g}, P2 gap {high-cost:.6g}, "
                  f"exploitability {(high-low)/2:.6g}")
            print("Posterior after each possible first signal:", beliefs.beliefs[1].detach().tolist())
        if step < 100:
            opt.zero_grad()
            primal.backward()
            opt.step()


if __name__ == "__main__":
    run()
