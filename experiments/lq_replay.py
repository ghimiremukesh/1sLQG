"""Optional deterministic replay against the separate legacy on-path trainer."""

import itertools
from unittest.mock import patch

import torch

from .lq_audit import DT, FullIaryTreeIndexer, hexner, primal

if __name__ == "__main__":
    from MPC_2p0s1.scripts.train_hexner_onpath_primal import _rollout_onpath_batch

    torch.set_num_threads(1)
    game = hexner(3)
    x, p = game.default_initial_state(), game.default_prior()
    paths = torch.tensor(list(itertools.product(range(2), repeat=4)))
    q = torch.tensor(0.8, dtype=DT, requires_grad=True)
    a = x.new_full((3, 8, 2, 2), 0.5)
    a[1] = q * torch.eye(2, dtype=DT) + (1 - q) * (1 - torch.eye(2, dtype=DT))
    loss, info = primal(game, a, FullIaryTreeIndexer(2, 3), x, p, return_details=True)
    sol = info["riccati_solution"]
    print("tree", sol.K_u[0][0] @ x + sol.kappa_u[0][0])

    class Fixed:
        def forward(self, x, belief, t):
            return a[round(t * 2), 0].expand(len(paths), -1, -1)

    controls = []
    step = game.step_dynamics

    def record(x, u, v):
        controls.append(u)
        return step(x, u, v)

    with (
        patch.object(game, "step_dynamics", side_effect=record),
        patch.object(
            torch, "multinomial", side_effect=[col[:, None] for col in paths.T[1:]]
        ),
    ):
        roll = _rollout_onpath_batch(
            game,
            Fixed(),
            x.expand(len(paths), -1),
            p.expand(len(paths), -1),
            None,
            True,
            False,
            type_indices=paths[:, 0],
        )
    print("sampled", controls[0][:4])
    assert torch.allclose(sol.kappa_u[0][0, :, 1], x.new_zeros(2))
    assert controls[0][0, 1] < -1 and controls[0][2, 1] > 1
    expected = 0.5 * roll.sum_logprob.exp() @ roll.cost
    for f in (loss, expected):
        print(f.item(), torch.autograd.grad(f, q, retain_graph=True)[0].item())
