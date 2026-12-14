import pytest
import torch

from experiments.dual_mixed import shift_game
from oslqg_bench.lq.atomic import mix
from oslqg_bench.lq.dual_columns import ColumnActor, master
from oslqg_bench.lq.dual_scalar import backward


@pytest.mark.parametrize("types", [2, 3, 5])
def test_lp_envelope(types):
    g = torch.Generator().manual_seed(14)

    def draw(*dims):
        return torch.randn(*dims, dtype=torch.double, generator=g)

    b = torch.eye(types, dtype=torch.double)[None] + draw(2, types, types) * 0.02
    z = draw(2, types) * 0.02
    assert torch.autograd.gradcheck(
        lambda a, b: master(a, b)[0], (z.requires_grad_(), b.requires_grad_())
    )
    z = z.detach() * 200
    t, w, y = master(z, b)
    torch.testing.assert_close((w[:, :, None] * y).sum(1), z)
    for i, row in enumerate(b.detach().numpy()):
        assert t[i].item() == pytest.approx(mix(row, z[i].numpy()).value)


def test_network_on_mixed_stage():
    torch.manual_seed(3)
    model = ColumnActor(8, 2, 4).double()
    stage = backward(shift_game())[1]
    x = torch.zeros(16, 8, dtype=torch.double)
    z = torch.linspace(-2.0, 2.0, 32, dtype=x.dtype).view(2, 16).T
    t, _w, y, v = model(stage, 1, x, z)
    u, _, a, b = model(stage, 1, x, z + 2)
    torch.testing.assert_close(u, t + 2)
    torch.testing.assert_close(a, y + 2)
    torch.testing.assert_close(v, b)
    t.mean().backward()
    assert all(torch.isfinite(t.grad).all() for t in model.heads[1].parameters())


def test_identity_proposal_improves_finite_master():
    from oslqg_bench.lq.dual_exchange import solve

    torch.manual_seed(5)
    actor = ColumnActor(8, 2, 4).double()
    stage = backward(shift_game())[1]
    x = torch.zeros(7, 8, dtype=torch.double)
    z = torch.randn(7, 2, dtype=x.dtype)
    t, _, _, _ = actor(stage, 1, x, z)
    a, w, y, v = actor(stage, 1, x, z, include_identity=True)
    assert (a <= t + 1e-10).all() and ((w > 0).sum(1) <= 2).all()
    torch.testing.assert_close((w[..., None] * y).sum(1), z)
    for i in range(len(z)):
        exact = solve(stage.pricing(x[i].numpy()), z[i].numpy(), vertices=True)
        assert a[i].item() >= exact.lower - 1.0e-8


def test_hidden_duplicate_actions_cannot_disclose_label():
    from experiments.dual_replay import run

    g = shift_game()

    # Two distinct internal targets at move 2, identical public command.
    # At move 3 the two targets lead to different v3. P1 must pick u2
    # from the public history, before seeing v3.
    def actor(stage, k, x, z, include_identity):
        w = x.new_tensor([[0.5, 0.5] if k == 2 else [1.0, 0.0]])
        v = x.new_zeros(1, 2, 1)
        if k == 1:
            v += 1.0
        if k == 3:
            v += 4 * (z[0, 0] - z[0, 1]) * x[0, 0]
        y = z[:, None].expand(1, 2, 2).clone()
        if k == 2:
            y += x.new_tensor([[[0.25, -0.25], [-0.25, 0.25]]])
        return 0.0, w, y, v

    paths = [(0.0, 0.0, a, 0.0) for a in (-1.0, 0.0, 1.0)]
    values = run(actor, g, [None] * 4, paths, torch.tensor([0.5, 0.5]), False)
    torch.testing.assert_close(values, values.new_tensor([-6.5, -4.5]))
