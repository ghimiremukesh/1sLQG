"""Independent checks of the direct and reduced landing objectives."""
import pytest
import torch

from experiments.landing_match import (
    DroneLanding, direct, fixed_signals, fixed_tree, initial_logits,
    ordered_controls, probabilities, score,
)


def test_equal_initial_values_gradients_and_simultaneous_response():
    torch.set_num_threads(1)
    g = DroneLanding()
    x, p = g.default_initial_state(), g.default_prior()
    z = initial_logits(g, 0, False).requires_grad_()
    _, _, sol = fixed_tree(g, probabilities(z, 10), p)
    controls = ordered_controls(g, sol).detach().requires_grad_()
    value = direct(g, z, controls)
    reduced = sol.value_at_root(x)
    torch.testing.assert_close(value, reduced, rtol=0, atol=1e-11)
    dz, dc = torch.autograd.grad(value, (z, controls))
    torch.testing.assert_close(dc, torch.zeros_like(dc), rtol=0, atol=1e-12)
    torch.testing.assert_close(dz, torch.autograd.grad(reduced, z)[0], rtol=0, atol=1e-12)
    scored = score(g, z, controls)["B"]
    # The feedback law reacts to past encoding shifts. The edge table cannot.
    # With vanishing displacement the two executions must coincide.
    assert score(g, z, controls, delta=1e-10)["B"] == pytest.approx(
        score(g, z, delta=1e-10)["B"], abs=1e-10, rel=0
    )
    changed = controls.detach().clone()
    changed[..., 3:] += 10
    assert score(g, z, changed)["B"] == scored
    changed[..., 0] += 0.1
    assert abs(score(g, z, changed)["B"] - scored) > 1e-4


def test_fixed_laws_use_different_information():
    fixed = fixed_signals(DroneLanding())
    assert fixed["immediate"]["gap_lower"] > 0
    assert fixed["immediate"]["B"] < fixed["pooling"]["B"]
