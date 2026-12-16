"""Fit the full tree with projected Riccati and the signaling envelope."""

import ctypes
import sys
import time

import numpy as np
import torch

from .triangle import OUT, STEPS, I, K, Triangle, fixed_tree, probs

lib = ctypes.CDLL(str((OUT / "projected.so").resolve()))
lib.gradient.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
lib.gradient.restype = ctypes.c_double


def compute(z):
    assert (I, K) == (3, 10) and z.shape == (29524, 3, 3)
    assert z.is_contiguous() and z.dtype == torch.float64 and z.device.type == "cpu"
    a = z.detach().softmax(-1)
    grad = torch.empty_like(a)
    value = lib.gradient(a.data_ptr(), grad.data_ptr())
    assert np.isfinite(value)
    return value, grad


def initialize(seed):
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(seed)
    return torch.nn.Parameter(0.1 * torch.randn((I**K - 1) // (I - 1), I, I))


def check(z):
    g = Triangle()
    v, grad = compute(z)
    loss = fixed_tree(g, probs(z), g.default_prior())[2].value_at_root(
        g.default_initial_state()
    )
    ref = torch.autograd.grad(loss, z)[0]
    torch.testing.assert_close(grad, ref, atol=1e-12, rtol=1e-9)
    assert abs(v - loss.item()) < 1e-12
    print(
        "objective",
        v,
        "errors",
        abs(v - loss.item()),
        float((grad - ref).abs().max()),
        flush=True,
    )


def fit(seed):
    z = initialize(seed)
    opt = torch.optim.Adam([z], lr=0.05)
    start = time.monotonic()
    data = {}
    for step in range(max(STEPS) + 1):
        v, z.grad = compute(z)
        if step in STEPS:
            data[str(step)] = z.detach().numpy().copy()
            print(seed, step, v, time.monotonic() - start, flush=True)
        if step < max(STEPS):
            opt.step()
    np.savez(OUT / f"weights-{seed}.npz", **data)


if __name__ == "__main__":
    if len(sys.argv) == 1:
        check(initialize(0))
        check(initialize(1) * 12)
    for seed in sys.argv[1:]:
        fit(int(seed))
