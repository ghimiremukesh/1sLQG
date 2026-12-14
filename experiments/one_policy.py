"""Unbounded neural one-atom execution on completed information."""

import numpy as np


def command(a, w, t, x, z):
    F = a.base[t]
    A = w[t, : a.d * (a.n + 2)].reshape(-1, a.d)
    B = w[t, a.d * (a.n + 2) :].reshape(-1, a.m)
    hidden = np.tanh(
        (x - a.center[t]) / a.scale[t] @ A[:-2]
        + (z[:, 1:] - z[:, :1]) / a.money * A[-2]
        + A[-1]
    )
    return x @ F[:, :-1].T + F[:, -1] + (hidden @ B[:-1] + B[-1]) * a.vscale
