"""Dual action selection from typewise continuation guarantees."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linprog


@dataclass(frozen=True)
class AtomicSplit:
    indices: np.ndarray
    probabilities: np.ndarray
    duals: np.ndarray
    value: float


def mix(guarantees, dual):
    """Minimize max_i(z_i-E[b_i]) over a finite menu of continuations.

    Each row gives guaranteed remaining costs for a single P2 action and
    continuation. A basic solution uses at most one action per type in total.
    The optimization is repeated at the actual public history.
    """
    b = np.asarray(guarantees, dtype=float)
    z = np.asarray(dual, dtype=float)
    if (
        b.ndim != 2
        or min(b.shape) < 1
        or z.shape != (b.shape[1],)
        or not np.isfinite(b).all()
        or not np.isfinite(z).all()
    ):
        raise ValueError("Expected finite action-by-type costs and one dual per type")
    n, m = b.shape
    res = linprog(
        np.r_[np.zeros(n), 1.0],
        A_ub=np.c_[-b.T, -np.ones(m)],
        b_ub=-z,
        A_eq=np.r_[np.ones(n), 0.0][None, :],
        b_eq=[1.0],
        bounds=[(0, None)] * n + [(None, None)],
        method="highs-ds",
    )
    if not res.success:
        raise ArithmeticError(res.message)
    keep = np.flatnonzero(res.x[:-1] > 0)
    if len(keep) > m:
        raise ArithmeticError("Expected a basic mixture")
    w = res.x[keep]
    w /= w.sum()
    mean = w @ b[keep]
    value = np.max(z - mean)
    if not np.isclose(value, res.fun, rtol=1e-9, atol=1e-9):
        raise ArithmeticError("Dual mixture mismatch")
    return AtomicSplit(keep, w, z + b[keep] - mean, float(value))
