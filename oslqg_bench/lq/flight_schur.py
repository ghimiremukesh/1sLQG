"""Batched Newton steps for the two free-flight vehicles.

The terminal coordinates are ordered by leaf, then vehicle, then axis.
Additional rows and columns describe the controller switches. See
docs/flight-history.md for the signed block elimination.
"""

import torch


def schur_step(jacobian, rhs, signed, weights):
    """Solve a batch of fixed-mask systems, checking the unscaled residuals.

    Each sample has the same number of leaves and auxiliary variables.
    The signed terminal Hessians have shape (batch, leaves, 6, 6).
    The terminal weights repeat each positive leaf reach six times.
    A failed sample invalidates the batch. This solves a Newton equation
    only. It does not select active constraints or check a saddle point.
    """
    if (
        weights.ndim != 2
        or jacobian.ndim != 3
        or jacobian.size(1) != jacobian.size(2)
        or jacobian.shape[:2] != rhs.shape
        or not len(weights)
        or len(jacobian) != len(weights)
    ):
        raise ValueError("Expected batched square matrices and matching vectors")
    batch, n = weights.shape
    if (
        not 0 < n <= rhs.size(1)
        or n % 6
        or signed.shape != (batch, n // 6, 6, 6)
        or any(
            x.dtype != torch.float64 or x.device != jacobian.device
            for x in (jacobian, rhs, signed, weights)
        )
    ):
        raise ValueError(
            "Expected six terminal coordinates per leaf in double precision"
        )
    reach = weights.reshape(batch, -1, 6)
    valid = (
        torch.isfinite(weights).all(1)
        & (weights > 0).all(1)
        & (reach == reach[:, :, :1]).all((1, 2))
    )
    # Rescale the unknowns by sqrt(reach). Treat the terminal right hand
    # side and every column coupling to switch variables as one block.
    scale = torch.sqrt(weights)
    data = torch.cat(
        (
            jacobian[:, :n, :n] / scale[:, None, :],
            rhs[:, :n, None],
            jacobian[:, :n, n:],
        ),
        dim=-1,
    )
    change = torch.linalg.solve_ex(
        signed, (scale[:, :, None] * data).reshape(batch, n // 6, 6, -1)
    )
    rows = change.result.reshape(batch, n // 6, 2, 3, -1)
    rows = rows.transpose(1, 2).reshape(batch, 2, n // 2, -1)
    blocks = rows[..., :n].reshape(batch, 2, n // 2, n // 6, 2, 3)
    blocks = blocks.transpose(-3, -2).reshape(batch, 2, n // 2, n)
    A, C = blocks[:, 0].chunk(2, -1)
    D, B = blocks[:, 1].chunk(2, -1)
    f, g = rows[..., n:].unbind(1)
    valid &= (change.info == 0).all(1)
    for error in (A - A.mT, B - B.mT, D + C.mT):
        valid &= error.abs().amax((1, 2)) <= 1e-10

    # A u + C v = f, -C^T u + B v = g. Both B and the Schur
    # complement are positive definite for the flight payoff blocks.
    second = torch.linalg.cholesky_ex(B)
    both = torch.cholesky_solve(torch.cat([C.mT, g], -1), second.L)
    BC, Bg = both.split([n // 2, g.size(-1)], -1)
    first = torch.linalg.cholesky_ex(A + C @ BC)
    valid &= (second.info == 0) & (first.info == 0)
    u = torch.cholesky_solve(f - C @ Bg, first.L)
    v = Bg + BC @ u
    y = torch.stack([u, v], 1).reshape(batch, 2, n // 6, 3, -1)
    x = y.transpose(1, 2).reshape(batch, n, -1) / scale[:, :, None]
    step = x[:, :, :1]
    if jacobian.size(1) > n:
        # The auxiliary Schur complement need not be symmetric.
        V = jacobian[:, n:, :n]
        P = x[:, :, 1:]
        aux = torch.linalg.solve_ex(
            jacobian[:, n:, n:] - V @ P, rhs[:, n:, None] - V @ step
        )
        step = torch.cat([step - P @ aux.result, aux.result], 1)
        valid &= aux.info == 0
    residual = (jacobian @ step).squeeze(-1) - rhs
    valid &= torch.isfinite(step).all((1, 2))
    valid &= residual.abs().amax(1) <= 1e-11 * (1 + rhs.abs().amax(1))
    if not bool(valid.all()):
        raise ArithmeticError("Unverified flight Newton system")
    return step.squeeze(-1)
