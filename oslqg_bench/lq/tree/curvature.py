"""Shared validity check for the dense tree and its manual adjoint."""

import torch


@torch.no_grad()
def check_saddle(uu, uv, vv):
    """Require strict convexity in P1 and strict concavity in P2 before solving."""
    if not uv.isfinite().all():
        raise ArithmeticError("Nonfinite mixed control Hessian")
    for player, block in (("P1", uu), ("P2", -vv)):
        _, info = torch.linalg.cholesky_ex(0.5 * block + 0.5 * block.mT)
        invalid = (info != 0) | ~block.isfinite().all(dim=(-1, -2))
        if invalid.any():
            edge = int(invalid.reshape(-1).nonzero()[0, 0])
            raise torch.linalg.LinAlgError(
                f"Strict saddle check failed for {player} at local edge {edge}"
            )
