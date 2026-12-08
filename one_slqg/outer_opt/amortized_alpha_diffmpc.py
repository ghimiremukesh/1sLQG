from __future__ import annotations

from typing import Literal, Optional
import warnings

import torch

from ..core.action_spaces import BoxActionSpace
from ..core.types import Tensor
from ..games.base_lq_game import BaseLQGame
from ..tree.indexing import FullIaryTreeIndexer
from .amortized_alpha import (
    _VMAP_DISABLED,
    AmortizedAlphaParam,
    primal_objective_from_alpha,
)
from .amortized_alpha_adjoint import primal_objective_from_alpha_adjoint

SolverBackend = Literal["autograd", "adjoint", "diffmpc_experimental"]


def _reduce_loss_vector(loss_vec: Tensor, reduction: str) -> Tensor:
    key = reduction.lower()
    if key == "mean":
        return loss_vec.mean()
    if key == "sum":
        return loss_vec.sum()
    if key == "none":
        return loss_vec
    raise ValueError(f"Unsupported reduction '{reduction}'. Expected mean, sum, or none.")


def _autograd_loss_vector_from_alpha_batch(
    game: BaseLQGame,
    alpha_batch: Tensor,
    indexer: FullIaryTreeIndexer,
    x0_batch: Tensor,
    p0_batch: Tensor,
    action_space: Optional[BoxActionSpace],
    vectorize: bool,
    vmap_chunk_size: Optional[int],
    strict_vectorize: bool,
) -> Tensor:
    batch_size = alpha_batch.shape[0]

    def _single_loss(alpha: Tensor, x0: Tensor, p0: Tensor) -> Tensor:
        return primal_objective_from_alpha(
            game=game,
            alpha=alpha,
            indexer=indexer,
            x0=x0,
            p0=p0,
            action_space=action_space,
            return_details=False,
        )

    def _loop_eval() -> Tensor:
        losses: list[Tensor] = []
        for b in range(batch_size):
            losses.append(_single_loss(alpha_batch[b], x0_batch[b], p0_batch[b]))
        return torch.stack(losses, dim=0)

    global _VMAP_DISABLED

    if vectorize and not _VMAP_DISABLED:
        try:
            from torch.func import vmap

            if vmap_chunk_size is None or int(vmap_chunk_size) <= 0:
                vmap_chunk_size = batch_size

            chunk = int(vmap_chunk_size)
            loss_chunks: list[Tensor] = []
            vmapped_single = vmap(_single_loss, in_dims=(0, 0, 0))
            for start in range(0, batch_size, chunk):
                end = min(start + chunk, batch_size)
                loss_chunks.append(
                    vmapped_single(
                        alpha_batch[start:end],
                        x0_batch[start:end],
                        p0_batch[start:end],
                    )
                )
            return torch.cat(loss_chunks, dim=0) if len(loss_chunks) > 1 else loss_chunks[0]
        except Exception as exc:
            if strict_vectorize:
                raise
            _VMAP_DISABLED = True
            warnings.warn(
                "batch_objective_from_alpha_batch: vectorized autograd path failed; "
                "falling back to looped evaluation. "
                f"Error: {type(exc).__name__}: {exc}",
                RuntimeWarning,
                stacklevel=2,
            )
            return _loop_eval()

    return _loop_eval()


def _adjoint_loss_vector_from_alpha_batch(
    game: BaseLQGame,
    alpha_batch: Tensor,
    indexer: FullIaryTreeIndexer,
    x0_batch: Tensor,
    p0_batch: Tensor,
    action_space: Optional[BoxActionSpace],
) -> Tensor:
    batch_size = alpha_batch.shape[0]
    losses: list[Tensor] = []
    for b in range(batch_size):
        losses.append(
            primal_objective_from_alpha_adjoint(
                game=game,
                alpha=alpha_batch[b],
                indexer=indexer,
                x0=x0_batch[b],
                p0=p0_batch[b],
                action_space=action_space,
                return_details=False,
            )
        )
    return torch.stack(losses, dim=0)


def _diffmpc_experimental_batch_objective(
    game: BaseLQGame,
    alpha_batch: Tensor,
    indexer: FullIaryTreeIndexer,
    x0_batch: Tensor,
    p0_batch: Tensor,
    action_space: Optional[BoxActionSpace],
    reduction: str,
    experimental_chunk_size: Optional[int],
) -> Tensor:
    batch_size = alpha_batch.shape[0]
    chunk = batch_size if experimental_chunk_size is None or int(experimental_chunk_size) <= 0 else int(experimental_chunk_size)

    if reduction.lower() == "none":
        losses: list[Tensor] = []
        for start in range(0, batch_size, chunk):
            end = min(start + chunk, batch_size)
            chunk_losses: list[Tensor] = []
            for b in range(start, end):
                chunk_losses.append(
                    primal_objective_from_alpha_adjoint(
                        game=game,
                        alpha=alpha_batch[b],
                        indexer=indexer,
                        x0=x0_batch[b],
                        p0=p0_batch[b],
                        action_space=action_space,
                        return_details=False,
                    )
                )
            losses.append(torch.stack(chunk_losses, dim=0))
        return torch.cat(losses, dim=0) if len(losses) > 1 else losses[0]

    total = alpha_batch.new_zeros(())
    for start in range(0, batch_size, chunk):
        end = min(start + chunk, batch_size)
        for b in range(start, end):
            total = total + primal_objective_from_alpha_adjoint(
                game=game,
                alpha=alpha_batch[b],
                indexer=indexer,
                x0=x0_batch[b],
                p0=p0_batch[b],
                action_space=action_space,
                return_details=False,
            )

    if reduction.lower() == "sum":
        return total
    if reduction.lower() == "mean":
        return total / batch_size
    raise ValueError(f"Unsupported reduction '{reduction}'. Expected mean, sum, or none.")


def batch_objective_from_alpha_batch(
    game: BaseLQGame,
    alpha_batch: Tensor,
    indexer: FullIaryTreeIndexer,
    x0_batch: Tensor,
    p0_batch: Tensor,
    action_space: Optional[BoxActionSpace] = None,
    reduction: str = "mean",
    solver_backend: SolverBackend = "adjoint",
    autograd_vectorize: bool = True,
    autograd_vmap_chunk_size: Optional[int] = None,
    autograd_strict_vectorize: bool = False,
    experimental_chunk_size: Optional[int] = None,
) -> Tensor:
    backend = str(solver_backend).lower()
    if alpha_batch.ndim != 5:
        raise ValueError(
            f"alpha_batch must have shape (B, K, max_nodes, I, I); got {tuple(alpha_batch.shape)}."
        )
    if x0_batch.ndim != 2 or p0_batch.ndim != 2:
        raise ValueError(
            f"x0_batch and p0_batch must be rank-2; got {tuple(x0_batch.shape)} and {tuple(p0_batch.shape)}."
        )
    if alpha_batch.shape[0] != x0_batch.shape[0] or alpha_batch.shape[0] != p0_batch.shape[0]:
        raise ValueError(
            "alpha_batch, x0_batch, and p0_batch must share the same batch dimension."
        )

    if backend == "autograd":
        loss_vec = _autograd_loss_vector_from_alpha_batch(
            game=game,
            alpha_batch=alpha_batch,
            indexer=indexer,
            x0_batch=x0_batch,
            p0_batch=p0_batch,
            action_space=action_space,
            vectorize=autograd_vectorize,
            vmap_chunk_size=autograd_vmap_chunk_size,
            strict_vectorize=autograd_strict_vectorize,
        )
        return _reduce_loss_vector(loss_vec, reduction)

    if backend == "adjoint":
        loss_vec = _adjoint_loss_vector_from_alpha_batch(
            game=game,
            alpha_batch=alpha_batch,
            indexer=indexer,
            x0_batch=x0_batch,
            p0_batch=p0_batch,
            action_space=action_space,
        )
        return _reduce_loss_vector(loss_vec, reduction)

    if backend == "diffmpc_experimental":
        return _diffmpc_experimental_batch_objective(
            game=game,
            alpha_batch=alpha_batch,
            indexer=indexer,
            x0_batch=x0_batch,
            p0_batch=p0_batch,
            action_space=action_space,
            reduction=reduction,
            experimental_chunk_size=experimental_chunk_size,
        )

    raise ValueError(
        f"Unsupported solver_backend '{solver_backend}'. "
        "Expected one of: autograd, adjoint, diffmpc_experimental."
    )


def amortized_batch_objective_backend(
    game: BaseLQGame,
    alpha_model: AmortizedAlphaParam,
    indexer: FullIaryTreeIndexer,
    x0_batch: Tensor,
    p0_batch: Tensor,
    action_space: Optional[BoxActionSpace] = None,
    reduction: str = "mean",
    solver_backend: SolverBackend = "adjoint",
    autograd_vectorize: bool = True,
    autograd_vmap_chunk_size: Optional[int] = None,
    autograd_strict_vectorize: bool = False,
    experimental_chunk_size: Optional[int] = None,
) -> Tensor:
    alpha_batch = alpha_model(x0=x0_batch, p0=p0_batch)
    return batch_objective_from_alpha_batch(
        game=game,
        alpha_batch=alpha_batch,
        indexer=indexer,
        x0_batch=x0_batch,
        p0_batch=p0_batch,
        action_space=action_space,
        reduction=reduction,
        solver_backend=solver_backend,
        autograd_vectorize=autograd_vectorize,
        autograd_vmap_chunk_size=autograd_vmap_chunk_size,
        autograd_strict_vectorize=autograd_strict_vectorize,
        experimental_chunk_size=experimental_chunk_size,
    )
