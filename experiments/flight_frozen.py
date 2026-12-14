"""Deploy a frozen flight P1 checkpoint in the simultaneous game.

This module never optimizes the opponent. The response array supplied by
the caller has one command per public history, shared by all current labels.
"""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import torch

from oslqg_bench.lq.flight_box import BoxFeedback
from oslqg_bench.lq.flight_feedback import FlightFeedback
from oslqg_bench.lq.flight_history import FlightHistory
from oslqg_bench.lq.flight_response import NativeLaw

from .flight_panel import load
from .flight_train import candidate, kernel, tree
from .landing_full import state


@dataclass(frozen=True)
class FrozenFlight:
    sha256: str
    reset: int
    law: NativeLaw
    policy: Callable

    def evaluate(self, engine, response):
        return self.law.evaluate(engine, self.reset, self.policy, response)


@torch.no_grad()
def freeze(
    folder, method, seed, step, reset, p, *, device=None, guarded=False, min_batch=0
):
    """Use the same public reset and prior as in the fixed-law training solve.

    Only the native method uses the optional device for dynamics Jacobians.
    Current or future P2 commands are unavailable during policy construction.
    """
    if not 0 < p < 1:
        raise ValueError("Expected an interior prior")
    signals, model, digest = load(folder, method, seed, step)
    x = state(reset)
    prior = torch.tensor([p, 1 - p], dtype=x.dtype)
    logits = model(x[None], prior[None])[0]
    m = signals.masses(logits, prior).numpy()
    if not np.allclose(m.sum(0), prior.numpy(), atol=1e-12, rtol=0):
        raise ArithmeticError("Incorrect type marginal")
    ordered = tree(seed, signals.game)
    simultaneous = FlightHistory(ordered.task, signals.paths, simultaneous=True)
    law = NativeLaw(simultaneous, m)
    if method == "native":
        q, guards, _ = candidate(
            seed, x.numpy(), m, device, game=signals.game, guarded=guarded
        )
        tangents = (
            kernel(device, True)
            if guarded
            else (kernel(device).numpy if device is not None else None)
        )
        policy = FlightFeedback(
            ordered, m, q, guards, tangents=tangents, min_batch=min_batch
        )
    elif method == "box":
        policy = BoxFeedback(ordered, m)
    else:
        policy = law.linear_feedback()
    return FrozenFlight(digest, reset, law, policy)
