"""Unrestricted CAMS-MPC commands. Retain the released network shapes and logits."""

import jax.numpy as j
from flax import linen as nn


class ControlStep(nn.Module):
    hidden: int
    d: int
    informed: bool
    final: bool

    @nn.compact
    def __call__(self, x):
        h = nn.relu(nn.Dense(self.hidden)(x))
        h = nn.tanh(nn.Dense(self.hidden)(h))
        if not self.informed:
            return nn.Dense(self.d)(h)
        commands = nn.Dense(2 * self.d)(h).reshape(-1, 2, self.d)
        if self.final:
            logits = j.broadcast_to(100 * j.eye(2, dtype=x.dtype) - 50, (len(x), 2, 2))
        else:
            logits = nn.Dense(4)(h).reshape(-1, 2, 2)
        return {"μ": commands, "A_logits": logits}


class LinearCommands(nn.Module):
    """Two-type policy or training best response with identity command outputs."""

    d: int
    K: int
    hidden: int
    informed: bool
    I: int = 2

    @nn.compact
    def __call__(self, obs, k):
        x = j.concatenate([obs["x"], obs["p"][:, :1]], axis=-1)
        if k:
            return ControlStep(
                self.hidden, self.d, self.informed, k == self.K - 1, name=f"step{k}"
            )(x)
        init = nn.initializers.normal(0.01)
        if self.informed:
            logits = self.param("root_logits", init, (2, 2))
            commands = self.param("root_mu", init, (2, self.d))
            return {
                "μ": j.broadcast_to(commands, (len(x), 2, self.d)),
                "A_logits": j.broadcast_to(logits, (len(x), 2, 2)),
            }
        return j.broadcast_to(self.param("root_mu", init, (self.d,)), (len(x), self.d))
