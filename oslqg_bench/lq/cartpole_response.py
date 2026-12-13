"""Full-horizon simultaneous deviations in the native CartPole model."""

from dataclasses import dataclass

import numpy as np

from .cartpole_signals import CartPoleFeedback
from .cartpole_tree import ERRORS, _kernel


@dataclass
class Score:
    cost: float
    gradient: np.ndarray
    states: np.ndarray
    actions: np.ndarray
    shifts: float
    early: float


class Response:
    """One bounded command per completed history, in root.parents order.

    States and actions use root.nodes order with NaNs on unreachable rows.
    The same terminal time is used in every conditional solve.
    """

    bound = 1.0

    def __init__(self, law):
        if type(law) is not CartPoleFeedback:
            raise TypeError("Expected a frozen CartPole feedback policy")
        t = law.root
        self.root = t
        self.delta = law.delta
        self.shape = (len(t.parents), 1)
        self.label = np.array([-1] + [h[-1] for h in t.nodes[1:]], dtype=np.int32)
        self.m = np.zeros((len(t.nodes), 2))
        self.m[t.leaves] = law.mass
        self.m.setflags(write=False)
        self.reach = np.array([law.mass[t.groups[h]].sum() for h in t.parents])
        self.scale = np.sqrt(self.reach[:, None] * t.cost[6])

    def evaluate(self, x0, commands):
        t = self.root
        n = len(t.nodes)
        v = np.ascontiguousarray(commands, dtype=float)
        x0 = np.asarray(x0, dtype=float)
        if v.shape != self.shape or not np.isfinite(v).all() or abs(v).max() > 1:
            raise ValueError("Invalid response commands")
        if (
            x0.shape != (4,)
            or not np.isfinite(x0).all()
            or abs(x0[0]) >= 2.4
            or abs(x0[2]) >= np.pi / 2
        ):
            raise ValueError("Invalid starting state")
        if (
            n > 2**27
            or self.m.shape != (n, 2)
            or self.label.shape != (n,)
            or t.parent.shape != (n,)
            or t.linear.shape != (4, 6)
            or t.cost.shape != (7,)
            or self.shape != (len(t.parents), 1)
        ):
            raise ValueError("Invalid tree dimensions")
        state = np.full((n, 4), np.nan)
        state[0] = x0
        action = np.full(n, np.nan)
        gradient = np.zeros(self.shape)
        stats = np.zeros(4)
        code = _kernel().simultaneous(
            n,
            self.shape[0],
            t.parent,
            self.label,
            self.m,
            t.model == "native",
            t.linear,
            t.cost,
            t.bound,
            self.delta,
            v,
            state,
            action,
            gradient,
            stats,
        )
        if code:
            raise ArithmeticError(f"{ERRORS[code]} at history index {int(stats[3])}")
        if not np.isfinite(stats).all() or not np.isfinite(gradient).all():
            raise ArithmeticError("Nonfinite score")
        return Score(
            float(stats[0]), gradient, state, action, float(stats[1]), float(stats[2])
        )
