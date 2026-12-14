"""Full-horizon ordered LQ TwoArmLift controls.

In task coordinates the four penalized actuated states are independent
integrators. Command stationarity at a prefix uses the reach-weighted
conditional terminal gradient. Eliminating the unconstrained commands
gives one system per axis in terminal coordinates.
"""

import numpy as np

from .navigation_box import Prefixes


class LiftLinear:
    def __init__(self, task, paths):
        from ..full_horizon import coefficients
        from ..tasks import PlanningGame, make_task

        ref = make_task("manipulation")
        if (
            task.name != ref.name
            or task.dt != ref.dt
            or task.steps != ref.steps
            or any(
                not np.array_equal(getattr(ref, k), getattr(task, k))
                for k in ("A", "B1", "B2", "R", "S", "Q", "q", "c")
            )
        ):
            raise ValueError("Requires original lift matrices")
        # Independent stage curvature check, identical for all posteriors.
        coefficients(PlanningGame(task, task.steps, "cpu"), task.steps)
        self.task = task
        self.paths = tuple(paths)
        if len(set(self.paths)) != len(paths) or np.shape(paths) != (
            len(paths),
            task.steps,
        ):
            raise ValueError("Expected full distinct paths")
        self.groups = Prefixes(np.asarray(paths), False)
        self.b = task.B1[:4].diagonal()
        self.r = task.dt * task.R[0].diagonal()
        self.s = task.dt * task.S[0].diagonal()
        self.weights = task.Q[0].diagonal()[:4]
        self.shared = np.minimum(self.groups.common, task.steps) - 1

    def solve(self, x, m):
        x = np.asarray(x, float)
        m = np.asarray(m, float)
        w = m.sum(axis=1)
        if (
            x.shape != (12,)
            or m.shape != (len(self.paths), 2)
            or (m < 0).any()
            or min(w) <= 0
            or abs(w.sum() - 1) > 1e-12
        ):
            raise ValueError("Invalid linear lift problem")
        p = self.groups
        reach = p.sum(w)
        shared = np.cumsum(1 / reach[p.index], axis=1)
        C = np.where(self.shared < 0, 0.0, shared[p.rows, self.shared]) * w[None, :]
        terminal_bias = (m @ self.task.q[:, :4]) / w[:, None]
        T = self.weights * self.b**2 * (1 / self.r - 1 / self.s)
        z = np.linalg.solve(
            np.eye(len(m)) + T[:, None, None] * C,
            (x[:4] * self.weights + terminal_bias).T[..., None],
        )[..., 0].T
        avg = np.stack([p.sum(w * a) / reach for a in z.T], axis=1)
        u = -avg * (self.b / self.r)
        v = avg * (self.b / self.s)
        peak = max(abs(u).max(), abs(v).max())
        U = u[p.index]
        V = v[p.index]
        y = x + U.sum(1) @ self.task.B1.T + V.sum(1) @ self.task.B2.T
        res = abs(z - y[:, :4] * self.weights - terminal_bias).max()
        costs = (
            (
                0.5
                * (
                    (U**2 * self.r - V**2 * self.s).sum((1, 2))
                    + np.einsum("ij,ij->i", y @ self.task.Q[0], y)
                )
            )[:, None]
            + y @ self.task.q.T
            + self.task.c
        )
        if res > 1.0e-9 or not np.isfinite(costs).all():
            raise ArithmeticError("Invalid lift residual")
        return costs, res, peak
