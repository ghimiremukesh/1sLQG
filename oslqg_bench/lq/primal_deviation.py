"""Continuous simultaneous deviations against a fixed P1 feedback law."""

from dataclasses import dataclass

import numpy as np


@dataclass
class Deviation:
    cost: float
    gradient: np.ndarray
    actions: dict
    states: dict
    leaves: set


class DeviationProblem:
    """One control per completed history. No access to the current draw.

    Native mode uses the smooth interior CartPole equations through move 50. Linear mode is strictly an LQ-model diagnostic.
    """

    def __init__(self, law, *, native=False, bound=1.0):
        self.law = law
        self.root = law.root
        self.task = self.root.task
        self.parents = self.root.parents
        self.index = {h: i for i, h in enumerate(self.parents)}
        from .primal_control import SmoothGame

        self.custom = isinstance(self.task, SmoothGame)
        self.shape = (len(self.parents), self.task.nv if self.custom else self.task.nu)
        if self.custom:
            if native:
                raise ValueError("SmoothGame already specifies its execution dynamics")
            self._compile_smooth()
        if not np.isfinite(bound) or bound <= 0:
            raise ValueError("Expected a finite positive action bound")
        self.bound = bound
        self.native = native
        if native:
            if (
                self.task.name != "cartpole"
                or self.task.dt != 0.04
                or self.task.steps != 50
            ):
                raise ValueError("Unverified plant")
            import casadi as ca

            from .primal_control import bullet_step

            z = ca.SX.sym("state_and_commands", 6)
            f = bullet_step(z[:4], z[4], z[5])
            self.transition = ca.Function("transition", [z], [f, ca.jacobian(f, z)])

    def _compile_smooth(self):
        import casadi as ca

        t = self.task
        z = ca.SX.sym("z", t.nx + t.nu + t.nv)
        m = ca.SX.sym("m", t.types)
        x, u, v = z[: t.nx], z[t.nx : t.nx + t.nu], z[t.nx + t.nu :]
        self.stages = []
        for k in range(t.steps):
            y = t.transition(k, x, u, v)
            r = sum(m[i] * t.running(k, i, x, u, v) for i in range(t.types))
            if k + 1 == t.steps:
                r += sum(m[i] * t.terminal(i, y) for i in range(t.types))
            self.stages.append(
                ca.Function(
                    "execution", [z, m], [y, ca.jacobian(y, z), r, ca.gradient(r, z)]
                )
            )

    def _step(self, x, u, v):
        if not self.native:
            t = self.task
            return t.A @ x + t.B1 @ u + t.B2 @ v, t.A, t.B1, t.B2, False
        y, J = self.transition(np.r_[x, u, v])
        y = np.asarray(y).ravel()
        D = np.asarray(J)
        if not np.isfinite(y).all() or not np.isfinite(D).all():
            raise ArithmeticError("Nonfinite plant transition")
        return y, D[:, :4], D[:, 4:5], D[:, 5:], False

    def evaluate(self, x0, commands):
        task = self.task
        V = np.asarray(commands, dtype=float)
        if (
            V.shape != self.shape
            or not np.isfinite(V).all()
            or np.max(np.abs(V)) > self.bound
        ):
            raise ValueError("Invalid simultaneous response")
        states = {(): np.asarray(x0, dtype=float)}
        actions = {}
        cost = 0.0
        adjoints = {}
        adjoint_steps = {}
        leaves = set()
        for h in self.parents:
            if h not in states or h in leaves:
                continue
            decision = self.law.decide(states[h], h)
            v = V[self.index[h]]
            for a, u in decision.actions.items():
                e = (*h, a)
                actions[e] = u
                m = self.law.mass[self.root.groups[e]].sum(0)
                if self.custom:
                    y, J, r, g = map(
                        np.asarray, self.stages[len(h)](np.r_[states[h], u, v], m)
                    )
                    states[e] = y.ravel()
                    if not np.isfinite(y).all() or (
                        task.valid and not task.valid(len(e), states[e])
                    ):
                        raise ArithmeticError("Execution outside smooth domain")
                    cost += float(r.item())
                    # Terminal loss has already been composed with the final step.
                    if len(e) == task.steps:
                        leaves.add(e)
                        adjoints[e] = np.zeros(task.nx)
                    split = [task.nx, task.nx + task.nu]
                    A, B, C = np.split(J, split, axis=1)
                    dx, du, dv = np.split(g.ravel(), split)
                    D = decision.jacobians[a]
                    adjoint_steps[e] = (dx + D.T @ du, dv, A + B @ D, C)
                    continue
                x, A, B, C, done = self._step(states[h], u, v)
                states[e] = x
                last = done or len(e) == task.steps
                cost += sum(w * task.cost(x, u, v, i, last) for i, w in enumerate(m))
                if last:
                    leaves.add(e)
                    adjoints[e] = sum(
                        w * (task.Q[i] @ x + task.q[i]) for i, w in enumerate(m)
                    )
                du = task.dt * np.tensordot(m, task.R, axes=1) @ u
                dv = -task.dt * np.tensordot(m, task.S, axes=1) @ v
                D = decision.jacobians[a]
                adjoint_steps[e] = (D.T @ du, dv, A + B @ D, C)
        G = np.zeros_like(V)
        for e in reversed(adjoint_steps):
            f, g, F, C = adjoint_steps[e]
            h = e[:-1]
            adjoints[h] = adjoints.get(h, 0) + f + F.T @ adjoints[e]
            G[self.index[h]] += g + C.T @ adjoints[e]
        if not np.isfinite(cost) or not np.isfinite(G).all():
            raise ArithmeticError("Nonfinite response")
        return Deviation(float(cost), G, actions, states, leaves)


@dataclass
class Search:
    commands: np.ndarray
    score: Deviation
    evaluations: int
    converged: bool
    message: str


def search(problem, x0, initial, budget, *, scale=None):
    """One box-constrained local search. Report only actual feasible evaluations.

    An optional positive diagonal scales commands, gradients and box bounds
    together. The physical problem and feasible policy set are unchanged.
    A line search can visit nonregular inner games. Propagate these failures
    to the caller. A gradient convergence flag does not certify globality.
    """
    from scipy.optimize import minimize

    if not isinstance(budget, int) or budget < 1:
        raise ValueError("Expected a positive evaluation budget")
    initial = np.asarray(initial, dtype=float)
    scale = np.ones(problem.shape) if scale is None else np.asarray(scale, dtype=float)
    if (
        scale.shape != problem.shape
        or not np.isfinite(scale).all()
        or (scale <= 0).any()
    ):
        raise ValueError("Invalid command scale")
    start = problem.evaluate(x0, initial)
    first = (initial * scale).ravel()
    best = Search(initial.copy(), start, 1, False, "Evaluation budget")
    if budget == 1:
        return best

    class Exhausted(Exception):
        pass

    def objective(flat):
        if np.array_equal(flat, first):
            r = start
        else:
            if best.evaluations >= budget:
                raise Exhausted
            commands = np.clip(
                flat.reshape(problem.shape) / scale, -problem.bound, problem.bound
            )
            r = problem.evaluate(x0, commands)
            best.evaluations += 1
            if r.cost > best.score.cost:
                best.commands = commands.copy()
                best.score = r
        return -r.cost, -(r.gradient / scale).ravel()

    try:
        result = minimize(
            objective,
            first,
            jac=True,
            method="L-BFGS-B",
            bounds=[(-b, b) for b in problem.bound * scale.ravel()],
            options={"ftol": 1e-15, "gtol": 1e-10, "maxiter": budget},
        )
        best.converged = bool(result.success)
        best.message = str(result.message)
    except Exhausted:
        pass
    return best
