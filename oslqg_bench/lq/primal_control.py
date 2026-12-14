"""Box-constrained primal games on finite public trees.

States and dynamics multipliers are explicit so long unstable trajectories
need not be condensed. Differentiate a regular local solution with a fixed
active set. This layer does not establish global security for a nonlinear game.
"""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from scipy.sparse.linalg import splu


@dataclass(frozen=True)
class SmoothGame:
    """Differentiable finite-grid game with a binary public signal alphabet.

    Symbolic callbacks take (time, x, u, v), (time, type, x, u, v)
    and (type, x) respectively. Stage losses include the time step.
    An optional numerical predicate checks the initial and reached states.
    """

    steps: int
    nx: int
    nu: int
    nv: int
    types: int
    transition: Callable
    running: Callable
    terminal: Callable
    valid: Callable | None = None

    def __post_init__(self):
        if any(
            not isinstance(n, int) or n < 1
            for n in (self.steps, self.nx, self.nu, self.nv, self.types)
        ):
            raise ValueError("Expected positive dimensions and horizon")


def bullet_step(x, u, v):
    import casadi as ca

    from ..cartpole import advance

    return ca.vertcat(*advance(ca.vertsplit(x), u, v, ops=ca))


@dataclass
class Solution:
    value: float
    variables: np.ndarray
    derivative: np.ndarray
    value_derivative: np.ndarray
    active: np.ndarray
    residual: float
    iterations: int
    margin: float
    state_derivative: np.ndarray
    separation: float
    value_state_derivative: np.ndarray


def encode_opening(branches, raw, bound, delta):
    """Shift only the second label of an indistinguishable physical pair."""
    raw = raw.copy()
    if not 0 < 3 * delta <= bound:
        raise ValueError("Insufficient room to encode labels")
    if len(branches) == 2 and np.linalg.norm(raw[0] - raw[1]) <= delta:
        step = 3 * delta
        raw[1, 0] += step if raw[1, 0] + step <= bound else -step
        if np.max(np.abs(raw)) > bound or np.linalg.norm(raw[0] - raw[1]) <= delta:
            raise ArithmeticError("Bounded encoder failed")
    return {h[0]: u for h, u in zip(branches, raw, strict=True)}


class PrimalControl:
    """One P1 control per outgoing edge, one internal P2 response per edge.

    paths enumerates distinct sequences of public branch labels. Input joint
    masses have shape (number of paths, number of types). Posterior averaging
    uses actual reach masses. The responses observe the current signal,
    so these are never the simultaneous policies used in evaluation.
    """

    def __init__(self, task, paths, *, nonlinear=False, bound=1.0):
        self._build(task, paths, nonlinear, bound, 0)

    def _build(self, task, paths, nonlinear, bound, elapsed):
        import casadi as ca

        self.elapsed = elapsed
        self.task = task
        self.nonlinear = nonlinear
        self.paths = tuple(map(tuple, paths))
        if not self.paths or len(set(self.paths)) != len(self.paths):
            raise ValueError("Supply distinct public paths")
        k = len(self.paths[0])
        if (
            k < 1
            or k + elapsed != task.steps
            or any(
                len(path) != k or any(a not in (0, 1) for a in path)
                for path in self.paths
            )
        ):
            raise ValueError("Inconsistent tree depth")
        custom = isinstance(task, SmoothGame)
        self.types = task.types if custom else 2
        if nonlinear and (
            custom or task.name != "cartpole" or task.steps != 50 or task.dt != 0.04
        ):
            raise ValueError("No verified nonlinear transition for this task")
        if not np.isfinite(bound) or bound <= 0:
            raise ValueError("Expected a positive command limit")
        self.bound = bound
        self.depth = k
        nx, d = task.nx, task.nu
        x0 = ca.SX.sym("start", nx)
        w = ca.SX.sym("mass", self.types * len(self.paths))
        self.groups = {}
        for j, path in enumerate(self.paths):
            for t in range(k + 1):
                self.groups.setdefault(path[:t], []).append(j)
        self.parents = sorted([h for h in self.groups if len(h) < k], key=len)
        self.edges = [h for h in self.groups if h]
        children = {h: [] for h in self.parents}
        for h in self.edges:
            children[h[:-1]].append(h)
        self.children = children
        self.u = {}
        self.v = {}
        self.x = {}
        self.lam = {}
        count = 0

        def allocate(keys, width):
            nonlocal count
            out = {}
            for h in keys:
                out[h] = slice(count, count + width)
                count += width
            return out

        self.u = allocate(self.edges, d)
        nu = count
        self.v = allocate(self.edges, task.nv if custom else d)
        self.nc = count
        self.sign = np.r_[np.ones(nu), -np.ones(self.nc - nu)]
        self.x = allocate(self.edges, nx)
        self.lam = allocate(self.edges, nx)
        self.n = count
        y = ca.SX.sym("y", count)
        cost = 0
        constraints = 0
        for h in self.edges:
            a = y[self.u[h]]
            b = y[self.v[h]]
            x = x0 if len(h) == 1 else y[self.x[h[:-1]]]
            xn = y[self.x[h]]
            t = elapsed + len(h) - 1
            if custom:
                f = task.transition(t, x, a, b)
            elif nonlinear:
                f = bullet_step(x, a, b)
            else:
                f = task.A @ x + task.B1 @ a + task.B2 @ b
            if f.shape != (nx, 1):
                raise ValueError("Transition must return a state column")
            constraints += ca.dot(y[self.lam[h]], f - xn)
            for i in range(self.types):
                mass = sum(w[self.types * j + i] for j in self.groups[h])
                if custom:
                    stage = task.running(t, i, x, a, b)
                    if len(h) == k:
                        stage += task.terminal(i, xn)
                else:
                    stage = (
                        task.dt
                        * (ca.bilin(task.R[i], a, a) - ca.bilin(task.S[i], b, b))
                        / 2
                    )
                    if len(h) == k:
                        stage += (
                            ca.bilin(task.Q[i], xn, xn) / 2
                            + ca.dot(task.q[i], xn)
                            + task.c[i]
                        )
                cost += mass * stage
        grad = ca.gradient(cost + constraints, y)
        args = [y, x0, w]
        self._grad = ca.Function("stationarity", args, [grad])
        self._hess = ca.Function("newton", args, [ca.jacobian(grad, y)])
        self._partial = ca.Function(
            "partials",
            args,
            [
                cost,
                ca.gradient(cost, w),
                ca.jacobian(grad, w),
                ca.jacobian(grad, x0),
                ca.gradient(cost + constraints, x0),
            ],
        )

    def continuation(self, history):
        """Condition on a completed public prefix. Keep the original terminal time."""
        history = tuple(history)
        if history not in self.children:
            raise ValueError("Unknown or terminal history")
        if not history:
            return self
        child = object.__new__(type(self))
        paths = [self.paths[j][len(history) :] for j in self.groups[history]]
        child._build(
            self.task, paths, self.nonlinear, self.bound, self.elapsed + len(history)
        )
        return child

    def _check_saddles(self, H, active):
        """Eliminate each subtree after restricting binding controls.

        A condensed open-loop P2 Hessian need not be negative for a feedback
        game. Test the two unilateral curvatures at each stage instead.
        """
        P = {}
        margin = np.inf
        ids = np.arange(self.n)
        for h in reversed(self.parents):
            child = self.children[h]
            us = np.concatenate([ids[self.u[c]] for c in child])
            vs = np.concatenate([ids[self.v[c]] for c in child])
            us = us[~active[us]]
            vs = vs[~active[vs]]
            state = ids[self.x[h]] if h else ids[:0]
            z = np.concatenate([us, vs, state])
            M = H[np.ix_(z, z)].toarray()
            for c in child:
                F = H[self.lam[c], :][:, z].toarray()
                childP = P[c] if c in P else H[self.x[c], self.x[c]].toarray()
                M += F.T @ childP @ F
            n = len(us) + len(vs)
            for block in (M[: len(us), : len(us)], -M[len(us) : n, len(us) : n]):
                if block.size:
                    margin = min(margin, np.linalg.eigvalsh(block)[0])
            if n:
                P[h] = M[n:, n:] - M[n:, :n] @ np.linalg.solve(M[:n, :n], M[:n, n:])
            else:
                P[h] = M
        if margin <= 0:
            raise ArithmeticError(
                "No strict local feedback saddle on the free controls"
            )
        return float(margin)

    def opening_actions(self, solution, delta=1e-3):
        """Apply the binary action encoder at the solved root only.

        Encoding changes the realized state. Future controls must use that
        state and the completed public history, never a nominal suffix.
        """
        branches = sorted(self.children[()])
        raw = np.stack([solution.variables[self.u[h]] for h in branches])
        if np.max(np.abs(raw)) > self.bound + 1e-10 or not np.isfinite(raw).all():
            raise ArithmeticError("Invalid root controls")
        # Remove floating-point endpoint noise before testing separation.
        raw = np.clip(raw, -self.bound, self.bound)
        return encode_opening(branches, raw, self.bound, delta)

    def solve(self, x0, mass, *, warm=None, tol=1e-10, maxiter=45):
        x0 = np.asarray(x0, dtype=float)
        weights = np.asarray(mass, dtype=float)
        if (
            weights.shape != (len(self.paths), self.types)
            or np.any(weights < 0)
            or not np.isclose(weights.sum(), 1.0, atol=1e-12, rtol=0)
            or np.any(weights.sum(1) <= 0)
        ):
            raise ValueError(
                "Expected normalized joint path and type masses with positive path reach"
            )
        if x0.shape != (self.task.nx,) or not np.isfinite(x0).all():
            raise ValueError("Invalid start")
        if not 0 < tol < 1 or maxiter < 0:
            raise ValueError("Invalid solve parameters")
        if self.nonlinear and (abs(x0[0]) >= 2.4 or abs(x0[2]) >= np.pi / 2):
            raise ValueError("Initial state outside CartPole interior")
        valid = self.task.valid if isinstance(self.task, SmoothGame) else None
        if valid is not None and not valid(self.elapsed, x0):
            raise ValueError("Initial state outside smooth domain")
        w = weights.ravel()
        # Divide the stationarity residual by reach to avoid apparent
        # convergence caused solely by a rare signal. Use the original
        # (symmetric) KKT matrix for the Newton direction.
        scale = np.ones(self.n)
        for h in self.edges:
            reach = weights[self.groups[h]].sum()
            for sl in (self.u[h], self.v[h], self.x[h]):
                scale[sl] = reach
        n = self.nc
        y = np.zeros(self.n) if warm is None else np.array(warm, dtype=float, copy=True)
        if y.shape != (self.n,) or not np.isfinite(y).all():
            raise ValueError("Invalid warm start")

        def evaluate(z):
            g = np.asarray(self._grad(z, x0, w)).ravel()
            step = z[:n] - self.sign * g[:n] / scale[:n]
            act = np.flatnonzero(abs(step) >= self.bound)
            res = g.copy()
            res[act] = z[act] - np.sign(step[act]) * self.bound
            return res, act, g

        for iteration in range(maxiter + 1):
            r, act, g = evaluate(y)
            err = np.linalg.norm(r / scale, np.inf)
            H = self._hess(y, x0, w).sparse()
            free = np.ones(len(y), dtype=bool)
            free[act] = False
            factor = splu(H[free][:, free].tocsc())
            if err <= tol:
                break
            dy = -r.copy()
            dy[free] = factor.solve(-r[free] - H[free][:, act] @ dy[act])
            for backtrack in range(24):
                trial = y + 2.0 ** (-backtrack) * dy
                r2 = evaluate(trial)[0]
                if np.linalg.norm(r2 / scale) < np.linalg.norm(r / scale):
                    y = trial
                    break
            else:
                raise ArithmeticError("Projected Newton residual did not decrease")
        else:
            raise ArithmeticError("Iteration limit")
        if not np.isfinite(y).all() or abs(y[:n]).max() > self.bound + tol:
            raise ArithmeticError("Infeasible solution")
        if np.any(abs(g[act]) / scale[act] <= 10 * tol) or np.any(
            self.bound - abs(y[:n][free[:n]]) <= 10 * tol
        ):
            raise ArithmeticError("Active set is ambiguous")
        if self.nonlinear:
            for h in self.edges:
                x = y[self.x[h]]
                if abs(x[0]) >= 2.4 or abs(x[2]) >= np.pi / 2:
                    raise ArithmeticError(
                        "Trajectory leaves the smooth CartPole episode"
                    )
        if valid is not None and any(
            not valid(self.elapsed + len(h), y[sl]) for h, sl in self.x.items()
        ):
            raise ArithmeticError("Trajectory leaves smooth domain")
        # The unencoded fixed-law problem has a value even at a collision.
        # Report raw separation. Opening actions are encoded separately.
        distance = min(
            (
                np.linalg.norm(y[self.u[c]] - y[self.u[o]], np.inf)
                for cs in self.children.values()
                for j, c in enumerate(cs)
                for o in cs[:j]
            ),
            default=np.inf,
        )
        margin = self._check_saddles(H, ~free[:n])
        value, partial, cross, start, state_partial = self._partial(y, x0, w)
        dy = np.zeros((self.n, len(w) + len(x0)))
        dy[free] = factor.solve(
            -np.column_stack([np.asarray(cross), np.asarray(start)])[free]
        )
        if not np.isfinite(dy).all() or not np.isfinite(float(value)):
            raise ArithmeticError("Invalid sensitivity")
        return Solution(
            float(value),
            y,
            dy[:, : len(w)],
            np.asarray(partial).reshape(weights.shape),
            ~free[:n],
            float(err),
            iteration,
            margin,
            dy[:, len(w) :],
            float(distance),
            np.asarray(state_partial).ravel(),
        )


def differentiable_solve(solver, x, mass):
    """First-order differentiable unencoded value and primal KKT solution.

    Upstream softmax and products of conditional probabilities must enforce
    the prior. The encoder and its discrete switches are outside this map.
    """
    import torch
    from torch.autograd.function import once_differentiable

    class Layer(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, mass):
            if (
                x.dtype != torch.float64
                or mass.dtype != x.dtype
                or x.device != mass.device
            ):
                raise ValueError("Use paired float64 inputs")
            solution = solver.solve(
                x.detach().cpu().numpy(), mass.detach().cpu().numpy()
            )
            ctx.save_for_backward(
                x.new_tensor(solution.value_state_derivative),
                mass.new_tensor(solution.value_derivative),
                x.new_tensor(solution.state_derivative),
                mass.new_tensor(solution.derivative),
            )
            return x.new_tensor(solution.value), x.new_tensor(solution.variables)

        @staticmethod
        @once_differentiable
        def backward(ctx, cost_grad, variable_grad):
            dx, dm, Jx, Jm = ctx.saved_tensors
            return cost_grad * dx + variable_grad @ Jx, cost_grad * dm + (
                variable_grad @ Jm
            ).view_as(dm)

    return Layer.apply(x, mass)


@dataclass(frozen=True)
class Decision:
    actions: dict
    joint: dict
    jacobians: dict
    shifted: tuple

    def probabilities(self, kind):
        if kind not in range(len(next(iter(self.joint.values())))):
            raise ValueError("Invalid type")
        prior = sum(q[kind] for q in self.joint.values())
        if prior <= 0:
            raise ValueError("Type cannot reach this history")
        return {label: q[kind] / prior for label, q in self.joint.items()}


class FrozenSignals:
    """P1 feedback for a fixed root law, conditioned on completed labels.

    No nominal state or internal P2 control is passed to the next decision.
    Every continuation solves to the original terminal time. Cache only
    symbolic equations. No warm starts are shared between deviations.
    """

    def __init__(self, root, mass, delta=1e-3):
        weights = np.array(mass, dtype=float, copy=True)
        if (
            root.elapsed != 0
            or weights.shape != (len(root.paths), root.types)
            or (weights < 0).any()
            or not np.isclose(weights.sum(), 1.0, atol=1e-12, rtol=0)
            or (weights.sum(1) <= 0).any()
            or not 0 < 3 * delta <= root.bound
        ):
            raise ValueError("Invalid root law or encoder")
        weights.setflags(write=False)
        self.mass = weights
        self.root = root
        self.delta = delta
        self.layers = {(): root}

    def decide(self, state, history):
        h = tuple(history)
        if h not in self.layers:
            self.layers[h] = self.root.continuation(h)
        solver = self.layers[h]
        m = self.mass[self.root.groups[h]]
        m = m / m.sum()
        result = solver.solve(state, m)
        actions = solver.opening_actions(result, self.delta)
        joint = {a: m[solver.groups[(a,)]].sum(0) for a in actions}
        jac = {a: result.state_derivative[solver.u[(a,)]] for a in actions}
        shifted = tuple(
            a
            for a, u in actions.items()
            if np.linalg.norm(u - result.variables[solver.u[(a,)]]) > self.delta
        )
        # Valid only in the interior of a region with fixed encoding flags.
        return Decision(actions, joint, jac, shifted)
