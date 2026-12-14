"""Two-player iLQR for fixed ordered signal trees.

Each edge has its own command pair in the ordered training game. Combine
sibling values with their conditional probabilities after elimination.
"""

from dataclasses import dataclass

import numpy as np


@dataclass
class Step:
    offset: np.ndarray
    gain: np.ndarray
    gradient: np.ndarray
    state_gradient: np.ndarray
    margin: float
    residual: float


def saddle(H, g, C, a, nu, bound):
    """Box-constrained saddle increment and its fixed-face feedback."""
    n = len(a)
    sign = np.where(np.arange(n) < nu, 1.0, -1.0)
    margin = min(
        np.linalg.eigvalsh(H[:nu, :nu])[0], np.linalg.eigvalsh(-H[nu:, nu:])[0]
    )
    if not margin > 1.0e-12:
        raise ArithmeticError(f"Nonpositive saddle margin {margin}")
    active = np.zeros(n, bool)
    b = np.zeros(n)
    for _ in range(4 * n + 8):
        free = ~active
        block = H[np.ix_(free, free)]
        b[free] = np.linalg.solve(block, -g[free] - H[np.ix_(free, active)] @ b[active])
        over = abs(a + b) - bound
        if over.max() > 1.0e-11:
            j = over.argmax()
            active[j] = True
            b[j] = np.sign(a[j] + b[j]) * bound - a[j]
            continue
        wrong = np.where(active, np.sign(a + b) * sign * (g + H @ b), 0.0)
        if wrong.max() > 1.0e-11:
            active[wrong.argmax()] = False
            continue
        K = np.zeros_like(C)
        K[free] = np.linalg.solve(block, -C[free])
        return b, K, margin
    raise ArithmeticError("Box active set did not stabilize")


class Tree:
    def __init__(self, idx, mass, nu, bound=1.0):
        self.idx = np.asarray(idx, int)
        m = np.asarray(mass, float)
        if (
            self.idx.ndim != 2
            or m.ndim != 2
            or len(m) != len(self.idx)
            or (m < 0).any()
            or not np.isclose(m.sum(), 1.0, rtol=0, atol=1e-12)
            or not (m.sum(1) > 0).all()
            or bound <= 0
        ):
            raise ValueError("Invalid path probabilities or bounds")
        self.nu, self.bound = nu, bound
        self.n = int(self.idx.max()) + 1
        self.parent = np.full(self.n, -2, int)
        self.depth = np.full(self.n, -1, int)
        self.mass = np.zeros((self.n, m.shape[1]))
        for path, row in zip(self.idx, m, strict=True):
            p = -1
            for t, e in enumerate(path):
                if e <= p or self.parent[e] not in (-2, p):
                    raise ValueError("Expected unique topologically ordered edges")
                self.parent[e] = p
                self.depth[e] = t
                self.mass[e] += row
                p = e
        if (self.parent == -2).any() or len(np.unique(self.idx[:, -1])) != len(m):
            raise ValueError("Invalid edge coverage")
        self.reach = self.mass.sum(1)
        self.post = self.mass / self.reach[:, None]
        self.weight = self.reach / np.r_[self.reach, 1.0][self.parent]

    def backward(self, a, model, damping=0.0, scale=1.0):
        """model(e) gives F, running gradient/Hessian in (x,u,v) and terminal
        gradient/Hessian at the next state (zero at internal steps).
        scale is a positive control metric for damping and residuals.
        """
        if (
            len(a) != self.n
            or not 0 < self.nu < a.shape[1]
            or damping < 0
            or np.any(np.asarray(scale) <= 0)
            or not np.isfinite(a).all()
            or abs(a).max() > self.bound + 1e-10
        ):
            raise ValueError("Invalid commands or regularization")
        n = model(0)[0].shape[0]
        K = np.zeros((*a.shape, n))
        b = np.zeros_like(a)
        grad = np.zeros_like(a)
        adj = np.zeros((self.n + 1, n))
        p = adj.copy()
        P = np.zeros((self.n + 1, n, n))
        sign = np.where(np.arange(a.shape[1]) < self.nu, 1.0, -1.0)
        margin = np.inf
        for e in reversed(range(self.n)):
            F, r, R, z, Z = model(e)
            j = self.parent[e]
            w = self.weight[e]
            trial = r + F.T @ (adj[e] + z)
            grad[e] = trial[n:]
            adj[j] += w * trial[:n]
            q = r + F.T @ (p[e] + z)
            H = R + F.T @ (P[e] + Z) @ F
            H = (H + H.T) / 2
            D = H[n:, n:] + np.diag(sign * damping * scale)
            C = H[n:, :n]
            b[e], K[e], pivot = saddle(D, q[n:], C, a[e], self.nu, self.bound)
            margin = min(margin, pivot)
            p[j] += w * (q[:n] + C.T @ b[e])
            P[j] += w * (H[:n, :n] + C.T @ K[e])
        error = a - np.clip(a - sign * grad / scale, -self.bound, self.bound)
        if not np.isfinite(error).all():
            raise ArithmeticError("Invalid adjoint")
        return Step(b, K, grad, adj, margin, float(abs(error).max()))

    def command(self, e, step, a, dx, alpha):
        return np.clip(
            a[e] + alpha * step.offset[e] + step.gain[e] @ dx, -self.bound, self.bound
        )


class DifferentiableILQR:
    """iLQR forward solve with implicit differentiation of the true KKT equations.

    Pass a SmoothGame or a standard benchmark task. The sparse primal
    layer only certifies and differentiates the returned stationary point.
    """

    def __init__(self, game, paths, *, bound=1.0, nonlinear=False, _layer=None):
        import casadi as ca

        from .primal_control import PrimalControl, SmoothGame, bullet_step

        self.layer = (
            _layer
            if _layer is not None
            else PrimalControl(game, paths, bound=bound, nonlinear=nonlinear)
        )
        L = self.layer
        custom = isinstance(game, SmoothGame)
        self.upright = not custom and game.name == "cartpole"
        self.parents = L.parents
        self.nu = game.nu
        self.na = game.nu + (game.nv if custom else game.nu)
        self.edges = L.edges
        self.elapsed = L.elapsed
        self.paths = L.paths
        self.task = game
        self.bound = bound
        self.depth = L.depth
        self.types = L.types
        self.children = L.children
        self.groups = L.groups
        self.u, self.v = L.u, L.v
        ids = {h: i for i, h in enumerate(self.edges)}
        self.idx = np.array(
            [[ids[path[: j + 1]] for j in range(L.depth)] for path in self.paths]
        )
        self.valid = game.valid if custom else None
        if nonlinear:
            self.valid = lambda t, x: abs(x[0]) < 2.4 and abs(x[2]) < np.pi / 2
        z = ca.SX.sym("z", game.nx + self.na)
        p = ca.SX.sym("p", L.types)
        x, u, v = z[: game.nx], z[game.nx : game.nx + game.nu], z[game.nx + game.nu :]
        self.stages = []
        for t in range(L.elapsed, game.steps):
            if custom:
                f = game.transition(t, x, u, v)
                r = sum(p[i] * game.running(t, i, x, u, v) for i in range(L.types))
            else:
                f = (
                    bullet_step(x, u, v)
                    if nonlinear
                    else game.A @ x + game.B1 @ u + game.B2 @ v
                )
                r = sum(
                    p[i]
                    * game.dt
                    * (ca.bilin(game.R[i], u, u) - ca.bilin(game.S[i], v, v))
                    / 2
                    for i in range(L.types)
                )
            R, g = ca.hessian(r, z)
            self.stages.append(
                ca.Function("local_model", [z, p], [f, ca.jacobian(f, z), g, R])
            )
        y = ca.SX.sym("terminal", game.nx)
        cost = sum(
            p[i]
            * (
                game.terminal(i, y)
                if custom
                else ca.bilin(game.Q[i], y, y) / 2 + ca.dot(game.q[i], y) + game.c[i]
            )
            for i in range(L.types)
        )
        Z, q = ca.hessian(cost, y)
        self.final = ca.Function("end_model", [y, p], [q, Z])

    def continuation(self, history):
        return type(self)(
            self.task,
            None,
            bound=self.bound,
            nonlinear=self.layer.nonlinear,
            _layer=self.layer.continuation(history),
        )

    def opening_actions(self, *args, **kwargs):
        return self.layer.opening_actions(*args, **kwargs)

    def solve(self, x0, mass, *, tol=1e-9, maxiter=50):
        if not 0 < tol < 0.5 or maxiter < 0:
            raise ValueError("Invalid solve parameters")
        x0 = np.asarray(x0, float)
        tree = Tree(self.idx, mass, self.nu, self.bound)
        if (
            tree.post.shape[1] != self.types
            or x0.shape != (self.task.nx,)
            or not np.isfinite(x0).all()
            or (self.valid and not self.valid(self.elapsed, x0))
        ):
            raise ValueError("Invalid start, type count or smooth domain")
        a = np.zeros((tree.n, self.na))
        X = np.tile(x0, (tree.n + 1, 1))
        n = self.task.nx

        def rollout(step, alpha):
            Y = X.copy()
            Y[-1] = x0
            b = a.copy()
            models = []
            for e, (j, t, p) in enumerate(
                zip(tree.parent, tree.depth, tree.post, strict=True)
            ):
                if step is not None:
                    b[e] = tree.command(e, step, a, Y[j] - X[j], alpha)
                y, F, r, R = map(np.asarray, self.stages[t](np.r_[Y[j], b[e]], p))
                Y[e] = y.ravel()
                if not np.isfinite(Y[e]).all() or (
                    self.valid and not self.valid(self.elapsed + t + 1, Y[e])
                ):
                    raise ArithmeticError("Outside smooth domain")
                q, Z = (
                    map(np.asarray, self.final(Y[e], p))
                    if t + 1 == self.depth
                    else (np.zeros(n), np.zeros((n, n)))
                )
                models.append((F, r.ravel(), R, q.ravel(), Z))
            return Y, b, models

        if self.upright:
            # The upright zero state is an exact equilibrium. A blind open-loop
            # rollout from a displaced start can exit before any step is taken.
            nominal = []
            for t, p in zip(tree.depth, tree.post, strict=True):
                _, F, r, R = map(np.asarray, self.stages[t](np.zeros(n + self.na), p))
                q, Z = (
                    map(np.asarray, self.final(np.zeros(n), p))
                    if t + 1 == self.depth
                    else (np.zeros(n), np.zeros((n, n)))
                )
                nominal.append((F, r.ravel(), R, q.ravel(), Z))
            seed = tree.backward(a, nominal.__getitem__)
            X.fill(0.0)
            X, a, models = rollout(seed, 1.0)
        else:
            X, a, models = rollout(None, 0)
        self.history = []
        for _ in range(maxiter + 1):
            accepted = False
            for reg in (0.0, 1e-5, 1e-3, 0.1, 1.0, 10.0, 100.0):
                try:
                    step = tree.backward(a, models.__getitem__, reg)
                except ArithmeticError:
                    continue
                if step.residual <= tol:
                    L = self.layer
                    warm = np.zeros(L.n)
                    for e, h in enumerate(self.edges):
                        warm[L.u[h]] = a[e, : self.nu]
                        warm[L.v[h]] = a[e, self.nu :]
                        warm[L.x[h]] = X[e]
                        warm[L.lam[h]] = tree.reach[e] * (
                            step.state_gradient[e] + models[e][3]
                        )
                    return L.solve(x0, mass, warm=warm, maxiter=0, tol=tol * 2)
                if len(self.history) >= maxiter:
                    raise ArithmeticError("iLQR iteration limit")
                for back in range(13):
                    try:
                        Y, b, new = rollout(step, 0.5**back)
                        err = tree.backward(b, new.__getitem__, reg).residual
                    except ArithmeticError:
                        continue
                    if err < step.residual:
                        self.history.append((step.residual, reg, 0.5**back, err))
                        X, a, models = Y, b, new
                        accepted = True
                        break
                if accepted:
                    break
            if not accepted:
                raise ArithmeticError("No regular iLQR residual decrease")
