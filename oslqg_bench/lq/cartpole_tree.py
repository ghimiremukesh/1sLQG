"""Linear-storage primal solver for the full CartPole decision grid.

The local C++ kernel uses CasADi code generation for the same four physical
substeps as the sparse KKT reference. No generated library is distributed.
"""

import ctypes as ct
import os
import subprocess
import tempfile
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from ..cartpole import advance, upright
from ..tasks import make_task


@lru_cache(maxsize=1)
def _kernel():
    import casadi as ca

    w = ca.SX.sym("w", 6)
    lam = ca.SX.sym("lam", 4)
    f = ca.vertcat(*advance(ca.vertsplit(w[:4]), w[4], w[5], ops=ca))
    J = ca.densify(ca.jacobian(f, w))
    H = ca.densify(ca.hessian(ca.dot(lam, f), w)[0])
    transition = ca.Function("transition", [w, lam], [f, J, H])
    with tempfile.TemporaryDirectory() as folder:
        generator = ca.CodeGenerator("plant.c", {"with_header": True})
        generator.add(transition)
        generator.generate(folder + os.sep)
        source = Path(__file__).resolve().with_suffix(".cpp")

        def compile_command(*args):
            subprocess.run(args, cwd=folder, check=True)

        compile_command(os.environ.get("CC", "cc"), "-fPIC", "-O3", "-c", "plant.c")
        compile_command(
            os.environ.get("CXX", "c++"),
            "-std=c++17",
            "-O3",
            "-fPIC",
            "-I.",
            str(source),
            "plant.o",
            "-shared",
            "-o",
            "tree.so",
        )
        lib = ct.CDLL(str(Path(folder) / "tree.so"))
    f64 = np.ctypeslib.ndpointer(dtype=np.float64, flags=("C_CONTIGUOUS", "ALIGNED"))
    i32 = np.ctypeslib.ndpointer(dtype=np.int32, flags=("C_CONTIGUOUS", "ALIGNED"))
    lib.solve_tree.argtypes = [
        ct.c_int,
        i32,
        f64,
        ct.c_int,
        f64,
        f64,
        ct.c_double,
        ct.c_double,
        ct.c_int,
        f64,
        f64,
        f64,
        f64,
    ]
    lib.solve_tree.restype = ct.c_int
    lib.simultaneous.argtypes = [
        ct.c_int,
        ct.c_int,
        i32,
        i32,
        f64,
        ct.c_int,
        f64,
        f64,
        ct.c_double,
        ct.c_double,
        f64,
        f64,
        f64,
        f64,
        f64,
    ]
    lib.simultaneous.restype = ct.c_int
    return lib


@dataclass
class Solution:
    value: float
    prices: np.ndarray
    variables: np.ndarray
    feedback: np.ndarray
    iterations: int
    residual: float
    margin: float
    active: int


ERRORS = [
    "ok",
    "invalid reach",
    "nonfinite residual",
    "singular pivot",
    "ambiguous active set",
    "non-saddle curvature",
    "trajectory leaves smooth episode",
    "infeasible controls",
    "line search failure",
    "iteration limit",
    "kernel failure",
]


class CartPoleTree:
    """Each node after the root represents its incoming edge.

    The first four entries of each solution row are its state, the next
    two are u and v, and the last four are the conditional costate. The
    feedback is the local joint action derivative at that edge's parent.
    """

    types = 2  # The specialized solver has one effort weight for each type.

    def __init__(self, paths, model, bound=1.0):
        self.task = task = make_task("cartpole")
        if model not in ("original", "tangent", "native") or not bound > 0:
            raise ValueError("Invalid model or bound")
        if (
            task.steps != 50
            or task.dt != 0.04
            or not np.array_equal(task.Q[0], task.Q[1])
            or not np.array_equal(task.Q[0], np.diag(task.Q[0].diagonal()))
            or task.q.any()
            or task.c.any()
            or not np.array_equal(task.S[0], task.S[1])
        ):
            raise ValueError("Unsupported CartPole cost or time grid")
        self.model = model
        self.bound = bound
        self.linear = np.ascontiguousarray(
            upright() if model == "tangent" else np.c_[task.A, task.B1, task.B2]
        )
        self.cost = np.r_[
            task.Q[0].diagonal(), task.dt * task.R[:, 0, 0], task.dt * task.S[0, 0, 0]
        ]
        self._build(tuple(map(tuple, paths)), 0)

    def _build(self, paths, elapsed):
        self.elapsed = elapsed
        self.paths = paths
        self.depth = self.task.steps - elapsed
        if (
            not paths
            or not self.depth
            or len(set(paths)) != len(paths)
            or any(
                len(a) != self.depth or any(v not in (0, 1) for v in a) for a in paths
            )
        ):
            raise ValueError("Expected distinct, full-length public paths")
        groups = {}
        for j, path in enumerate(paths):
            for k in range(self.depth + 1):
                groups.setdefault(path[:k], []).append(j)
        self.groups = groups
        self.parents = sorted([h for h in groups if len(h) < self.depth], key=len)
        self.nodes = self.parents + list(paths)
        self.index = {h: i for i, h in enumerate(self.nodes)}
        self.parent = np.array(
            [-1] + [self.index[h[:-1]] for h in self.nodes[1:]], dtype=np.int32
        )
        self.leaves = slice(len(self.parents), None)
        self.children = {h: [] for h in self.parents}
        for h in self.nodes[1:]:
            self.children[h[:-1]].append(h)

    def continuation(self, history):
        history = tuple(history)
        if history not in self.children:
            raise ValueError("Invalid or terminal history")
        if not history:
            return self
        child = object.__new__(type(self))
        child.task, child.model, child.bound = self.task, self.model, self.bound
        child.linear, child.cost = self.linear, self.cost
        child._build(
            tuple(self.paths[i][len(history) :] for i in self.groups[history]),
            self.elapsed + len(history),
        )
        return child

    def solve(self, x, mass, *, warm=None, tol=1e-10, maxiter=45):
        x = np.asarray(x, dtype=float)
        mass = np.asarray(mass, dtype=float)
        if (
            x.shape != (4,)
            or not np.isfinite(x).all()
            or not 0 < tol < 1
            or not 0 <= maxiter < 10000
        ):
            raise ValueError("Invalid initial state or tolerances")
        native = self.model == "native"
        if native and (abs(x[0]) >= 2.4 or abs(x[2]) >= np.pi / 2):
            raise ValueError("Initial state outside the episode")
        if (
            mass.shape != (len(self.paths), 2)
            or (mass < 0).any()
            or not np.isclose(mass.sum(), 1.0, atol=1e-12, rtol=0)
            or (mass.sum(1) <= 0).any()
        ):
            raise ValueError(
                "Expected positive path reach and normalized nonnegative masses"
            )
        n = len(self.nodes)
        if (
            self.parent.shape != (n,)
            or self.linear.shape != (4, 6)
            or self.cost.shape != (7,)
            or n > 2**27
        ):
            raise ValueError("Invalid tree dimensions")
        y = (
            np.zeros((n, 10))
            if warm is None
            else np.array(warm, dtype=float, order="C", copy=True)
        )
        if y.shape != (n, 10) or not np.isfinite(y).all():
            raise ValueError("Invalid warm start")
        y[0] = 0
        y[0, :4] = x
        m = np.zeros((n, 2))
        m[self.leaves] = mass
        gains = np.zeros((n, 2, 4))
        prices = np.empty_like(m)
        info = np.zeros(4)
        code = _kernel().solve_tree(
            n,
            self.parent,
            m,
            native,
            self.linear,
            self.cost,
            self.bound,
            tol,
            maxiter,
            y,
            gains,
            prices,
            info,
        )
        if code:
            raise ArithmeticError(
                f"{ERRORS[code]} at step {int(info[0])}, residual {info[1]:.3g}"
            )
        q = prices[self.leaves]
        if (
            not np.isfinite(y).all()
            or not np.isfinite(q).all()
            or not np.isfinite(gains).all()
        ):
            raise ArithmeticError("Invalid derivative")
        return Solution(
            float((q * mass).sum()),
            q,
            y,
            gains,
            int(info[0]),
            info[1],
            info[2],
            int(info[3]),
        )
