"""Local Jacobians of one full native control interval, including the OSC."""

import time
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
from pathlib import Path

import numpy as np

from oslqg_bench.engines import make_engine
from oslqg_bench.rollout import scenario
from oslqg_bench.tasks import make_task

from .lift_native import History


class Local:
    def __init__(self, env):
        self.env = env
        self.h = History(env)
        self.n = self.h.model.nv
        self.d = self.h.data
        assert self.h.model.na == 0 and all(
            c._goal_update_mode == "achieved" for c in self.h.controls
        )

    def read(self):
        arms = np.stack([self.env.handle(i) - self.env.position() for i in range(2)])
        return np.r_[
            self.d.qpos,
            self.d.qvel,
            self.d.qacc_warmstart,
            arms.ravel(),
            self.env.state()[:6],
        ]

    def diff(self, x, y):
        d = np.empty(self.n)
        q = self.h.model.nq
        self.h.mj.mj_differentiatePos(self.h.model, d, 1.0, y[:q], x[:q])
        return np.r_[d, x[q:] - y[q:]]

    def advance(self, u):
        if self.env.advance(u[:4], u[4:])[1]:
            raise ArithmeticError("Unexpected termination")
        return self.read()

    def linearize(self, a, eps, *, refinements=None):
        h = self.h
        start = h.save()
        arms = self.read()[-12:-6].reshape(2, 3)
        base = self.advance(a)
        stop = h.save()
        n = self.n
        size = 3 * n + 12
        A = np.zeros((size, size))
        B = np.zeros((size, 8))

        def pert(j, e):
            h.restore(start)
            u = a.copy()
            if j < n:
                direction = np.zeros(n)
                direction[j] = 1.0
                h.mj.mj_integratePos(h.model, self.d.qpos, direction, e)
            elif j < 2 * n:
                self.d.qvel[j - n] += e
            elif j < 3 * n:
                self.d.qacc_warmstart[j - 2 * n] += e
            else:
                u[j - 3 * n] += e
            return self.advance(u)

        for j in range(3 * n + 8):
            if j in (3 * n + 3, 3 * n + 7):
                continue
            e = (
                (1e-10, 1e-9, 1e-5, 1e-7)[j // n]
                if eps is None
                else eps * (100 if 2 * n <= j < 3 * n else 1)
            )
            plus = pert(j, e)
            minus = pert(j, -e)
            if refinements is not None:
                # A jump in a single entry can contaminate every preceding
                # adjoint. Compare both differences to the nominal transition.
                for attempt in range(5):
                    right = self.diff(plus, base)
                    left = self.diff(base, minus)
                    size_max = max(np.linalg.norm(right), np.linalg.norm(left))
                    if (
                        size_max < 1e-10
                        or np.linalg.norm(right - left) < 0.3 * size_max
                    ):
                        break
                    if attempt == 4:
                        raise ArithmeticError(
                            f"Unresolved one-sided derivatives for column {j}"
                        )
                    refinements.append([j, e, float(size_max / e)])
                    e *= 0.2
                    plus, minus = pert(j, e), pert(j, -e)
            column = self.diff(plus, minus) / (2 * e)
            if j < 3 * n:
                A[:, j] = column
            else:
                B[:, j - 3 * n] = column
        cross = np.array([[0.0, -1, 0], [1, 0, 0], [0, 0, 0]])
        for i in range(2):
            M = B[:, 4 * i : 4 * i + 3] * (0.05 / 0.018)
            B[:, 4 * i + 3] = M @ cross @ arms[i]
            A[:, 3 * n + 3 * i : 3 * n + 3 * i + 3] = a[4 * i + 3] * M @ cross
        h.restore(start)
        np.testing.assert_array_equal(self.advance(a), base)
        h.restore(stop)
        return A, B, base


def initial(rank, workers, eps):
    task = make_task("manipulation")
    with closing(make_engine(task)) as env:
        env.reset(scenario(940001)[0], 0)
        local = Local(env)
        a = np.zeros(8)
        out = {}
        for t in range(task.steps):
            if t % workers == rank:
                out[t] = local.linearize(a, eps)
            else:
                local.advance(a)
        return out


def chain(A, B):
    M = np.eye(A.shape[1])[-6:]
    J = []
    for a, b in zip(A[::-1], B[::-1], strict=True):
        J.append((M @ b).T)
        M = M @ a
    return np.stack(J[::-1])


if __name__ == "__main__":
    import sys

    eps = float(sys.argv[1])
    start = time.perf_counter()
    workers = 4
    with ProcessPoolExecutor(workers) as pool:
        stages = {}
        for d in pool.map(
            initial, range(workers), [workers] * workers, [eps] * workers
        ):
            stages.update(d)
    A, B, X = map(np.stack, zip(*(stages[t] for t in range(32)), strict=True))
    J = chain(A, B)
    np.savez(Path("runs/ilqr") / f"zero-{eps}.npz", A=A, B=B, X=X, J=J)
    print("wall", time.perf_counter() - start, "max", abs(J).max())
