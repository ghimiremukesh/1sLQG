"""Compose ten controller ticks and compile the exact free-flight derivatives."""

import os
import subprocess
import tempfile
from functools import lru_cache
from pathlib import Path
from threading import local

import numpy as np

from .flight_transition import _exp, _log, tracker


@lru_cache(maxsize=1)
def symbolic():
    import casadi as ca

    step = tracker(single_tick=True)
    x = ca.MX.sym("x", 12)
    a = ca.MX.sym("a", 3)
    rotation = ca.SX.sym("r", 3)
    matrix = ca.SX.sym("R", 3, 3)
    enter = ca.Function("exp_map", [rotation], [_exp(rotation)])
    leave = ca.Function("log_map", [matrix], [_log(matrix)])
    # Pass the rotation itself between ticks. Enter the local chart only
    # at decision times, just as for the original unrolled calculation.
    state = ca.vertcat(x[:6], ca.vec(enter(x[6:9])), x[9:])
    errors = []
    for _ in range(10):
        errors.append(a - state[3:6])
        state = step(state, a)
    out = ca.vertcat(state[:6], leave(ca.reshape(state[6:15], 3, 3)), state[15:])
    return x, a, out, ca.vertcat(*errors)


@lru_cache(maxsize=3)
def compiled(*, second=False, monitor=False):
    import casadi as ca

    x, a, out, errors = symbolic()
    if second and monitor:
        raise ValueError("Request either derivatives or a controller trace")
    if monitor:
        f = ca.Function("trace_move", [x, a], [out, errors])
    elif second:
        weight = ca.MX.sym("weight", 12)
        H = ca.hessian(ca.dot(weight, out), ca.vertcat(x, a))[0]
        f = ca.Function("curvature", [x, a, weight], [ca.densify(H)])
    else:
        J = ca.horzcat(ca.jacobian(out, x), ca.jacobian(out, a))
        f = ca.Function("move", [x, a], [out, ca.densify(J)])
    with tempfile.TemporaryDirectory() as folder:
        generator = ca.CodeGenerator("step.c")
        generator.add(f)
        generator.generate(folder + os.sep)
        subprocess.run(
            [
                os.environ.get("CC", "cc"),
                "-O3",
                "-ffp-contract=off",
                "-fPIC",
                "-shared",
                "step.c",
                "-o",
                "step.so",
            ],
            cwd=folder,
            check=True,
        )
        return ca.external(f.name(), str(Path(folder) / "step.so"))


class _DenseBatch:
    """Pass the same generated map dense column-major NumPy storage."""

    def __init__(self, f):
        self.f = f
        self.inputs = tuple(f.size_in(i) for i in range(f.n_in()))
        self.outputs = tuple(f.size_out(i) for i in range(f.n_out()))
        if any(f.nnz_in(i) != a * b for i, (a, b) in enumerate(self.inputs)) or any(
            f.nnz_out(i) != a * b for i, (a, b) in enumerate(self.outputs)
        ):
            raise ValueError("Flight map must use dense storage")
        self.thread = local()

    def __call__(self, *args):
        # FunctionBuffer holds raw pointers. Keep arrays alive until the call
        # returns and allocate fresh outputs so old derivatives never alias.
        if not hasattr(self.thread, "buffer"):
            self.thread.buffer = self.f.buffer()
        mem, call = self.thread.buffer
        data = [np.asfortranarray(a, dtype=np.float64) for a in args]
        if tuple(a.shape for a in data) != self.inputs:
            raise ValueError("Unexpected flight batch shape")
        results = tuple(
            np.empty(shape, dtype=np.float64, order="F") for shape in self.outputs
        )
        for j, a in enumerate(data):
            mem.set_arg(j, memoryview(a.ravel(order="F")))
        for j, y in enumerate(results):
            mem.set_res(j, memoryview(y.ravel(order="F")))
        call()
        if mem.ret():
            raise ArithmeticError("Compiled flight evaluation failed")
        return results[0] if len(results) == 1 else results


@lru_cache(maxsize=128)
def batch(n, *, second=False, monitor=False):
    return _DenseBatch(compiled(second=second, monitor=monitor).map(n))
