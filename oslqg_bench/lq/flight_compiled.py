"""Compose ten controller ticks and compile the exact free-flight derivatives."""

import os
import subprocess
import tempfile
from functools import lru_cache
from pathlib import Path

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


@lru_cache(maxsize=128)
def batch(n, *, second=False, monitor=False):
    return compiled(second=second, monitor=monitor).map(n)
