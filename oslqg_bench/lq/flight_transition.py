"""Differentiable free-flight segment of the native two-Crazyflie game.

State per vehicle is position, world velocity, rotation vector and world
angular velocity. Attitudes are reconstructed from completed commands.
Verify contact-free trajectories against the original simulator.
"""

from functools import lru_cache

import numpy as np


def _skew(a):
    import casadi as ca

    return ca.vertcat(
        ca.horzcat(0, -a[2], a[1]),
        ca.horzcat(a[2], 0, -a[0]),
        ca.horzcat(-a[1], a[0], 0),
    )


def _exp(a):
    import casadi as ca

    t = ca.dot(a, a)
    small = t < 1.0e-8
    s = ca.sqrt(ca.if_else(small, 1.0, t))
    A = ca.if_else(small, 1.0 - t / 6 + t * t / 120, ca.sin(s) / s)
    B = ca.if_else(small, 0.5 - t / 24 + t * t / 720, (1 - ca.cos(s)) / t)
    K = _skew(a)
    return ca.DM.eye(3) + A * K + B * (K @ K)


def _log(r):
    import casadi as ca

    # Principal chart. The skew part is sin(theta) times the unit axis.
    v = 0.5 * ca.vertcat(r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1])
    t = ca.dot(v, v)
    c = (ca.trace(r) - 1.0) * 0.5
    small = ca.logic_and(t < 1.0e-8, c > 0.0)
    s = ca.sqrt(ca.if_else(small, 1.0, t))
    return v * ca.if_else(small, 1 + t / 6 + 3 * t * t / 40, ca.atan2(s, c) / s)


def _drag(x):
    import casadi as ca

    q = ca.dot(x, x)
    speed = ca.if_else(q == 0, 0.0, ca.sqrt(ca.if_else(q == 0, 1.0, q)))
    return float(np.float32(0.04)) * (1 + speed) * x


def _allocation(arm):
    yaw = 7.94e-12 / 3.16e-10
    return np.array(
        [
            [1, 1, 1, 1],
            [-arm, -arm, arm, arm],
            [-arm, arm, arm, -arm],
            [-yaw, yaw, -yaw, yaw],
        ]
    )


@lru_cache(maxsize=1)
def transition():
    """Full 0.1 second move of one vehicle in free flight."""
    return tracker()


@lru_cache(maxsize=64)
def tracker(switches=(), *, monitor=False, initial=False, single_tick=False):
    """Expose controller guards. A pinned acceleration is a solver variable only."""
    import casadi as ca

    def box(y, bound):
        return ca.fmin(bound, ca.fmax(-bound, y))

    if single_tick and (monitor or initial or any(k != 0 for k, _ in switches)):
        raise ValueError("Single ticks permit only tick-zero pins")
    x = ca.SX.sym("x", 18 if single_tick else 12)
    command = ca.SX.sym("command", 3)
    p, v, w = x[:3], x[3:6], x[-3:]
    R = ca.reshape(x[6:15], 3, 3) if single_tick else _exp(x[6:9])
    dt = 0.005
    inertia = ca.DM([1.4e-5, 1.4e-5, 2.17e-5])
    mass = 0.027
    e3 = ca.DM([0.0, 0.0, 1.0])
    alloc = ca.DM(np.linalg.inv(_allocation(0.0397 / np.sqrt(2))))
    physical = ca.DM(_allocation(0.028))
    pinned = ca.SX.sym("pinned", len(switches))
    raw = []
    for tick in range(1 if single_tick else 10):
        error = command - v
        raw.append(error)
        desired = box(4 * error, 4)
        if initial and tick < 2:
            # At reset the horizontal velocity is zero through the first
            # controller cycle (cached rotor frames). Use the feasible side.
            for axis in range(3 if tick == 0 else 2):
                desired[axis] = ca.if_else(
                    ca.fabs(error[axis]) <= 1, 4 * error[axis], desired[axis]
                )
        for j, (time, axis) in enumerate(switches):
            if time == tick:
                desired[axis] = 4 * pinned[j]
        desired = desired + 9.81 * e3
        z = desired / ca.norm_2(desired)
        y = ca.cross(z, ca.DM([1.0, 0.0, 0.0]))
        y = y / ca.norm_2(y)
        target = ca.horzcat(ca.cross(y, z), y, z)
        moment = box(0.0015 * _log(R.T @ target) - 0.00022 * (R.T @ w), 0.002)
        thrust = ca.fmax(0, mass * ca.dot(R[:, 2], desired))
        rotor = alloc @ ca.vertcat(thrust, moment)
        actual = physical @ ca.fmin(2.25 * 9.8 * mass / 4, ca.fmax(0, rotor))
        for _ in range(2):
            body = R.T @ w
            link = _exp(-dt * w) @ R[:, 2]
            axis = R.T @ link
            torque = (
                ca.cross(ca.vertcat(-actual[2], actual[1], 0), axis) + actual[3] * axis
            )
            v = v + dt * (actual[0] / mass * link - 9.8 * e3 - _drag(v))
            w = w + dt * (
                R @ ((torque - ca.cross(body, inertia * body)) / inertia - _drag(body))
            )
            p = p + dt * v
            R = _exp(dt * w) @ R
    args = [x, command]
    out = [ca.vertcat(p, v, ca.vec(R) if single_tick else _log(R), w)]
    if switches:
        args.append(pinned)
        out.append(ca.vertcat(*[raw[k][j] for k, j in switches]))
    if monitor:
        out.append(ca.vertcat(*raw))
    return ca.Function("flight", args, out)
