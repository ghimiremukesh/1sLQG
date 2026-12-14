"""Local derivative of a native Crazyflie impact segment.

Run in a dedicated process, since the Bullet tick hooks are process-wide.
The nominal observations and cost always come from an unmodified full
trajectory. A transient contact counts even if the move ends in free flight.
This supplies a numerical derivative, not a saddle or a valid update by itself.
"""

from contextlib import contextmanager
from dataclasses import dataclass
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation


class TimingChange(ArithmeticError):
    """A perturbation left the observed contact pattern."""


def _state(plant):
    return np.c_[
        plant.pos, plant.vel, Rotation.from_quat(plant.quat).as_rotvec(), plant.ang_v
    ].ravel()


def _roll(env, a):
    import pybullet as pb

    tick = pb.stepSimulation
    hits = []
    client = env.plant.CLIENT
    z = [_state(env.plant)]

    def step(*args, **kw):
        out = tick(*args, **kw)
        hits.append(bool(pb.getContactPoints(physicsClientId=client)))
        return out

    with patch.object(pb, "stepSimulation", step):
        for row in a:
            _, done, _ = env.advance(row[:3], row[3:])
            if done:
                raise ArithmeticError("Incomplete flight")
            z.append(_state(env.plant))
    if len(hits) != 20 * len(a) or not np.isfinite(z).all():
        raise ArithmeticError("Invalid native trace")
    return np.stack(z), np.array(hits).reshape(len(a), 20)


def _reset_coordinates(env, x):
    """Bullet resets clear the rotor frame cached one physics tick earlier."""
    import pybullet as pb

    p = env.plant
    lag = {}
    for j, z in zip(p.DRONE_IDS, x.reshape(2, 12), strict=True):
        R = Rotation.from_rotvec(z[6:9])
        pb.resetBasePositionAndOrientation(
            j, z[:3], R.as_quat(), physicsClientId=p.CLIENT
        )
        pb.resetBaseVelocity(j, z[3:6], z[9:], physicsClientId=p.CLIENT)
        lag[j] = R.inv() * Rotation.from_rotvec(-p.PYB_TIMESTEP * z[9:]) * R
    p._updateAndStoreKinematicInformation()
    env.obs = p._computeObs()
    return lag


@contextmanager
def _first_tick(plant, lag):
    import pybullet as pb

    force, torque = pb.applyExternalForce, pb.applyExternalTorque
    applied = [0, 0]

    def rotate(j, kw, key, n):
        if kw["physicsClientId"] != plant.CLIENT or kw["flags"] != pb.LINK_FRAME:
            raise ArithmeticError("Unexpected rotor frame")
        if applied[n] < (8, 2)[n]:
            kw[key] = lag[j].apply(kw[key])
        applied[n] += 1

    def push(j, i, **kw):
        rotate(j, kw, "forceObj", 0)
        return force(j, i, **kw)

    def twist(j, i, **kw):
        rotate(j, kw, "torqueObj", 1)
        return torque(j, i, **kw)

    with (
        patch.object(pb, "applyExternalForce", push),
        patch.object(pb, "applyExternalTorque", twist),
    ):
        yield
    if applied != [160, 40]:
        raise ArithmeticError("Unexpected rotor count")


@dataclass
class Impact:
    start: int
    stop: int
    states: np.ndarray
    commands: np.ndarray
    evaluate: object
    base: np.ndarray

    def pullback(
        self,
        adjoint,
        *,
        steps=(1.0e-6, 1.0e-7, 1.0e-8, 1.0e-9, 3.0e-10),
        rtol=5.0e-4,
        atol=2.0e-6,
    ):
        """Reverse product for the segment only. Compare resolutions and sides."""
        a = np.asarray(adjoint, float)
        if a.shape != (24,) or not np.isfinite(a).all():
            raise ValueError("Expected finite terminal covector")
        previous = None
        origin = self.evaluate(self.base)

        def slope(d):
            return float(a @ (self.evaluate(self.base + d) - origin))

        for h in steps:
            if not np.isfinite(h) or h <= 0:
                raise ValueError("Invalid resolution")
            J = []
            asymmetric = []
            try:
                for j, d in enumerate(np.eye(len(self.base)) * h):
                    if j >= 24 and abs(self.base[j]) + h > 1.0:
                        # Compare two inward differences on the physical boundary.
                        if abs(self.base[j]) != 1.0:
                            break
                        sign = -np.sign(self.base[j])
                        f = sign * slope(d * sign) / h
                        b = sign * slope(d * sign / 2) * 2 / h
                        val = 2 * b - f
                    else:
                        f = slope(d) / h
                        b = -slope(-d) / h
                        val = 0.5 * (f + b)
                    J.append(val)
                    asymmetric.append(abs(f - b))
            except TimingChange:
                previous = None
                continue
            if len(J) != len(self.base):
                previous = None
                continue
            J = np.asarray(J)
            if not np.isfinite(J).all():
                raise ArithmeticError("Invalid impact derivative")
            limit = atol + rtol * np.maximum(np.abs(J), np.max(np.abs(J)) * 0.01)
            if (
                previous is not None
                and np.all(np.abs(J - previous) <= limit)
                and np.all(np.array(asymmetric) <= 4 * limit)
            ):
                return J[:24], J[24:].reshape(-1, 6), h
            previous = J
        raise ArithmeticError("Unresolved native impact derivative")


@contextmanager
def segment(env, reset, commands):
    """Capture all impacts between the first and last affected moves."""
    import pybullet as pb

    a = np.asarray(commands, float)
    if a.shape != (30, 6) or not np.isfinite(a).all() or abs(a).max() > 1:
        raise ValueError("Expected 30 bounded joint commands")
    env.reset(reset, 0)
    z, hits = _roll(env, a)
    indices = np.flatnonzero(hits.any(1))
    if not len(indices):
        yield None
        return
    start, stop = int(indices[0]), int(indices[-1]) + 1
    if start == 0:
        raise ArithmeticError("Impact at initial move")
    env.reset(reset, 0)
    for row in a[:start]:
        env.advance(row[:3], row[3:])
    np.testing.assert_array_equal(z[start], _state(env.plant))
    plant = env.plant
    client = plant.CLIENT
    clock = plant.step_counter
    handle = pb.saveState(physicsClientId=client)
    base = np.r_[z[start], a[start:stop].ravel()]

    def evaluate(data):
        if not np.isfinite(data).all() or abs(data[24:]).max() > 1:
            raise ValueError("Infeasible perturbation")
        pb.restoreState(handle, physicsClientId=client)
        plant.step_counter = clock
        lag = _reset_coordinates(env, data[:24])
        seq = data[24:].reshape(-1, 6)
        with _first_tick(plant, lag):
            first, events = _roll(env, seq[:1])
        if len(seq) > 1:
            tail, more = _roll(env, seq[1:])
            events = np.vstack((events, more))
            out = tail[-1]
        else:
            out = first[-1]
        if not np.array_equal(events, hits[start:stop]):
            raise TimingChange("Changed impact timing")
        return out

    try:
        if abs(evaluate(base) - z[stop]).max() > 1.0e-10:
            raise ArithmeticError("Native impact reconstruction failed")
        yield Impact(start, stop, z, a, evaluate, base)
    finally:
        pb.removeState(handle, physicsClientId=client)


def native_path(env, task, reset, commands, p):
    """One ordered path and its local shooting gradient for fixed commands."""
    from .flight_compiled import compiled
    from .flight_history import PUBLIC

    a = np.asarray(commands, float)
    p = np.asarray(p, float)
    if (
        task.name != "flight-landing"
        or p.shape != (2,)
        or p.min() < 0
        or not abs(p.sum() - 1) < 1.0e-12
    ):
        raise ValueError("Expected a landing path and a posterior")
    with segment(env, reset, a) as block:
        if block is None:
            env.reset(reset, 0)
            z, _ = _roll(env, a)
        else:
            z = block.states
        costs = np.zeros(2)
        for k, row in enumerate(a):
            costs += [
                task.cost(z[k + 1, PUBLIC], row[:3], row[3:], i, k == 29)
                for i in range(2)
            ]
        lam = np.zeros(24)
        lam[PUBLIC] = p @ (task.Q @ z[-1, PUBLIC] + task.q)
        g = (
            task.dt
            * np.c_[
                a[:, :3] @ np.einsum("i,ijk->jk", p, task.R),
                -a[:, 3:] @ np.einsum("i,ijk->jk", p, task.S),
            ]
        )
        for k in range(29, -1, -1):
            if block is not None and block.start <= k < block.stop:
                if k == block.start:
                    lam, v, _ = block.pullback(lam)
                    g[k : block.stop] += v
                continue
            for i in (0, 1):
                x = z[k, 12 * i : 12 * i + 12]
                y = a[k, 3 * i : 3 * i + 3]
                _, raw = compiled(monitor=True)(x, y)
                err = np.asarray(raw).ravel()
                if not k:
                    err = err[5:]
                if (abs(abs(err) - 1.0) < 1.0e-9).any():
                    raise ArithmeticError("Unresolved acceleration switch")
                out, J = compiled()(x, y)
                ix = slice(12 * i, 12 * i + 12)
                if abs(np.asarray(out).ravel() - z[k + 1, ix]).max() > 1.0e-10:
                    raise ArithmeticError("Unverified free-flight segment")
                d = lam[ix] @ np.asarray(J)
                g[k, 3 * i : 3 * i + 3] += d[12:]
                lam[ix] = d[:12]
        if (abs(a[0]) >= 1.0).any():
            raise ArithmeticError("Initial boundary requires feasible derivative")
        if not np.isfinite(g).all() or not np.isfinite(costs).all():
            raise ArithmeticError("Nonfinite native path")
        return costs, g, 0 if block is None else block.stop - block.start
