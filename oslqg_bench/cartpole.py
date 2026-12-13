"""Interior one-step physics of the headless safe-control-gym CartPole.

Inputs are the two dimensionless game commands. The caller must check
physical limits and handle episode termination. No resets or clipping.
"""

import numpy as np

MASS = 0.1
HALF = 0.5
INERTIA = MASS * (1.0 + 0.05**2) / 12
GRAVITY = 9.8
H = 0.01


def advance(x, u, v, *, ops=np):
    """Four semi-implicit steps. Accept floats or scalar symbolic components."""
    z, dz, theta, omega = x
    force = 6 * u + 1.5 * v
    for _ in range(4):
        c = ops.cos(theta)
        s = ops.sin(theta)
        cross = MASS * HALF * c
        drive = force + MASS * HALF * omega**2 * s
        torque = MASS * GRAVITY * HALF * s
        total = 1 + MASS
        pivot = INERTIA + MASS * HALF**2
        det = total * pivot - cross**2
        dz = dz + H * (pivot * drive - cross * torque) / det
        omega = omega + H * (total * torque - cross * drive) / det
        z = z + H * dz
        theta = theta + H * omega
    return z, dz, theta, omega


def upright():
    """Derivative of one control interval with respect to (x, u, v) at rest."""
    mass = np.array([[1 + MASS, MASS * HALF], [MASS * HALF, INERTIA + MASS * HALF**2]])
    drive = np.zeros((2, 6))
    drive[0, 4:] = 6, 1.5
    drive[1, 2] = MASS * GRAVITY * HALF
    jac = np.eye(6)
    jac[[1, 3]] += H * np.linalg.solve(mass, drive)
    jac[[0, 2]] += H * jac[[1, 3]]
    return np.linalg.matrix_power(jac, 4)[:4]
