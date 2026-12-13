"""Analytical trajectories for the balanced two-target Hexner benchmark."""
import numpy as np


def simultaneous_reveal_step(time, vertical_effort):
    """Minimize the cost per unit of revealed variance (appendix, Homing Game Parameters)."""
    steps = len(time) - 1
    dt = time[-1] / steps
    b = (steps - np.arange(steps) - .5) * dt**2
    tail = np.r_[np.cumsum(b[::-1]**2)[::-1], 0.]
    r1, r2 = np.asarray(vertical_effort) * dt
    p1 = r1 / (r1 + tail)
    p2 = r2 / (r2 + tail)
    # P1 reveals with move s. P2 can use that information starting at s+1.
    # Zero is the coefficient for the variance still private at the terminal time.
    return int(np.argmin(np.r_[p1[:-1] - p2[1:], 0.]))


def simultaneous_path(time, initial_state, theta, effort):
    """Exact held accelerations for P1's optimal path and P2's on-path response."""
    steps = len(time) - 1
    dt = time[-1] / steps
    b = (steps - np.arange(steps) - .5) * dt**2
    reveal = simultaneous_reveal_step(time, np.asarray(effort)[:, 1])
    states, controls = [], []
    for j, (start, weights) in enumerate(zip(np.reshape(initial_state, (2, 4)), effort, strict=True)):
        acc = np.zeros((steps, 2))
        for dim, first in enumerate((0, min(steps, reveal + j))):
            leverage = b[first:]
            distance = (theta if dim else 0.) - start[dim] - time[-1] * start[dim + 2]
            acc[first:, dim] = distance * leverage / (weights[dim] * dt + leverage @ leverage)
        velocity = start[2:] + np.vstack((np.zeros(2), np.cumsum(dt * acc, axis=0)))
        displacement = dt * velocity[:-1] + .5 * dt**2 * acc
        position = start[:2] + np.vstack((np.zeros(2), np.cumsum(displacement, axis=0)))
        states.append(np.column_stack((position, velocity)))
        controls.append(acc)
    return dict(x_traj=np.column_stack(states), u_traj=controls[0], v_traj=controls[1])
