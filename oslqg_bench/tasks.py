"""Public planning models and the costs shared by every method and engine."""

from dataclasses import dataclass

import numpy as np
import torch
from scipy.linalg import expm

from oslqg_bench.lq.config.base_config import GameConfig
from oslqg_bench.lq.games.base_lq_game import BaseLQGame


@dataclass
class Task:
    name: str
    family: str
    steps: int
    dt: float
    A: np.ndarray
    B1: np.ndarray
    B2: np.ndarray
    R: np.ndarray
    S: np.ndarray
    Q: np.ndarray
    q: np.ndarray
    c: np.ndarray
    targets: np.ndarray

    @property
    def nx(self):
        return self.A.shape[0]

    @property
    def nu(self):
        return self.B1.shape[1]

    def cost(self, state, u, v, kind, terminal):
        cost = self.dt * (u @ self.R[kind] @ u - v @ self.S[kind] @ v) / 2
        if terminal:
            cost += (
                state @ self.Q[kind] @ state / 2 + self.q[kind] @ state + self.c[kind]
            )
        return float(cost)


PRIMARY_TASKS = ("navigation", "cartpole", "flight-bullet", "manipulation")
NAMES = PRIMARY_TASKS + ("flight-landing", "flight-isaac")


def make_task(name, *, bullet_substeps=False):
    if bullet_substeps and name != "cartpole":
        raise ValueError("Bullet substep linearization is specific to CartPole.")
    if name not in NAMES:
        raise ValueError(f"Unknown task {name!r}; choose from {NAMES}")
    family = "flight" if name.startswith("flight-") else name
    dt, steps = {
        "navigation": (0.1, 25),
        "cartpole": (0.04, 50),
        "flight": (0.1, 30),
        "manipulation": (0.05, 32),
    }[family]
    if family in ("navigation", "flight"):
        d = 2 if family == "navigation" else 3
        n = 4 * d
        A = np.eye(n)
        B1 = np.zeros((n, d))
        B2 = np.zeros_like(B1)
        # MPE advances position with the old velocity before updating velocity. Flight commands a velocity tracker.
        decay, gain = (0.75, 5 * dt) if d == 2 else (0.65, 0.35)
        for start, B in ((0, B1), (2 * d, B2)):
            vel = slice(start + d, start + 2 * d)
            pos = slice(start, start + d)
            A[pos, vel] = dt * (1 if d == 2 else decay) * np.eye(d)
            A[vel, vel] = decay * np.eye(d)
            B[pos] = (0 if d == 2 else dt * gain) * np.eye(d)
            B[vel] = gain * np.eye(d)
        targets = np.array(
            [[-0.75, 0.55], [0.75, 0.55]]
            if d == 2
            else [[-0.65, 0.5, 0.85], [0.65, 0.5, 0.85]]
        )
        r, s = (0.12, 0.6) if d == 2 else (0.18, 0.6)
    elif family == "cartpole":
        d, n = 1, 4
        # Upright CartPole linearization in [x, xdot, theta, thetadot]; forces in N.
        M, m, length, gravity = 1.0, 0.1, 0.5, 9.8
        total = M + m
        den = length * (4 / 3 - m / total)
        Ac = np.zeros((4, 4))
        Ac[0, 1] = Ac[2, 3] = 1
        Ac[3, 2] = gravity / den
        Ac[1, 2] = -m * length / total * Ac[3, 2]
        b = np.array(
            [0.0, 1 / total + m * length / (total**2 * den), 0.0, -1 / (total * den)]
        )
        aug = np.zeros((6, 6))
        aug[:4, :4] = Ac
        aug[:4, 4:] = b[:, None] * [6.0, 1.5]
        if bullet_substeps:
            # Linearize the four 100 Hz semi-implicit Euler updates. The two
            # input components are held fixed for the whole control interval.
            h = dt / 4
            step = np.eye(6)
            step[[1, 3]] += h * aug[[1, 3]]
            step[[0, 2]] += h * step[[1, 3]]
            disc = np.linalg.matrix_power(step, 4)
        else:
            disc = expm(dt * aug)
        A = disc[:4, :4]
        B1 = disc[:4, 4:5]
        B2 = disc[:4, 5:]
        targets = np.zeros((2, n))
        r, s = 0.25, 10.0
    else:
        # Small horizontal/vertical displacement and yaw about a two-handle grasp.
        n, d = 12, 4
        A = np.eye(n)
        B1 = np.zeros((n, d))
        B2 = B1.copy()
        B1[:4] = B2[:4] = np.diag([0.009, 0.009, 0.009, 0.025])
        B1[6:9, :3] = B2[9:12, :3] = 0.018 * np.eye(3)
        B1[6:12, :3] -= np.tile(0.009 * np.eye(3), (2, 1))
        B2[6:12, :3] -= np.tile(0.009 * np.eye(3), (2, 1))
        targets = np.array([[-0.045, 0, 0.055, -0.16], [0.045, 0, 0.055, 0.16]])
        r, s = 0.15, 0.8
        targets = np.pad(targets, ((0, 0), (0, n - 4)))
    Q = np.zeros((2, n, n))
    q = np.zeros((2, n))
    c = np.zeros(2)
    for i in range(2):
        if family in ("navigation", "flight"):
            ps, opp = slice(0, d), slice(2 * d, 3 * d)
            target = targets[i]
            weight = np.eye(d)
            if name == "flight-landing":
                # One private bit selects both the goal and the precise horizontal axis.
                weight = np.diag([1., 20., 1.] if i == 0 else [20., 1., 1.])
            Q[i, ps, ps] = 2 * weight
            q[i, ps] = -2 * weight @ target
            c[i] = target @ weight @ target
            if family == "navigation" or name == "flight-landing":
                Q[i, opp, opp] = -2 * weight
                q[i, opp] = 2 * weight @ target
                c[i] = 0
            else:
                gamma = 0.35
                Q[i, ps, ps] -= 2 * gamma * np.eye(d)
                Q[i, opp, opp] = -2 * gamma * np.eye(d)
                Q[i, ps, opp] = Q[i, opp, ps] = 2 * gamma * np.eye(d)
        else:
            weights = np.array(
                [1, 0.12, 9, 0.16]
                if family == "cartpole"
                else [75, 75, 110, 5, 5, 5, 0, 0, 0, 0, 0, 0]
            )
            Q[i] = 2 * np.diag(weights)
            q[i] = -2 * weights * targets[i]
            c[i] = targets[i] @ (weights * targets[i])
    R = np.stack([r * np.eye(d), (4 * r if family == "cartpole" else r) * np.eye(d)])
    S = np.repeat((s * np.eye(d))[None], 2, axis=0)
    return Task(name, family, steps, dt, A, B1, B2, R, S, Q, q, c, targets)


class PlanningGame(BaseLQGame):
    def __init__(self, task, depth, device):
        super().__init__(
            GameConfig(
                I=2,
                dx1=task.nx,
                dx2=0,
                du=task.nu,
                dv=task.nu,
                K=depth,
                T=depth * task.dt,
                device=str(device),
            )
        )
        for name in ("A", "B1", "B2", "R", "S", "Q", "q", "c"):
            self.register_buffer(
                "_" + name,
                torch.as_tensor(getattr(task, name), device=device, dtype=self.dtype),
            )

    def default_initial_state(self):
        return self.A.new_zeros(self.dx)

    def default_prior(self):
        return self.A.new_full((2,), 0.5)
