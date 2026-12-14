"""Seeded contexts for the dual target fits."""

import numpy as np

from .fit_security import problem

COMMON = ("hexner", "navigation", "flight-bullet", "manipulation")
TRAIN = 2026121301
TEST = 2026121302


def contexts(name, count, seed):
    _, x, _ = problem(name)
    rng = np.random.default_rng(seed)
    width = {
        "hexner": 0.4,
        "navigation": 1.0,
        "flight-bullet": 0.15,
        "manipulation": 0.02,
        "cartpole": 0.05,
        "landing": 0.1,
        "flight-landing": 0.05,
        "coupled": 0.5,
    }[name]
    if name == "flight-bullet":
        x = np.array(
            [-0.32, -0.55, 0.75, 0.0, 0.0, 0.0, 0.32, -0.55, 0.75, 0.0, 0.0, 0.0]
        )
    if name == "cartpole":
        x = np.zeros_like(x)
    scale = np.full(len(x), width)
    if name in ("navigation", "hexner", "flight-bullet", "landing", "flight-landing"):
        scale.reshape(2, 2, -1)[:, 1, :] *= 0.1
    states = x + rng.uniform(-1, 1, (count, len(x))) * scale
    first = rng.uniform(0.05, 0.95, count)
    return states, np.c_[first, 1 - first]
