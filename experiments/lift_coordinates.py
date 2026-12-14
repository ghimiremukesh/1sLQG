"""Audit six physical derivative directions for native TwoArmLift.

Only the current offset map is differentiated analytically. A perturbation
is replayed through every later controller call at its actual handle pose.
This check treats descendant commands as independent tree variables.
"""

from contextlib import closing

import numpy as np

from oslqg_bench.engines import make_engine
from oslqg_bench.rollout import scenario
from oslqg_bench.tasks import make_task

from .lift_native import History


def physical_gradient(xyz, arms):
    """Restore both yaw partials, excluding direct command effort."""
    xyz = np.asarray(xyz, dtype=float)
    arms = np.asarray(arms, dtype=float)
    if xyz.shape != (2, 3) or arms.shape != (2, 3):
        raise ValueError("Two three-component gradients and handle vectors required")
    tangents = np.cross([0.0, 0.0, 1.0], arms)
    yaw = (0.05 / 0.018) * np.sum(xyz * tangents, axis=1)
    return np.column_stack((xyz, yaw))


def replay(env, task, data, leaf=3, k=5, eps=1.0e-7):
    idx = data["idx"]
    edge = idx[leaf, k]
    if np.count_nonzero(idx == edge) != 1:
        raise ValueError("This one-path audit needs a unique edge")
    path = data["a"][idx[leaf]]
    mass = data["m"][leaf]
    env.reset(scenario(940001)[0], 0)
    h = History(env)
    for u in path[:k]:
        env.advance(u[:4], u[4:])
    snap = h.save()
    arms = np.stack([env.handle(i) - env.position() for i in range(2)])

    def terminal(command):
        h.restore(snap)
        for t in range(k, task.steps):
            u = command if t == k else path[t]
            state, done, _ = env.advance(u[:4], u[4:])
            if done:
                raise ArithmeticError("Unexpected native termination")
        return state

    a = path[k]
    if not (0 < eps < 1 - abs(a).max()):
        raise ValueError("Central differences require interior commands")
    y = terminal(a)
    np.testing.assert_allclose(y, data["y"][leaf], rtol=0, atol=1e-12)
    adjoint = (mass @ task.q) + np.einsum("i,ijk,k->j", mass, task.Q, y)
    xyz = []
    for j in (0, 1, 2, 4, 5, 6):
        shift = np.eye(8)[j] * eps
        xyz.append((terminal(a + shift) - terminal(a - shift)) @ adjoint / (2 * eps))
    prediction = (
        physical_gradient(np.reshape(xyz, (2, 3)), arms).ravel()
        + a * data["D"].reshape(-1, 8)[edge]
    )
    return prediction, data["g"][edge]


def audit_tree(env, data):
    """Compare independent yaw differences to reconstructed yaw throughout the tree."""
    a, idx, g, D = (data[k] for k in ("a", "idx", "g", "D"))
    D = D.reshape(a.shape)
    geom = g - a * D
    env.reset(scenario(940001)[0], 0)
    history = History(env)
    root = history.save()
    observed = {}
    for leaf, path in enumerate(idx):
        history.restore(root)
        for edge in path:
            arms = np.stack([env.handle(i) - env.position() for i in range(2)])
            if edge in observed:
                np.testing.assert_array_equal(observed[edge], arms)
            else:
                observed[edge] = arms
            state, done, _ = env.advance(a[edge, :4], a[edge, 4:])
            if done:
                raise ArithmeticError("Unexpected termination")
        np.testing.assert_allclose(state, data["y"][leaf], rtol=0, atol=1e-12)
    predicted = np.stack(
        [
            physical_gradient(row.reshape(2, 4)[:, :3], observed[i]).ravel()
            for i, row in enumerate(geom)
        ]
    )
    diff = abs(predicted - geom)[:, [3, 7]]
    return diff, diff / abs(D[:, [3, 7]])


if __name__ == "__main__":
    task = make_task("manipulation")
    with (
        np.load("results/diagnostics/lift-rejected.npz") as data,
        closing(make_engine(task)) as env,
    ):
        pred, ref = replay(env, task, data)
        print("predicted", pred, "reference", ref, "difference", pred - ref)
        np.testing.assert_allclose(pred, ref, atol=6.0e-8, rtol=0)
        raw, scaled = audit_tree(env, data)
        print(
            "yaw entries",
            raw.size,
            "max absolute",
            raw.max(),
            "max normalized",
            scaled.max(),
        )
        if (
            raw.shape != (560, 2)
            or not np.all(raw <= 2e-8)
            or not np.all(scaled <= 2e-5)
        ):
            raise ArithmeticError("Inconsistent yaw derivatives")
