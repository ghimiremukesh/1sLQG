"""Native unilateral evaluation for a fixed, observable flight signaling law."""

from dataclasses import dataclass

import numpy as np

from .primal_control import encode_opening


@dataclass
class Score:
    cost: float
    path_cost: np.ndarray
    lengths: np.ndarray
    contacts: np.ndarray
    states: np.ndarray
    u: np.ndarray
    v: np.ndarray


class NativeLaw:
    """One response command per completed history. No current label for P2."""

    def __init__(self, tree, mass):
        m = np.array(mass, float, copy=True)
        if (
            not tree.simultaneous
            or m.shape != (len(tree.paths), 2)
            or not np.isfinite(m).all()
            or (m < 0).any()
            or (m.sum(1) <= 0).any()
            or abs(m.sum() - 1) > 1e-12
        ):
            raise ValueError("Expected simultaneous histories and a joint law")
        self.tree = tree
        self.mass = m
        self.reach = np.zeros((len(tree.edges), 2))
        for ids, weight in zip(tree.trace, m, strict=True):
            self.reach[ids] += weight
        self.children = {h: [] for h in tree.response}
        for j, h in enumerate(tree.edges):
            self.children[h[:-1]].append(j)

    def linear_feedback(self):
        """Fixed-law Riccati gains for all continuations of the linear task."""
        t = self.tree
        task = t.task
        A = task.A
        B = np.c_[task.B1, task.B2]
        P = np.zeros((len(t.edges) + 1, 12, 12))
        q = np.zeros((len(t.edges) + 1, 12))
        K = np.empty((len(t.edges), 6, 13))
        for j in reversed(range(len(t.edges))):
            w = self.reach[j]
            prob = w / w.sum()
            if t.depth[j] == task.steps:
                P[j] = np.einsum("i,ijk->jk", prob, task.Q)
                q[j] = prob @ task.q
            H = B.T @ P[j] @ B
            H[:3, :3] += task.dt * np.einsum("i,ijk->jk", prob, task.R)
            H[3:, 3:] -= task.dt * np.einsum("i,ijk->jk", prob, task.S)
            np.linalg.cholesky(H[:3, :3])
            np.linalg.cholesky(-H[3:, 3:])
            C = np.c_[P[j] @ A, q[j]]
            K[j] = -np.linalg.solve(H, B.T @ C)
            p = t.parent[j]
            weight = w.sum() / (self.reach[p].sum() if p >= 0 else 1.0)
            terms = weight * A.T @ (C + P[j] @ B @ K[j])
            P[p] += (terms[:, :12] + terms[:, :12].T) / 2
            q[p] += terms[:, 12]

        children = self.children

        class LinearFeedback:
            def __call__(self, x, h, past):
                return K[children[h], :3] @ np.r_[x, 1.0]

            def linearize(self, x, h, past):
                from .flight_history import PUBLIC

                u = self(x, h, past)
                gain = np.zeros((*u.shape, 24))
                gain[:, :, PUBLIC] = K[children[h], :3, :12]
                return u, gain

        return LinearFeedback()

    def evaluate(self, engine, seed, policy, v, *, delta=1e-3):
        """Policy returns raw sibling commands in ascending label order.

        The policy receives a copy of the public state, completed labels and
        completed (u,v) pairs. It must be deterministic and free of side effects.
        """
        import pybullet

        t = self.tree
        v = np.array(v, float, copy=True)
        if v.shape != t.vshape or not np.isfinite(v).all() or np.max(abs(v)) > 1:
            raise ValueError("Invalid simultaneous response")
        N = len(t.edges)
        states = np.full((N + 1, 12), np.nan)
        actions = np.full(t.ushape, np.nan)
        stop = np.zeros(N, bool)
        contacts = np.zeros(N, bool)
        costs = np.zeros((N, 2))
        lengths = np.zeros(len(t.paths), int)
        totals = np.zeros_like(self.mass)
        for l, ids in enumerate(t.trace):
            x = engine.reset(seed, 0)
            if l and not np.array_equal(x, states[-1]):
                raise ArithmeticError("Reset changed across paths")
            states[-1] = x
            past = []
            for k, j in enumerate(ids):
                h = t.edges[j][:-1]
                if np.isnan(actions[j, 0]):
                    group = self.children[h]
                    raw = np.asarray(policy(x.copy(), h, tuple(past)), float)
                    if raw.shape != (len(group), 3) or not np.isfinite(raw).all():
                        raise ValueError("Expected finite commands for every sibling")
                    branches = [t.edges[b][-1:] for b in group]
                    out = encode_opening(branches, np.clip(raw, -1.0, 1.0), 1.0, delta)
                    for b in group:
                        actions[b] = out[t.edges[b][-1]]
                u = actions[j]
                a = v[t.vid[j]]
                x, done, _ = engine.advance(u, a)
                if not np.isfinite(x).all():
                    raise ArithmeticError("Nonfinite native trajectory")
                if done:
                    raise ArithmeticError("Unexpected termination in fixed flight game")
                terminal = k + 1 == t.task.steps
                contact = bool(
                    pybullet.getContactPoints(physicsClientId=engine.plant.CLIENT)
                )
                if np.isfinite(states[j, 0]) and (
                    not np.array_equal(x, states[j])
                    or terminal != stop[j]
                    or contacts[j] != contact
                ):
                    raise ArithmeticError("Inconsistent shared prefix")
                states[j] = x
                stop[j] = terminal
                contacts[j] = contact
                costs[j] = [t.task.cost(x, u, a, i, terminal) for i in range(2)]
                totals[l] += costs[j]
                lengths[l] = k + 1
                if terminal:
                    break
                past.append((tuple(u), tuple(a)))
        score = float(np.sum(self.mass * totals))
        edge_score = float(np.sum(self.reach * costs))
        if not np.isfinite(score) or not np.isclose(
            score, edge_score, rtol=1e-12, atol=1e-12
        ):
            raise ArithmeticError("Inconsistent native cost")
        return Score(score, totals, lengths, contacts, states, actions, v)


@dataclass
class Search:
    best: Score
    costs: np.ndarray
    lengths: np.ndarray
    contacts: np.ndarray


def response_search(law, engine, seed, policy, starts, *, pairs, rng):
    """Feasible lower bound from matched starts and paired box probes."""
    if pairs < 0 or not len(starts):
        raise ValueError("Invalid response budget")
    t = law.tree
    best = None
    history = []
    lengths = []
    contacts = []

    def test(v):
        nonlocal best
        score = law.evaluate(engine, seed, policy, v)
        history.append(score.cost)
        lengths.append(score.lengths)
        contacts.append(score.contacts.sum())
        if best is None or score.cost > best.cost:
            best = score

    for start in starts:
        test(start)
    depth = np.array([len(h) for h in t.response])
    for i in range(pairs):
        base = best.v
        direction = rng.normal(size=t.vshape)
        if i % 3 != 0:
            start = int(rng.integers(0, t.task.steps)) if i % 3 == 1 else 0
            stop = min(t.task.steps, start + int(rng.integers(1, t.task.steps + 1)))
            direction[:] = direction[0].copy()
            direction[(depth < start) | (depth >= stop)] = 0
        scale = (1.0, 0.25, 0.05, 0.01, 0.002)[i % 5]
        step = scale * direction / np.max(abs(direction))
        for sign in (1, -1):
            test(np.clip(base + sign * step, -1, 1))
    repeat = law.evaluate(engine, seed, policy, best.v)
    for key in ("cost", "path_cost", "lengths", "contacts", "states", "u", "v"):
        if not np.array_equal(getattr(best, key), getattr(repeat, key), equal_nan=True):
            raise ArithmeticError("Inconsistent native response replay")
    return Search(best, np.array(history), np.array(lengths), np.array(contacts))
