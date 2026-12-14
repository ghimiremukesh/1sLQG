"""Full-remaining-horizon P1 controller for deterministic contact-free flight."""

import numpy as np

from .flight_active import solve_active
from .flight_compiled import batch
from .flight_curvature import check_trajectory
from .flight_history import PUBLIC, lifted


class FlightFeedback:
    """Condition a frozen ordered law on public labels and completed commands.

    Returns unencoded P1 commands for all current children. The simultaneous
    evaluator performs the bounded encoding and supplies one v per parent.
    Contact dynamics are outside this local solver.
    """

    def __init__(self, tree, mass, candidate, guards, *, tangents=None):
        if tree.simultaneous or not tree.at_reset:
            raise ValueError("Expect an ordered tree from the public reset")
        r = candidate.rollout
        self.tangents = tangents
        self.tree = tree
        self.mass = np.array(mass, float, copy=True)
        if not np.array_equal(self.mass, r.reach[tree.trace[:, -1]]):
            raise ValueError("Mismatched conditional law")
        self.guards = tuple(guards)
        check_trajectory(tree, candidate, guards=self.guards)
        self.x0 = lifted(r.states[-1, PUBLIC])
        if not np.array_equal(self.x0, r.states[-1]):
            raise ValueError("Expected the public flight reset")
        self.u = r.u.copy()
        self.v = r.v.copy()

    def __call__(self, public, history, past):
        sub, leaves, edges = self.tree.continuation(history)
        public = np.asarray(public, float)
        if (
            len(past) != len(history)
            or public.shape != (12,)
            or not np.isfinite(public).all()
        ):
            raise ValueError("Expected a current observation and completed pairs only")
        state = self.x0.copy()
        if len(past):
            pairs = np.asarray(past, float)
            if (
                pairs.shape != (len(history), 2, 3)
                or not np.isfinite(pairs).all()
                or np.max(np.abs(pairs)) > 1.0
            ):
                raise ValueError("Expected bounded command pairs")
            f = batch(2, monitor=True)
            for pair in pairs:
                state = np.asarray(f(state.reshape(2, 12).T, pair.T)[0]).T.ravel()
        if (
            not np.isfinite(state).all()
            or np.max(abs(state[PUBLIC] - public)) > 1.0e-10
        ):
            raise ArithmeticError("Unverified free-flight state reconstruction")
        if not len(history):
            return self.u[sub.levels[0]].copy()
        state[PUBLIC] = public
        m = self.mass[leaves]
        m = m / m.sum()
        obs = sub.play(state, m, self.u[edges], self.v[edges])
        index = {e: j for j, e in enumerate(edges)}
        spec = tuple((index[e], *key) for e, *key in self.guards if e in index)
        # On a failed solve, damp the search and allow transient crossings
        # before introducing new equalities. The final equations are unchanged.
        for proximal in (0.0, 1.0, 2.0, 4.0):
            try:
                q, active = solve_active(
                    sub,
                    obs,
                    m,
                    guards=spec,
                    proximal=proximal,
                    repeated=proximal >= 2.0,
                    budget=180,
                    tangents=self.tangents,
                )
                check_trajectory(sub, q, guards=active)
                return q.rollout.u[sub.levels[0]].copy()
            except ArithmeticError:
                if proximal == 4.0:
                    raise
